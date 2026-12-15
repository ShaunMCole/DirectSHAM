"""
augment_bgs.py — Build the augmented BGS-BRIGHT catalogue (rest-frame colours,
absolute magnitudes, redshift-failure weights, zmax/zmin, zfmax, vmax).

A port of the active cells of Augment_BGS_cat.ipynb (FileSet='Y3',
UseCosmicRedshift=False, PhotometryMatch=False, UseBetterSGARedshifts=False,
UsePetrosian=False, f_ran=1), calling the same catalogue_analysis /
kcorrections / redshift_weights functions in the same order:

  1. ca.Y3load_catalogues(clustering); Zcos = Z; cut zmin < Z < zmax and
     bright < rmag < faint per region (ca.selection)                [cell 3]
  2. ca.recompute_rest_col_mag(..., fresh=False): look-up-table colours and
     g, r, z, W1 absolute magnitudes from the K files in --kcorr_dir  [cell 5]
  3. ca.load_full_catalogue_subsets(full); rw.construct_weight_table
     (writes wz_{N,S}.fits to --wz_dir); rw.assign_redshift_weight   [cell 11]
  4. join MORPHTYPE, EBV, PSFDEPTH_R, GALDEPTH_R, MW_TRANSMISSION_R, SHAPE_R
     from the full catalogue                                         [cell 12]
     (+ FLUX_R, FIBERFLUX_R, and SHAPE_E1, SHAPE_E2, SERSIC from the shape VAC
     --vacshape: Tractor profile parameters for fibre fluxes; not in the notebook)
  5. ca.compute_zmax (zmax, zmin) and ca.compute_zmax(sample='FAINT') (zfmax)
                                                                [cells 20, 21]
  6. ca.add_vminvmax; header metadata; write                    [cells 25, 26]

Differences from the notebook: no plots; the K-correction and wz directories
are explicit (never ./data unless asked for); the header records the correct
clustering file (the notebook stored the full-catalogue name under BGSFILE),
KCORRDIR, WZDIR and the git commit.

Regression test (reproduces BGS_BRIGHT_8thDec.fits, made with Om0=0.313 and the
K files the notebook regenerated in ~/ShaunColeDESI/data):
    python augment_bgs.py --cosmology_om0 0.313 --kcorr_dir ~/ShaunColeDESI/data \\
        --out $SCRATCH/BGS_BRIGHT_8thDec_rebuild.fits
    python compare_catalogues.py <FAINT_DATA_DIR>/BGS_BRIGHT_8thDec.fits $SCRATCH/BGS_BRIGHT_8thDec_rebuild.fits
New catalogue (config cosmology, Loa model-only K-corrections):
    python augment_bgs.py --kcorr_dir <KCORR_LOA_DIR> --out <path>
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def git_commit():
    try:
        d = Path(__file__).resolve().parent
        h = subprocess.run(['git', '-C', str(d), 'rev-parse', '--short', 'HEAD'],
                           capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(d), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return h + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--clustering', default=str(config.BGS_BRIGHT_CLUSTERING))
    ap.add_argument('--full', default=str(config.BGS_BRIGHT_FULL))
    ap.add_argument('--kcorr_dir', required=True,
                    help='colour look-up tables and K polynomials (e.g. KCORR_LOA_DIR)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--wz_dir', default=None,
                    help='where wz_{N,S}.fits are written and read (default: <out stem>_wz/ beside --out)')
    ap.add_argument('--cosmology_om0', type=float, default=None,
                    help='override config.cosmo Om0 (regression tests only, e.g. 0.313)')
    ap.add_argument('--regions', nargs='+', default=['N', 'S'])
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--vacshape', default=str(config.VACSHAPE_FILE),
                    help="shape VAC for SHAPE_E1, SHAPE_E2, SERSIC ('none' to skip)")
    ap.add_argument('--drop_nonfinite', action='store_true',
                    help='drop galaxies whose look-up colour or M_r is NaN (default: stop, '
                         'since compute_zmax cannot converge for them)')
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} exists; use --overwrite")
    kdir = Path(args.kcorr_dir).expanduser().resolve()
    wz_dir = Path(args.wz_dir).expanduser() if args.wz_dir else out.parent / f"{out.stem}_wz"
    wz_dir = wz_dir.resolve()
    if wz_dir in {config.KCORR_CWR_DIR.resolve(), Path('data').resolve()}:
        sys.exit(f"refusing to write wz tables into {wz_dir} (the CWR files)")
    wz_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.cosmology_om0 is not None:
        config.override_cosmology(args.cosmology_om0)
    import catalogue_analysis as ca
    import kcorrections
    import redshift_weights as rw
    from astropy.table import join
    kcorrections.set_kcorr_dir(kdir)
    rw.set_wz_dir(wz_dir)
    regions = tuple(args.regions)
    log(f"cosmology {ca.cosmo}")

    # ---- 1. clustering catalogue and selection cuts (cell 3) ----------------
    datall = ca.Y3load_catalogues(args.clustering)
    datall['Zcos'] = datall['Z']                  # UseCosmicRedshift=False
    log(f"clustering catalogue: {len(datall)} rows")
    smask = np.zeros(len(datall), bool)
    for reg in regions:
        Sel = ca.selection(reg)
        if Sel['f_ran'] != 1.0:
            sys.exit("f_ran != 1: the notebook's random subsampling is not ported")
        if (np.min(datall['Z']) > Sel['zmin']) | (np.max(datall['Z']) < Sel['zmax']):
            print('Warning: input catalogue already has stricter redshift cuts than', Sel['zmin'], Sel['zmax'])
        m = ((datall['Z'] > Sel['zmin']) & (datall['Z'] < Sel['zmax'])
             & (datall['rmag'] < Sel['faint']) & (datall['rmag'] > Sel['bright'])
             & (datall['reg'] == reg))
        log(f"{reg}: {m.sum()} pass the selection cuts")
        smask |= m
    dat = datall[smask].copy()
    del datall

    # ---- 2. rest-frame colours and absolute magnitudes (cell 5) -------------
    ca.recompute_rest_col_mag(dat, regions, 'null', fresh=False, plot=False)
    log("rest-frame colours and absolute magnitudes assigned")
    bad = ~(np.isfinite(dat['REST_GMR_0P1']) & np.isfinite(dat['ABSMAG_RP1']))
    if bad.any():
        msg = (f"{bad.sum()} galaxies have non-finite REST_GMR_0P1/ABSMAG_RP1 "
               f"(empty look-up-table cells?), e.g. Z={np.asarray(dat['Z'][bad])[:5]} "
               f"gmr_obs={np.asarray(dat['gmr_obs'][bad])[:5]} reg={np.asarray(dat['reg'][bad])[:5]}")
        if not args.drop_nonfinite:
            sys.exit(msg + "; rerun with --drop_nonfinite to drop them")
        print("WARNING:", msg, "-> dropped")
        dat = dat[~bad]

    # ---- 3. redshift-failure weights (cell 11) ------------------------------
    zgood, observed, full = ca.load_full_catalogue_subsets(args.full)
    dat = rw.construct_weight_table(dat, full, observed, zgood, plot=False)
    rw.assign_redshift_weight(dat, regions)
    starmask = (zgood['Z_not4clus'] < 0.00125)
    log(f"redshift weights assigned; nstars={starmask.sum()} nstars/ngood={starmask.sum() / len(zgood):.5f}")
    del zgood, observed, starmask

    # ---- 4. extra columns from the full catalogue (cell 12) -----------------
    keep = ['TARGETID', 'MORPHTYPE', 'EBV', 'PSFDEPTH_R', 'GALDEPTH_R', 'MW_TRANSMISSION_R', 'SHAPE_R',
            'FLUX_R', 'FIBERFLUX_R']            # raw (not dereddened), for fibre fluxes
    fullkeep = full[keep].copy()
    del full
    n0 = len(dat)
    dat = join(dat, fullkeep, keys='TARGETID')
    if len(dat) != n0:
        print(f"WARNING: table changed length when matching to full: {n0} -> {len(dat)}")
    log(f"joined full-catalogue columns: {len(dat)} rows")
    if args.vacshape.lower() != 'none':
        from fibre_flux import add_vac_shapes
        nhit = add_vac_shapes(dat, Path(args.vacshape).expanduser())
        log(f"vacshape: SHAPE_E1, SHAPE_E2, SERSIC matched for {nhit} of {len(dat)}")

    # ---- 5. zmax, zmin, zfmax (cells 20, 21) --------------------------------
    ca.compute_zmax(dat, regions)
    ca.compute_zmax(dat, regions, sample='FAINT')
    log(f"zfmax >= zmax everywhere: {np.all(dat['zfmax'] >= dat['zmax'] - 1e-5)}; "
        f"fraction at the 0.6 cap: zmax {np.mean(dat['zmax'] >= 0.6 - 1e-5):.4f} "
        f"zfmax {np.mean(dat['zfmax'] >= 0.6 - 1e-5):.4f}")

    # ---- 6. volumes, metadata, write (cells 25, 26) -------------------------
    ca.add_vminvmax(dat, regions)
    dat.meta['BGSFILE'] = args.clustering
    dat.meta['FULLFILE'] = args.full
    dat.meta['KCORRDIR'] = str(kdir)
    dat.meta['WZDIR'] = str(wz_dir)
    readme = kdir / 'README_make_kcorr.txt'
    dat.meta['FSFFILE'] = (readme.read_text().split('\n')[0] if readme.exists() else 'see KCORRDIR')
    for reg in ('N', 'S'):
        Sel = ca.selection(reg)
        for key, name in (('Qevol', 'Qevol'), ('Qg', 'Qg'), ('Qr', 'Qr'), ('Qz', 'Qz'), ('Qw1', 'Qw1'),
                          ('zmax', 'zmax'), ('zmin', 'zmin'), ('bright', 'bright'), ('faint', 'faint'),
                          ('faint_FAINT', 'faintF'), ('area', 'area'), ('f_ran', 'f_ran'),
                          ('col', 'col'), ('style', 'style')):
            dat.meta[f'{name}_{reg}'] = Sel[key]
    dat.meta['H0'] = ca.cosmo.H0.value
    dat.meta['Tcmb0'] = ca.cosmo.Tcmb0.value
    dat.meta['Om0'] = ca.cosmo.Om0
    dat.meta['PMatch'] = False
    dat.meta['ZFLOW'] = False
    dat.meta['petrosian'] = False
    dat.meta['GITHASH'] = git_commit()
    dat.meta['COMMAND'] = ' '.join(sys.argv)
    dat.write(out, overwrite=args.overwrite)
    log(f"wrote {out}: {len(dat)} rows, {len(dat.colnames)} columns")


if __name__ == '__main__':
    main()
