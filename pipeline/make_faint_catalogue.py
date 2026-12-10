"""
make_faint_catalogue.py — Build the BGS-FAINT data catalogue: the BGS_FAINT
objects of the LSS BGS_ANY PIP clustering catalogue, joined by TARGETID to the
BGS_ANY 'full' catalogue for target bits, targeting photometry, fibre fluxes
and shapes.

There is no BGS_FAINT clustering catalogue in loa-v1 v2.1; FAINT is selected
from BGS_ANY by the BGS_FAINT bit (bit 0 of BGS_TARGET; excludes BGS_WISE).
PIP weights remain valid for this subsample, since it is selected on intrinsic
target properties.

Steps
  1. full catalogue, read once in contiguous chunks: keep BGS_FAINT rows
  2. clustering catalogue via catalogue_analysis.Y3load_catalogues (same
     derived columns - reg, gmag, rmag, zmag, w1mag, ... - as the BRIGHT
     augmented catalogue); keep rows whose TARGETID is a FAINT target
  3. attach full-catalogue columns; compute dereddened r_fib, fibre colour c,
     FAINT_HIP flag; check every object against faint_selection.passes_faint
  4. redshift cut SELECTION[reg]['zmin'] < Z < SELECTION[reg]['zmax']
     (as for BRIGHT: 0.01 < Z < 0.6)
  5. rest-frame colours/absolute magnitudes with
     catalogue_analysis.recompute_rest_col_mag(..., fresh=False), as in
     Augment_BGS_cat.ipynb
  6. optional: SHAPE_E1, SHAPE_E2, SERSIC from the vacshape table (--vacshape)

No zmin/zmax/vmax columns (no FAINT random catalogue is built).

Usage (login node; ~11.5M + 17.3M rows, a few GB)
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python make_faint_catalogue.py [--vacshape /path/to/sdata/vac.fits]
"""

import argparse
import sys
import time
from pathlib import Path

import fitsio
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (SELECTION, BGS_ANY_CLUSTERING, BGS_ANY_FULL, FAINT_DATA_DIR,
                    FAINT_DATA_DATE, BGSFAINT_RMAG_LIMIT, BGSFAINT_RFIB_LIMIT, cosmo)
from faint_selection import flux_to_mag, fibre_colour, rfib_limit, passes_faint

BIT_FAINT, BIT_HIP = 0, 3

FULL_COLS = ['TARGETID', 'BGS_TARGET', 'PRIORITY_INIT', 'PHOTSYS',
             'FLUX_G', 'FLUX_R', 'FLUX_Z', 'FLUX_W1', 'FLUX_W2',
             'MW_TRANSMISSION_G', 'MW_TRANSMISSION_R', 'MW_TRANSMISSION_Z',
             'MW_TRANSMISSION_W1', 'MW_TRANSMISSION_W2',
             'FIBERFLUX_R', 'FIBERTOTFLUX_R', 'SHAPE_R', 'MORPHTYPE', 'EBV',
             'PSFDEPTH_R', 'GALDEPTH_R', 'MASKBITS', 'BRICKID']


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def read_full_faint(path, chunk):
    parts = []
    with fitsio.FITS(str(path)) as f:
        h = f[1]
        n = h.get_nrows()
        for i0 in range(0, n, chunk):
            d = h.read(columns=FULL_COLS, rows=np.arange(i0, min(n, i0 + chunk)))
            parts.append(d[(d['BGS_TARGET'] & (1 << BIT_FAINT)) != 0])
        log(f"full: {n} rows read, {sum(len(p) for p in parts)} BGS_FAINT")
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--clustering', default=str(BGS_ANY_CLUSTERING))
    ap.add_argument('--full', default=str(BGS_ANY_FULL))
    ap.add_argument('--out', default=str(FAINT_DATA_DIR / f"BGS_FAINT_{FAINT_DATA_DATE}.fits"))
    ap.add_argument('--vacshape', default=None,
                    help='table with TARGETID, SHAPE_E1, SHAPE_E2, SERSIC (e.g. sdata/vac.fits)')
    ap.add_argument('--chunk', type=int, default=1_000_000)
    ap.add_argument('--no_restframe', action='store_true',
                    help='skip catalogue_analysis.recompute_rest_col_mag')
    ap.add_argument('--kcorr_dir', default=None,
                    help='directory of colour look-up tables and K polynomials '
                         '(default: ./data, i.e. the CWR kcorr_data via the symlink)')
    args = ap.parse_args()
    import catalogue_analysis as ca
    import kcorrections
    if args.kcorr_dir:
        kcorrections.set_kcorr_dir(args.kcorr_dir)

    # ---- 1. full catalogue: FAINT targets ---------------------------------
    full = read_full_faint(args.full, args.chunk)
    tid_f = full['TARGETID']
    order = np.argsort(tid_f)
    full, tid_f = full[order], tid_f[order]
    ndup = len(tid_f) - len(np.unique(tid_f))
    if ndup:
        log(f"WARNING: {ndup} duplicate TARGETIDs among full FAINT rows; keeping first")
        keep = np.concatenate([[True], tid_f[1:] != tid_f[:-1]])
        full, tid_f = full[keep], tid_f[keep]

    # ---- 2. clustering catalogue ------------------------------------------
    dat = ca.Y3load_catalogues(args.clustering)
    nany = len(dat)
    tid = np.asarray(dat['TARGETID'])
    idx = np.clip(np.searchsorted(tid_f, tid), 0, len(tid_f) - 1)
    isfaint = tid_f[idx] == tid
    dat = dat[isfaint]
    idx = idx[isfaint]
    log(f"clustering: {nany} BGS_ANY rows, {len(dat)} are BGS_FAINT targets "
        f"({len(full) - len(dat)} FAINT targets not in the clustering catalogue)")
    if len(np.unique(np.asarray(dat['TARGETID']))) != len(dat):
        log("WARNING: duplicate TARGETIDs in the clustering FAINT subset")

    # ---- 3. attach targeting columns and check the selection --------------
    f = full[idx]
    for c in FULL_COLS:
        if c in ('TARGETID',):
            continue
        name = c if c not in dat.colnames else c + '_full'
        dat[name] = f[c]
    phot = np.char.strip(f['PHOTSYS'].astype(str))
    reg = np.char.strip(np.asarray(dat['reg']).astype(str))
    log(f"PHOTSYS (full) vs reg (clustering) mismatches: {np.sum(phot != reg)}")

    mags = {b: flux_to_mag(f[f'FLUX_{b}'], f[f'MW_TRANSMISSION_{b}'])
            for b in ('G', 'R', 'Z', 'W1', 'W2')}
    dat['rmag_targ'] = mags['R'].astype(np.float32)
    dat['rfib'] = flux_to_mag(f['FIBERFLUX_R'], f['MW_TRANSMISSION_R']).astype(np.float32)
    dat['rfibtot'] = flux_to_mag(f['FIBERTOTFLUX_R'], f['MW_TRANSMISSION_R']).astype(np.float32)
    dat['FIBCOL'] = fibre_colour(mags['G'], mags['R'], mags['Z'], mags['W1']).astype(np.float32)
    dat['FAINT_HIP'] = ((f['BGS_TARGET'] & (1 << BIT_HIP)) != 0).astype(np.int16)

    dr = np.asarray(dat['rmag'], dtype=float) - mags['R']
    log(f"rmag (clustering flux_r_dered) - rmag_targ (full): max |diff| = "
        f"{np.nanmax(np.abs(dr)):.2e} mag")

    for r in ('N', 'S'):
        m = reg == r
        ok = passes_faint(dat['rmag_targ'][m], dat['rfib'][m], dat['FIBCOL'][m], r, tol=1e-4)
        nanc = ~np.isfinite(np.asarray(dat['FIBCOL'][m]))
        blue_lim = BGSFAINT_RFIB_LIMIT[r][0]
        print(f"  {r}: N={m.sum():9d}  FAINT_HIP={dat['FAINT_HIP'][m].sum():8d}  "
              f"fail selection={np.sum(~ok):6d}  "
              f"r range [{np.nanmin(dat['rmag_targ'][m]):.4f}, {np.nanmax(dat['rmag_targ'][m]):.4f}]  "
              f"undefined c: {nanc.sum()} (of which r_fib > {blue_lim}: "
              f"{np.sum(nanc & (np.asarray(dat['rfib'][m]) > blue_lim))})", flush=True)

    # ---- 4. redshift range, as for BRIGHT ----------------------------------
    z = np.asarray(dat['Z'])
    zmask = np.zeros(len(dat), bool)
    for r in ('N', 'S'):
        zmask |= (reg == r) & (z > SELECTION[r]['zmin']) & (z < SELECTION[r]['zmax'])
    log(f"redshift cut removes {np.sum(~zmask)} objects")
    dat = dat[zmask]

    # ---- 5. rest-frame quantities (as Augment_BGS_cat.ipynb) --------------
    if not args.no_restframe:
        # As in Augment_BGS_cat.ipynb with UseCosmicRedshift=False: the one
        # default (heliocentric) redshift is used for everything.
        if 'Zcos' not in dat.colnames:
            dat['Zcos'] = dat['Z']
        ca.recompute_rest_col_mag(dat, ('N', 'S'), 'null', fresh=False, plot=False)
        log("rest-frame colours and absolute magnitudes added")

    # ---- 6. optional VAC shapes --------------------------------------------
    if args.vacshape:
        vs = fitsio.read(args.vacshape, columns=['TARGETID', 'SHAPE_E1', 'SHAPE_E2', 'SERSIC'])
        vs = vs[np.argsort(vs['TARGETID'], kind='stable')]
        first = np.concatenate([[True], vs['TARGETID'][1:] != vs['TARGETID'][:-1]])
        vs = vs[first]                                   # brick-overlap duplicates
        t = np.asarray(dat['TARGETID'])
        j = np.clip(np.searchsorted(vs['TARGETID'], t), 0, len(vs) - 1)
        hit = vs['TARGETID'][j] == t
        for c in ('SHAPE_E1', 'SHAPE_E2', 'SERSIC'):
            col = np.full(len(t), np.nan, np.float32)
            col[hit] = vs[c][j[hit]]
            dat[c] = col
        log(f"vacshape: matched {hit.sum()} of {len(t)}")

    # ---- write --------------------------------------------------------------
    dat.meta.update({'BGSFILE': args.clustering, 'FULLFILE': args.full,
                     'SAMPLE': 'BGS_FAINT', 'FAINTBIT': BIT_FAINT,
                     'H0': cosmo.H0.value, 'Om0': cosmo.Om0,
                     'KCORRDIR': str(Path(kcorrections.KCORR_DIR).resolve())})
    for r in ('N', 'S'):
        dat.meta[f'rlo_{r}'] = SELECTION[r]['faint']
        dat.meta[f'rhi_{r}'] = BGSFAINT_RMAG_LIMIT[r]
        dat.meta[f'rfibb_{r}'], dat.meta[f'rfibr_{r}'] = BGSFAINT_RFIB_LIMIT[r]
        dat.meta[f'zmin_{r}'] = SELECTION[r]['zmin']
        dat.meta[f'zmax_{r}'] = SELECTION[r]['zmax']
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dat.write(out, overwrite=True)
    log(f"wrote {out}: {len(dat)} rows, {len(dat.colnames)} columns")


if __name__ == '__main__':
    main()
