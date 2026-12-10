"""
make_kcorr.py — Build the colour look-up tables and K-correction polynomials
from an FSF training catalogue, into a chosen directory.

Runs Shaun's algorithm unchanged (kcorrections.construct_colour_table, which
writes ColourLookupTable_{reg}.fits and fits jmext_kcorr_{reg}_rband_z01.dat
with gen_kcorr), for N and S, with kcorrections.set_kcorr_dir(out_dir) so that
nothing is written to ./data (the CWR kcorr_data). Optionally also fits the
polynomials for extra bands (--bands G Z W1) with the same gen_kcorr settings
as r (10 quantile bins of REST_GMR_0P1, fill_between=True). These are fitted
BEFORE construct_colour_table, which overwrites REST_GMR_0P1 with the
looked-up colours — i.e. they are binned by the same (training) colour as r.

Sources
  --source iron : catalogue_analysis.read_fsf(FSF_IRON_FILE): catalogue
                  (nearest-band) colours and K. This is how the CWR files were
                  made, so with --compare_to kcorr_data it is the regression test.
  --source loa  : FSF_TRAINING_TABLE from make_fsf_training.py: model-only
                  colours and fixed-band K (KG/KR/KZ/KW1_DERIVED available).

--compare_to DIR compares every file written with the file of the same name in
DIR: FITS look-up tables element by element, polynomial tables numerically.

Usage
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    # regression test: rebuild the CWR files from Iron into scratch
    python make_kcorr.py --source iron --out_dir $SCRATCH/kcorr_iron_test --compare_to data
    # new switch-free K-corrections
    python make_kcorr.py --source loa --out_dir /global/cfs/cdirs/desi/users/smcole/DirectSHAM/kcorr_loa_model
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FSF_IRON_FILE, FSF_TRAINING_TABLE, KCORR_LOA_DIR, KCORR_CWR_DIR


def compare_dirs(out_dir, ref_dir, names):
    allok = True
    print(f"\nComparing with {ref_dir}:")
    for name in names:
        a, b = Path(out_dir) / name, Path(ref_dir) / name
        if not b.exists():
            print(f"  --  {name}: not in reference directory")
            continue
        if name.endswith('.fits'):
            ta, tb = Table.read(a), Table.read(b)
            A = np.array([np.asarray(ta[c], float) for c in ta.colnames])
            B = np.array([np.asarray(tb[c], float) for c in tb.colnames])
            if A.shape != B.shape:
                ok, msg = False, f"shape {A.shape} vs {B.shape}"
            else:
                same_nan = np.array_equal(np.isnan(A), np.isnan(B))
                f = np.isfinite(A) & np.isfinite(B)
                d = np.max(np.abs(A[f] - B[f])) if f.any() else 0.0
                meta = all(ta.meta.get(k) == tb.meta.get(k) for k in
                           ('DZBIN', 'ZMIN', 'ZMAX', 'DCOLBIN', 'COLMIN', 'COLMAX', 'NX', 'NY'))
                ok = same_nan and d == 0 and meta
                msg = (f"max|diff| {d:.3g}, NaN pattern {'same' if same_nan else 'DIFFERS'}, "
                       f"grid meta {'same' if meta else 'DIFFERS'}")
        else:
            A, B = np.loadtxt(a), np.loadtxt(b)
            if A.shape != B.shape:
                ok, msg = False, f"shape {A.shape} vs {B.shape}"
            else:
                d = np.max(np.abs(A - B))
                rel = np.max(np.abs(A - B) / np.maximum(np.abs(B), 1e-30))
                ok = d == 0
                msg = f"max|diff| {d:.3g} (max rel {rel:.3g})"
        print(f"  {'ok ' if ok else 'BAD'} {name}: {msg}")
        allok &= ok
    print("ALL IDENTICAL" if allok else "DIFFERENCES FOUND")
    return allok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--source', choices=('iron', 'loa'), required=True)
    ap.add_argument('--fsf', default=None,
                    help='training catalogue (default FSF_IRON_FILE or FSF_TRAINING_TABLE)')
    ap.add_argument('--out_dir', default=None,
                    help='output directory (default KCORR_LOA_DIR for loa; required for iron)')
    ap.add_argument('--bands', nargs='*', default=[],
                    help='extra bands to fit besides R, e.g. G Z W1 (needs K{band}_DERIVED)')
    ap.add_argument('--regions', nargs='+', default=['N', 'S'])
    ap.add_argument('--compare_to', default=None,
                    help='directory of reference files to compare with (e.g. data)')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    import kcorrections as k

    if args.out_dir is None:
        if args.source == 'iron':
            ap.error('--out_dir is required for --source iron')
        args.out_dir = str(KCORR_LOA_DIR)
    out_dir = Path(args.out_dir).expanduser().resolve()
    protected = {KCORR_CWR_DIR.resolve(), Path('data').resolve()}
    if out_dir in protected:
        sys.exit(f"refusing to write into {out_dir} (the CWR K-correction files)")
    out_dir.mkdir(parents=True, exist_ok=True)

    bands = [b.upper() for b in args.bands if b.upper() != 'R']
    names = []
    for reg in args.regions:
        names.append(f'ColourLookupTable_{reg}.fits')
        names += [f'jmext_kcorr_{reg}_{b.lower()}band_z01.dat' for b in ['R'] + bands]
    existing = [n for n in names if (out_dir / n).exists()]
    if existing and not args.overwrite:
        sys.exit(f"{out_dir} already has {existing}; use --overwrite")

    if args.source == 'iron':
        import catalogue_analysis as ca
        fsf = ca.read_fsf(args.fsf or str(FSF_IRON_FILE))
    else:
        fsf = Table.read(args.fsf or str(FSF_TRAINING_TABLE))
        print(f"read {len(fsf)} rows; meta: { {kk: fsf.meta[kk] for kk in fsf.meta if kk in ('COLOUR', 'KANCHOR', 'FSFDIR', 'DMOM0')} }")
    for b in bands:
        if f'K{b}_DERIVED' not in fsf.colnames:
            sys.exit(f"K{b}_DERIVED not in training catalogue: cannot fit band {b}")

    k.set_kcorr_dir(out_dir)
    for reg in args.regions:
        print(f"\n===== region {reg}: {np.sum(fsf['PHOTSYS'] == reg)} training galaxies")
        if bands:
            # before construct_colour_table, which replaces REST_GMR_0P1 by looked-up colours
            k.gen_kcorr(fsf, reg, colval='REST_GMR_0P1', nbins=10, write=True,
                        fill_between=True, bands=bands)
        k.construct_colour_table(fsf, reg, plot=False)

    with open(out_dir / 'README_make_kcorr.txt', 'w') as f:
        f.write(f"source={args.source} fsf={args.fsf or (FSF_IRON_FILE if args.source == 'iron' else FSF_TRAINING_TABLE)}\n"
                f"bands=R {' '.join(bands)} regions={' '.join(args.regions)}\n"
                f"command: {' '.join(sys.argv)}\n")
    print(f"\nwrote to {out_dir}:", ' '.join(names))

    if args.compare_to:
        ok = compare_dirs(out_dir, Path(args.compare_to).expanduser().resolve(), names)
        sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
