"""
check_fibre_flux.py — Test fibre_flux.FibreFraction against the catalogue:
predict FIBERFLUX_R = FLUX_R x fraction(MORPHTYPE, SERSIC, SHAPE_R, SHAPE_E1,
SHAPE_E2) for real galaxies at their own redshift and compare with the
catalogue FIBERFLUX_R (both raw, i.e. not dereddened; the ratio is unaffected).

Reports, per MORPHTYPE: number, median and NMAD of predicted/catalogue, the
1st/99th percentiles, the fractions within 1% and 5%, and the median of
(predicted - catalogue) fibre magnitude. With --plot, the ratio against SHAPE_R
for each type.

Usage
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python check_fibre_flux.py --cat <LOA_14thDec>/BGS_FAINT_14thDec.fits --plot $SCRATCH/fibre_check.png
"""

import argparse
import sys
from pathlib import Path

import fitsio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fibre_flux import FibreFraction

COLS = ['FLUX_R', 'FIBERFLUX_R', 'MORPHTYPE', 'SERSIC', 'SHAPE_R', 'SHAPE_E1', 'SHAPE_E2']


def nmad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--cat', required=True)
    ap.add_argument('--table', default=None, help='fibre table (default config.FIBRE_TABLE)')
    ap.add_argument('--plot', default=None)
    ap.add_argument('--nmax', type=int, default=None, help='use only the first N rows')
    ap.add_argument('--interp', default='linear', choices=('log', 'linear'),
                    help='interpolate the fraction (default) or log10(fraction)')
    args = ap.parse_args()

    have = fitsio.FITS(args.cat)[1].get_colnames()
    missing = [c for c in COLS if c not in have]
    if missing:
        sys.exit(f"catalogue lacks {missing}")
    rows = None if args.nmax is None else np.arange(args.nmax)
    d = fitsio.read(args.cat, columns=COLS, rows=rows)
    ff = FibreFraction(args.table, interp=args.interp)
    print(f"interpolation: {ff.interp}")
    print(f"table {ff.path}: PSF fraction {ff.psf:.5f}; "
          f"r grid {10**ff.logr[0]:.3g}-{10**ff.logr[-1]:.3g} arcsec; n grid {ff.sersic[0]}-{ff.sersic[-1]}")

    ok = (d['FLUX_R'] > 0) & (d['FIBERFLUX_R'] > 0)
    print(f"{len(d)} rows, {ok.sum()} with FLUX_R>0 and FIBERFLUX_R>0")
    d = d[ok]
    frac = ff.fraction(d['MORPHTYPE'], d['SERSIC'], d['SHAPE_R'], d['SHAPE_E1'], d['SHAPE_E2'])
    pred = d['FLUX_R'] * frac
    ratio = pred / d['FIBERFLUX_R']
    dmag = -2.5 * np.log10(ratio)
    t = np.char.strip(d['MORPHTYPE'].astype(str))
    print(f"radii above the table grid (clipped): {ff.n_clipped}")
    print(f"\n{'type':>5} {'N':>9} {'median':>8} {'nmad':>7} {'p1':>7} {'p99':>7} "
          f"{'<1%':>6} {'<5%':>6} {'med dmag':>9}")
    for name in ['ALL'] + sorted(set(t)):
        m = np.isfinite(ratio) if name == 'ALL' else (t == name) & np.isfinite(ratio)
        if not m.any():
            print(f"{name:>5} {np.sum(t == name):9d}   (no prediction)")
            continue
        r = ratio[m]
        print(f"{name:>5} {m.sum():9d} {np.median(r):8.4f} {nmad(r):7.4f} "
              f"{np.percentile(r, 1):7.3f} {np.percentile(r, 99):7.3f} "
              f"{np.mean(np.abs(r - 1) < 0.01):6.3f} {np.mean(np.abs(r - 1) < 0.05):6.3f} "
              f"{np.median(dmag[m]):+9.4f}")
    nan = ~np.isfinite(ratio)
    if nan.any():
        print(f"no prediction for {nan.sum()} rows; types: {dict(zip(*np.unique(t[nan], return_counts=True)))}")

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        types = [x for x in ['PSF', 'REX', 'EXP', 'DEV', 'SER'] if np.any(t == x)]
        fig, ax = plt.subplots(1, len(types), figsize=(3.6 * len(types), 3.6), sharey=True)
        ax = np.atleast_1d(ax)
        for a, name in zip(ax, types):
            m = (t == name) & np.isfinite(ratio)
            s = np.random.default_rng(1).permutation(np.flatnonzero(m))[:20000]
            a.scatter(np.clip(d['SHAPE_R'][s], 1e-2, None), ratio[s], s=1, alpha=0.3, lw=0)
            a.axhline(1, color='k', lw=0.6)
            a.set_xscale('log')
            a.set_title(f'{name} (N={m.sum()})', fontsize=9)
            a.set_xlabel('SHAPE_R (arcsec)')
        ax[0].set_ylabel('predicted / catalogue FIBERFLUX_R')
        ax[0].set_ylim(0.8, 1.2)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"wrote {args.plot}")


if __name__ == '__main__':
    main()
