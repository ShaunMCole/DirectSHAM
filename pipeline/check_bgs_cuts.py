"""
check_bgs_cuts.py — Read-only check of the BGS target-selection cuts against a
DESI LSS BGS_ANY 'full' catalogue (which carries targeting photometry and
BGS_TARGET bits).

Cuts tested (Hahn et al. 2023):
  BRIGHT  r < 19.5
  FAINT   19.5 < r < 20.175
  BRIGHT fibre-magnitude cut (FMC):
          r_fib < 22.9 + (r - 17.8)  for r < 17.8,   r_fib < 22.9 otherwise
  FAINT fibre-colour cut:
          c = (z - W1) - 1.2 (g - r) + 1.2
          r_fib < 20.75  if c < 0,   r_fib < 21.5  if c >= 0

Each cut is evaluated with dereddened ('dered') and raw magnitudes. For every
region/class/convention the script prints the excess  x = mag - limit  of the
objects nearest the boundary (max and the top few values). A sharp edge at
x = 0 identifies the convention used by targeting; an edge at x = +0.04 in the
North would indicate a North offset.

The catalogue is read once in contiguous row chunks (only the needed columns).

Usage
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    L=/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v2.1
    python check_bgs_cuts.py $L/BGS_ANY_full_HPmapcut.dat.fits --plot bgs_cuts.png
"""

import argparse

import sys
from pathlib import Path

import fitsio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SELECTION, BGSFAINT_RFIB_LIMIT

BIT = {'BGS_FAINT': 0, 'BGS_BRIGHT': 1, 'BGS_WISE': 2, 'BGS_FAINT_HIP': 3}
COLS = ['BGS_TARGET', 'PHOTSYS', 'FLUX_G', 'FLUX_R', 'FLUX_Z', 'FLUX_W1',
        'MW_TRANSMISSION_G', 'MW_TRANSMISSION_R', 'MW_TRANSMISSION_Z',
        'MW_TRANSMISSION_W1', 'FIBERFLUX_R']


def mag(flux, trans=None):
    f = flux.astype(np.float64)
    if trans is not None:
        f = f / trans
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(f > 0, 22.5 - 2.5 * np.log10(f), np.nan).astype(np.float32)


def read_catalogue(path, chunk):
    out = {k: [] for k in ('bt', 'reg', 'r', 'r_raw', 'rfib', 'rfib_raw', 'col', 'col_raw')}
    with fitsio.FITS(path) as f:
        h = f[1]
        n = h.get_nrows()
        for i0 in range(0, n, chunk):
            d = h.read(columns=COLS, rows=np.arange(i0, min(n, i0 + chunk)))
            bt = d['BGS_TARGET'].astype(np.int64)
            keep = (bt & ((1 << BIT['BGS_FAINT']) | (1 << BIT['BGS_BRIGHT']))) != 0
            d, bt = d[keep], bt[keep]
            out['bt'].append(bt.astype(np.int32))
            out['reg'].append(np.char.strip(d['PHOTSYS'].astype(str)))
            for sfx, use in (('', True), ('_raw', False)):
                t = (lambda b: d[f'MW_TRANSMISSION_{b}']) if use else (lambda b: None)
                g, r, z, w1 = (mag(d[f'FLUX_{b}'], t(b)) for b in ('G', 'R', 'Z', 'W1'))
                out['r' + sfx].append(r)
                out['rfib' + sfx].append(mag(d['FIBERFLUX_R'], t('R')))
                out['col' + sfx].append((z - w1) - 1.2 * (g - r) + 1.2)
            print(f"  read rows {i0}-{min(n, i0 + chunk)} of {n}", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def edge(label, x, ntop=5):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        print(f"    {label:44s} (none)")
        return
    top = np.sort(x)[-ntop:][::-1]
    print(f"    {label:44s} N={len(x):9d}  max x={top[0]:+.4f}  next: "
          + ' '.join(f"{t:+.4f}" for t in top[1:])
          + f"   N(x>0)={(x > 0).sum():6d}  N(x>0.05)={(x > 0.05).sum():6d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('catalogue')
    ap.add_argument('--chunk', type=int, default=1_000_000)
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    d = read_catalogue(args.catalogue, args.chunk)
    faint = (d['bt'] & (1 << BIT['BGS_FAINT'])) != 0
    bright = (d['bt'] & (1 << BIT['BGS_BRIGHT'])) != 0
    hip = (d['bt'] & (1 << BIT['BGS_FAINT_HIP'])) != 0

    for reg in ('N', 'S'):
        rm = d['reg'] == reg
        print(f"\n===== Region {reg}:  BRIGHT {np.sum(rm & bright)}   FAINT {np.sum(rm & faint)}"
              f"   (FAINT_HIP {np.sum(rm & hip)}) =====")
        for sfx, name in (('', 'dereddened'), ('_raw', 'raw')):
            r, rfib, c = d['r' + sfx], d['rfib' + sfx], d['col' + sfx]
            print(f"  -- {name} magnitudes --")
            # total-magnitude limits: x = r - limit (upper edges), limit - r (lower edge)
            edge('BRIGHT  r - 19.5', (r - 19.5)[rm & bright])
            edge('FAINT   19.5 - r (lower edge)', (19.5 - r)[rm & faint])
            edge('FAINT   r - 20.175', (r - 20.175)[rm & faint])
            # BRIGHT fibre-magnitude cut
            lim_b = np.where(r < 17.8, 22.9 + (r - 17.8), 22.9)
            edge('BRIGHT  r_fib - FMC', (rfib - lim_b)[rm & bright])
            # FAINT fibre-colour cut
            blue, red = c < 0, c >= 0
            edge('FAINT   c<0:  r_fib - 20.75', (rfib - 20.75)[rm & faint & blue])
            edge('FAINT   c>=0: r_fib - 21.5', (rfib - 21.5)[rm & faint & red])
            edge('FAINT   c>=0: r_fib - 20.75 (should be >0 for many)',
                 (rfib - 20.75)[rm & faint & red])
            print(f"    FAINT with undefined colour (non-positive flux): "
                  f"{np.sum(rm & faint & ~np.isfinite(c))}")

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(10, 8))
        for j, reg in enumerate(('N', 'S')):
            rm = d['reg'] == reg
            m = rm & faint & np.isfinite(d['col']) & np.isfinite(d['rfib'])
            a = ax[0, j]
            a.hexbin(d['col'][m], d['rfib'][m], gridsize=150, bins='log',
                     extent=(-2, 3, 19.5, 22.2), mincnt=1)
            lb, lr = BGSFAINT_RFIB_LIMIT[reg]
            a.plot([-2, 0, 0, 3], [lb, lb, lr, lr], 'r-', lw=1)
            a.set_xlabel('(z-W1) - 1.2(g-r) + 1.2  [dered]')
            a.set_ylabel('r_fib [dered]')
            a.set_title(f'{reg} FAINT')
            m = rm & bright & np.isfinite(d['r']) & np.isfinite(d['rfib'])
            a = ax[1, j]
            a.hexbin(d['r'][m], d['rfib'][m], gridsize=150, bins='log',
                     extent=(14, 19.7, 15, 24), mincnt=1)
            off = SELECTION[reg]['faint'] - 19.5          # 0.04 North, 0 South
            rr = np.linspace(14, 19.6, 100)
            a.plot(rr, np.where(rr < 17.8, 22.9 + rr - 17.8, 22.9) + off, 'r-', lw=1)
            a.axvline(SELECTION[reg]['faint'], color='r', lw=0.8, ls=':')
            a.set_xlabel('r [dered]')
            a.set_ylabel('r_fib [dered]')
            a.set_title(f'{reg} BRIGHT')
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print(f"wrote {args.plot}")


if __name__ == '__main__':
    main()
