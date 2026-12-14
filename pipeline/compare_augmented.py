"""
compare_augmented.py — Galaxy-by-galaxy comparison of two augmented BGS-BRIGHT
catalogues (augment_bgs.py outputs), e.g. the CWR-era BGS_BRIGHT_8thDec.fits
(Iron catalogue colours / K, Om0=0.313) against BGS_BRIGHT_loa.fits (Loa
model-only colours / fixed-band K, Om0=0.315).

Galaxies are matched on TARGETID. Per region (N, S) and redshift bin it reports
the median (and NMAD) of the per-galaxy differences B - A in
    REST_GMR_0P1, ABSMAG_RP1, zmax, zfmax
for all galaxies and for red ones (B colour > --red_cut), and the position of
the red-sequence peak in each catalogue (mode of the colour distribution above
--peak_min, from a smoothed histogram) — which is where the old colours showed
steps at the FSF band switches (z ~ 0.30 and ~ 0.40).

Figure (--plot): one column per region; rows: median d(colour) vs z (all, red),
median dM_r vs z, median dzmax and dzfmax vs z, red-peak colour vs z for A and B.

Usage
    python compare_augmented.py A.fits B.fits [--labels old new] [--plot out.png]
"""

import argparse

import fitsio
import numpy as np

COLS = ['TARGETID', 'Z', 'reg', 'REST_GMR_0P1', 'ABSMAG_RP1', 'zmax', 'zfmax']


def nmad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def red_peak(col, lo, hi=1.3, bw=0.01, smooth=3):
    c = col[(col > lo) & (col < hi)]
    if c.size < 200:
        return np.nan
    h, e = np.histogram(c, bins=np.arange(lo, hi + bw, bw))
    k = np.ones(smooth) / smooth
    hs = np.convolve(h, k, mode='same')
    i = np.argmax(hs)
    if 0 < i < len(hs) - 1:                 # parabolic refinement
        y0, y1, y2 = hs[i - 1], hs[i], hs[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        off = 0.0
    return 0.5 * (e[i] + e[i + 1]) + off * bw


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--labels', nargs=2, default=['A', 'B'])
    ap.add_argument('--dz', type=float, default=0.025)
    ap.add_argument('--zrange', nargs=2, type=float, default=[0.0, 0.6])
    ap.add_argument('--red_cut', type=float, default=0.8)
    ap.add_argument('--peak_min', type=float, default=0.75)
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()
    la, lb = args.labels

    A = fitsio.read(args.a, columns=COLS)
    B = fitsio.read(args.b, columns=COLS)
    if not np.array_equal(A['TARGETID'], B['TARGETID']):
        ia = np.argsort(A['TARGETID'])
        A = A[ia]
        j = np.searchsorted(A['TARGETID'], B['TARGETID'])
        j = np.clip(j, 0, len(A) - 1)
        hit = A['TARGETID'][j] == B['TARGETID']
        print(f"matched {hit.sum()} of {len(B)} (B) / {len(A)} (A) on TARGETID")
        A, B = A[j[hit]], B[hit]
    else:
        print(f"{len(A)} galaxies, identical TARGETID order")
    if np.any(A['Z'] != B['Z']):
        print(f"WARNING: Z differs for {np.sum(A['Z'] != B['Z'])} galaxies")
    reg = np.char.strip(B['reg'].astype(str))
    z = B['Z']
    d = {c: B[c].astype(float) - A[c].astype(float)
         for c in ('REST_GMR_0P1', 'ABSMAG_RP1', 'zmax', 'zfmax')}
    red = B['REST_GMR_0P1'] > args.red_cut
    edges = np.arange(args.zrange[0], args.zrange[1] + 1e-9, args.dz)
    zc = 0.5 * (edges[1:] + edges[:-1])

    print(f"\nB - A, B = {lb}, A = {la}; 'red' = {lb} colour > {args.red_cut}; "
          f"red peak = mode of colour > {args.peak_min}")
    res = {}
    for r in ('N', 'S'):
        print(f"\n=== region {r}")
        print(f"  {'z':>13} {'N':>8} {'dcol':>7} {'dcol_red':>8} {'nmad':>6} {'dMr':>7} {'nmad':>6} "
              f"{'dzmax':>8} {'dzfmax':>8} {'peak_' + la:>9} {'peak_' + lb:>9}")
        rows = []
        for z0, z1 in zip(edges[:-1], edges[1:]):
            m = (reg == r) & (z >= z0) & (z < z1)
            if m.sum() < 100:
                rows.append([np.nan] * 8)
                continue
            mr = m & red
            row = [np.median(d['REST_GMR_0P1'][m]),
                   np.median(d['REST_GMR_0P1'][mr]) if mr.any() else np.nan,
                   np.median(d['ABSMAG_RP1'][m]),
                   np.median(d['zmax'][m]), np.median(d['zfmax'][m]),
                   red_peak(A['REST_GMR_0P1'][m], args.peak_min),
                   red_peak(B['REST_GMR_0P1'][m], args.peak_min),
                   np.median(d['ABSMAG_RP1'][mr]) if mr.any() else np.nan]
            rows.append(row)
            print(f"  [{z0:.3f},{z1:.3f}] {m.sum():8d} {row[0]:+7.4f} {row[1]:+8.4f} "
                  f"{nmad(d['REST_GMR_0P1'][m]):6.4f} {row[2]:+7.4f} {nmad(d['ABSMAG_RP1'][m]):6.4f} "
                  f"{row[3]:+8.5f} {row[4]:+8.5f} {row[5]:9.4f} {row[6]:9.4f}")
        res[r] = np.array(rows)
        m = reg == r
        print(f"  all z: dcol median {np.median(d['REST_GMR_0P1'][m]):+.4f} nmad {nmad(d['REST_GMR_0P1'][m]):.4f}; "
              f"dMr median {np.median(d['ABSMAG_RP1'][m]):+.4f} nmad {nmad(d['ABSMAG_RP1'][m]):.4f}; "
              f"zmax {np.median(d['zmax'][m]):+.5f}; zfmax {np.median(d['zfmax'][m]):+.5f}")

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
        for k, r in enumerate(('N', 'S')):
            R = res[r]
            a = ax[0, k]
            a.plot(zc, R[:, 0], 'k-', label='all')
            a.plot(zc, R[:, 1], 'r-', label=f'red ({lb} > {args.red_cut})')
            a.axhline(0, color='grey', lw=0.5)
            a.set_ylabel(r'median $\Delta\,^{0.1}(g-r)$')
            a.set_title(f'{r}: {lb} $-$ {la}')
            a.legend(fontsize=8)
            a = ax[1, k]
            a.plot(zc, R[:, 2], 'k-', label='all')
            a.plot(zc, R[:, 7], 'r-', label='red')
            a.axhline(0, color='grey', lw=0.5)
            a.set_ylabel(r'median $\Delta M_r$')
            a.legend(fontsize=8)
            a = ax[2, k]
            a.plot(zc, R[:, 3], 'b-', label=r'$z_{\rm max}$')
            a.plot(zc, R[:, 4], 'm-', label=r'$z_{\rm f,max}$')
            a.axhline(0, color='grey', lw=0.5)
            a.set_ylabel(r'median $\Delta z$')
            a.legend(fontsize=8)
            a = ax[3, k]
            a.plot(zc, R[:, 5], 'k--', label=la)
            a.plot(zc, R[:, 6], 'r-', label=lb)
            a.set_ylabel('red-sequence peak colour')
            a.set_xlabel('z')
            a.legend(fontsize=8)
            for row in ax[:, k]:
                for zs in (0.30, 0.40):
                    row.axvline(zs, color='grey', ls=':', lw=0.8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"\nwrote {args.plot}")


if __name__ == '__main__':
    main()
