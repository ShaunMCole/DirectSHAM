"""
compare_faint_bright.py — Read-only diagnostics comparing the BGS-FAINT data
catalogue with BGS-BRIGHT, to test the premise of the FAINT mock: that FAINT
galaxies at Zfaint can be drawn from BRIGHT galaxies of the same M_SHAM at
Zbright = FaintBrightZMap.zbright(Zfaint), with the fibre cut applied after.

All absolute magnitudes are M_SHAM (paper eq. 6, global K-correction at
0.1(g-r)=0.77, H0=100):  M_SHAM = rmag - g(z),  g from faint_zmap.py.
Colours are rest-frame REST_GMR_0P1. Histograms use the WEIGHT column.

Figures (one set per region; --reg N|S|both)
  1. faint_bright_Mz_{reg}.png
     M_SHAM vs z for BRIGHT and FAINT with the apparent-magnitude limits and
     arrows Zfaint -> Zbright at fixed M_SHAM (the donor mapping).
  2. faint_bright_colour_{reg}.png   (columns: Zfaint shells)
     All samples are volume limited: each M_SHAM range is observable at every
     redshift of its shell (limits evaluated at the shell edges).
     row 1  evolution control: BRIGHT in the Zfaint shell vs BRIGHT in the
            Zbright shell, in the 0.5-mag bin just brighter than the BRIGHT
            limit at the far edge of the Zfaint shell (no fibre cut)
     row 2  FAINT in the Zfaint shell vs BRIGHT donors in the Zbright shell,
            M_SHAM from the BRIGHT limit at the near edge of the Zfaint shell
            to the FAINT limit at its far edge (the range FAINT covers at every
            redshift of the shell; the donors are complete over it too)
     row 3  ratio of number densities n_FAINT / n_donor vs colour: the fibre-cut
            selection fraction times any evolution (cf. row 1)
     A table of densities and ratios is printed.
  3. faint_fibre_{reg}.png
     (a) r_fib - r vs log10 SHAPE_R by Sersic class; (b),(c) r vs r_fib for the
     c<0 and c>=0 branches with their limits; (d) distance of r_fib below its
     limit, by branch.

Usage
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python compare_faint_bright.py --outdir $SCRATCH/faint_diag
"""

import argparse
import sys
from pathlib import Path

import fitsio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (SELECTION, BGSFAINT_RMAG_LIMIT, BGSFAINT_RFIB_LIMIT, cosmo,
                    BGS_CAT, FAINT_DATA_DIR, FAINT_DATA_DATE)
from faint_zmap import FaintBrightZMap
from faint_selection import rfib_limit

ZF_SHELLS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
HALF_DZ = 0.01   # default; --half_dz
COL_BINS = np.linspace(-0.1, 1.2, 53)


def read(path, cols, reg):
    d = fitsio.read(str(path), columns=cols)
    r = np.char.strip(np.asarray(d['reg']).astype(str))
    return d[r == reg]


def shell_volume(z0, z1):
    """Comoving shell volume per steradian [(Mpc/h)^3]; area cancels in ratios."""
    dc = cosmo.comoving_distance([z0, z1]).value
    return (dc[1] ** 3 - dc[0] ** 3) / 3.0


def whist(x, w, bins=COL_BINS):
    h, _ = np.histogram(x, bins=bins, weights=w)
    return h


def plot_Mz(B, F, zmap, reg, out, plt):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    zz = np.linspace(0.01, 0.6, 300)
    Mb, Mf = zmap.m_bright - zmap.g(zz), zmap.m_faint - zmap.g(zz)
    for a, D, name in ((ax[0], B, 'BRIGHT'), (ax[1], F, 'FAINT')):
        a.hexbin(D['Z'], D['MSHAM'], gridsize=200, bins='log', mincnt=1,
                 extent=(0, 0.6, -24, -12))
        a.plot(zz, Mb, 'r-', lw=1, label=f'r = {zmap.m_bright}')
        a.plot(zz, Mf, 'm-', lw=1, label=f'r = {zmap.m_faint}')
        for zf in ZF_SHELLS:
            M = zmap.m_faint - zmap.g(zf)
            zb = float(zmap.zbright(zf))
            a.annotate('', xy=(zb, M), xytext=(zf, M),
                       arrowprops=dict(arrowstyle='->', color='k', lw=0.8))
        a.set_xlim(0, 0.6)
        a.set_ylim(-12, -24)
        a.set_xlabel('z')
        a.set_title(f'{reg} {name}')
    ax[0].set_ylabel(r'$M^{\rm SHAM}_r - 5\log h$')
    ax[0].legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_colour(B, F, zmap, reg, out, plt, half_dz=HALF_DZ):
    n = len(ZF_SHELLS)
    fig, ax = plt.subplots(3, n, figsize=(3.0 * n, 8.5), sharex=True)
    cen = 0.5 * (COL_BINS[1:] + COL_BINS[:-1])
    print(f"\nRegion {reg}: densities in (h/Mpc)^3 x 1e3 (weighted); "
          f"ratio = n_FAINT / n_donor")
    print(f"{'Zf':>5} {'Zb':>6} {'M_FAINT range':>16} {'n_F(Zf)':>8} {'n_donor':>8} "
          f"{'ratio':>6} | {'M_ctrl range':>16} {'n_B(Zf)':>8} {'n_B(Zb)':>8} {'ratio':>6}")
    for j, zf in enumerate(ZF_SHELLS):
        zf0, zf1 = zf - half_dz, zf + half_dz
        zb0, zb1 = float(zmap.zbright(zf0)), float(zmap.zbright(zf1))
        zb = float(zmap.zbright(zf))
        Vf, Vb = shell_volume(zf0, zf1), shell_volume(zb0, zb1)
        # Volume-limited ranges: a galaxy of magnitude M is in a flux-limited
        # sample at redshift z if m_bright - g(z) < M < m_lim - g(z), and g
        # increases with z, so the common range over a shell uses its edges.
        M_lo = zmap.m_bright - zmap.g(zf0)       # FAINT bright edge, near side of shell
        M_hi = zmap.m_faint - zmap.g(zf1)        # FAINT faint edge, far side of shell
        C_hi = zmap.m_bright - zmap.g(zf1)       # BRIGHT limit, far side of shell
        C_lo = C_hi - 0.5
        # completeness checks: BRIGHT limit at the far edge of the donor shell
        M_donor = zmap.m_bright - zmap.g(zb1)
        if M_hi <= M_lo:
            print(f"  z_f={zf}: no M_SHAM range is FAINT at every z in the shell; skipped")
            for k in range(3):
                ax[k, j].set_visible(False)
            continue
        assert M_hi <= M_donor + 1e-6 and C_hi <= M_donor + 1e-6, \
            "donor shell not complete over the comparison range"

        inF = (F['Z'] >= zf0) & (F['Z'] < zf1)
        inBf = (B['Z'] >= zf0) & (B['Z'] < zf1)
        inBb = (B['Z'] >= zb0) & (B['Z'] < zb1)
        mF = inF & (F['MSHAM'] > M_lo) & (F['MSHAM'] <= M_hi)
        mD = inBb & (B['MSHAM'] > M_lo) & (B['MSHAM'] <= M_hi)
        mC1 = inBf & (B['MSHAM'] > C_lo) & (B['MSHAM'] <= C_hi)
        mC2 = inBb & (B['MSHAM'] > C_lo) & (B['MSHAM'] <= C_hi)

        hF = whist(F['REST_GMR_0P1'][mF], F['WEIGHT'][mF]) / Vf
        hD = whist(B['REST_GMR_0P1'][mD], B['WEIGHT'][mD]) / Vb
        hC1 = whist(B['REST_GMR_0P1'][mC1], B['WEIGHT'][mC1]) / Vf
        hC2 = whist(B['REST_GMR_0P1'][mC2], B['WEIGHT'][mC2]) / Vb
        nF, nD, nC1, nC2 = (np.sum(F['WEIGHT'][mF]) / Vf, np.sum(B['WEIGHT'][mD]) / Vb,
                            np.sum(B['WEIGHT'][mC1]) / Vf, np.sum(B['WEIGHT'][mC2]) / Vb)
        print(f"{zf:5.2f} {zb:6.3f} [{M_lo:6.2f},{M_hi:6.2f}] {1e3*nF:8.3f} {1e3*nD:8.3f} "
              f"{nF/nD if nD else np.nan:6.3f} | [{C_lo:6.2f},{C_hi:6.2f}] {1e3*nC1:8.3f} "
              f"{1e3*nC2:8.3f} {nC1/nC2 if nC2 else np.nan:6.3f}")

        a = ax[0, j]
        a.step(cen, hC1 / max(hC1.sum(), 1e-30), where='mid', color='C0', label=f'BRIGHT z={zf:.2f}')
        a.step(cen, hC2 / max(hC2.sum(), 1e-30), where='mid', color='C3', label=f'BRIGHT z={zb:.3f}')
        a.set_title(f'z_f=[{zf0:.2f},{zf1:.2f}] z_b=[{zb0:.3f},{zb1:.3f}]\n'
                    f'ctrl M in [{C_lo:.2f},{C_hi:.2f}]', fontsize=8)
        a = ax[1, j]
        a.step(cen, hF / max(hF.sum(), 1e-30), where='mid', color='C2', label=f'FAINT z={zf:.2f}')
        a.step(cen, hD / max(hD.sum(), 1e-30), where='mid', color='C3', label=f'donor z={zb:.3f}')
        a.set_title(f'M in [{M_lo:.2f},{M_hi:.2f}]', fontsize=8)
        a = ax[2, j]
        with np.errstate(divide='ignore', invalid='ignore'):
            a.step(cen, np.where(hD > 0, hF / hD, np.nan), where='mid', color='k',
                   label='n_FAINT / n_donor')
            a.step(cen, np.where(hC2 > 0, hC1 / hC2, np.nan), where='mid', color='C0',
                   ls=':', label='ctrl n(z_f) / n(z_b)')
        a.axhline(1, color='grey', lw=0.5)
        a.set_ylim(0, 1.6)
        a.set_xlabel('0.1(g-r)')
        for k in range(2):
            ax[k, j].legend(fontsize=6)
    ax[2, 0].legend(fontsize=6)
    ax[0, 0].set_ylabel('evolution control\n(normalised)')
    ax[1, 0].set_ylabel('FAINT vs donor\n(normalised)')
    ax[2, 0].set_ylabel('density ratio')
    fig.suptitle(f'Region {reg}: FAINT at z_f vs BRIGHT donors at z_b '
                 f'(fixed M_SHAM, volume-limited in each shell)')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_fibre(F, reg, out, plt):
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    r, rfib, c = F['rmag'], F['rfib'], F['FIBCOL']
    lim = rfib_limit(c, reg)
    blue = (c < 0) | ~np.isfinite(c)
    dfib = rfib - r
    a = ax[0, 0]
    lsr = np.log10(np.clip(F['SHAPE_R'], 0.05, None))
    a.hexbin(lsr, dfib, gridsize=120, bins='log', mincnt=1, extent=(-1.4, 1.3, 0, 3))
    sers = F['SERSIC']
    bins = np.linspace(-1.3, 1.2, 26)
    bc = 0.5 * (bins[1:] + bins[:-1])
    for lo, hi, col in ((0, 1.5, 'k'), (1.5, 3.0, 'C1'), (3.0, 99, 'r')):
        m = (sers >= lo) & (sers < hi)
        med = [np.nanmedian(dfib[m & (lsr >= b0) & (lsr < b1)])
               if np.sum(m & (lsr >= b0) & (lsr < b1)) > 50 else np.nan
               for b0, b1 in zip(bins[:-1], bins[1:])]
        a.plot(bc, med, '-', color=col, lw=1.5, label=f'Sersic [{lo},{hi})')
    a.set_xlabel('log10 SHAPE_R [arcsec] (PSF at -1.3)')
    a.set_ylabel('r_fib - r')
    a.legend(fontsize=7)
    a.set_title(f'{reg} FAINT: fibre deficit vs size')
    lb, lr = BGSFAINT_RFIB_LIMIT[reg]
    rlo, rhi = SELECTION[reg]['faint'], BGSFAINT_RMAG_LIMIT[reg]
    for a, m, l, name in ((ax[0, 1], blue, lb, 'c<0 (or undefined)'), (ax[1, 0], ~blue, lr, 'c>=0')):
        a.hexbin(r[m], rfib[m], gridsize=120, bins='log', mincnt=1,
                 extent=(rlo - 0.02, rhi + 0.02, 19.5, 22.0))
        a.axhline(l, color='r', lw=1)
        a.set_xlabel('r')
        a.set_ylabel('r_fib')
        a.set_title(f'{reg} FAINT {name}: limit {l}')
    a = ax[1, 1]
    hb = np.linspace(-2.5, 0.05, 103)
    for m, col, name in ((blue, 'C0', 'c<0'), (~blue, 'C3', 'c>=0')):
        a.hist((rfib - lim)[m], bins=hb, weights=F['WEIGHT'][m], histtype='step',
               color=col, label=name)
    a.set_xlabel('r_fib - limit')
    a.set_ylabel('weighted N')
    a.legend()
    a.set_title(f'{reg} FAINT: distance below fibre limit')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--faint', default=str(FAINT_DATA_DIR / f"BGS_FAINT_{FAINT_DATA_DATE}.fits"))
    ap.add_argument('--bright', default=str(BGS_CAT))
    ap.add_argument('--reg', default='both', choices=('N', 'S', 'both'))
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--half_dz', type=float, default=HALF_DZ,
                    help='half-width of the Zfaint shells')
    args = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    regs = ('N', 'S') if args.reg == 'both' else (args.reg,)
    bcols = ['Z', 'reg', 'rmag', 'REST_GMR_0P1', 'WEIGHT']
    fcols = bcols + ['rfib', 'FIBCOL', 'SHAPE_R', 'SERSIC']
    for reg in regs:
        zmap = FaintBrightZMap(reg)
        B = read(args.bright, bcols, reg)
        F = read(args.faint, fcols, reg)
        B = {k: np.asarray(B[k]) for k in bcols if k != 'reg'}
        F = {k: np.asarray(F[k]) for k in fcols if k != 'reg'}
        for D in (B, F):
            D['MSHAM'] = D['rmag'] - zmap.g(D['Z'])
        print(f"\nRegion {reg}: BRIGHT {len(B['Z'])}  FAINT {len(F['Z'])}")
        # sanity: FAINT M_SHAM must lie between the two limit curves
        lo = zmap.m_bright - zmap.g(F['Z'])
        hi = zmap.m_faint - zmap.g(F['Z'])
        bad = (F['MSHAM'] < lo - 1e-3) | (F['MSHAM'] > hi + 1e-3)
        print(f"  FAINT outside M_SHAM limits: {bad.sum()}")
        plot_Mz(B, F, zmap, reg, outdir / f'faint_bright_Mz_{reg}.png', plt)
        plot_colour(B, F, zmap, reg, outdir / f'faint_bright_colour_{reg}.png', plt,
                    half_dz=args.half_dz)
        plot_fibre(F, reg, outdir / f'faint_fibre_{reg}.png', plt)
        print(f"  wrote figures to {outdir}")


if __name__ == '__main__':
    main()
