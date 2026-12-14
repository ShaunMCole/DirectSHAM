"""
plot_donor_schematic.py — Explanatory figure for BGS-FAINT direct SHAM: how the
donor shell for a narrow FAINT slice is placed, in the M_r - z plane of Fig. 1
of Cole et al. (2026).

A SHAM class (galaxies with the same e-corrected M_r and rest-frame colour, hence
the same zmax and zfmax) is a horizontal line. Its members are in BRIGHT to the
left of its BRIGHT-limit curve (r = 19.5) and in FAINT between that and its
FAINT-limit curve (r = 20.175).

  (a) one colour (the global K-correction, 0.1(g-r) = KCORR_REF_GMR): the
      classes that are FAINT at the slice redshift z_f are the vertical segment between the two
      curves. The faintest of them reaches the BRIGHT limit at z_b(z_f) (the
      horizontal line), so a donor shell ending at z_b(z_f) is complete for all
      of them: the mapping at fixed M^SHAM is exact.
  (b) two extreme colours: the faintest FAINT class of each colour reaches its
      own BRIGHT limit at a different redshift; the donor shell must end at
      the smaller one (the colour margin).

The K-corrections are the pipeline's polynomials (kcorrections.DESI_KCorrection)
from --kcorr_dir (default KCORR_LOA_DIR); limits and Q from config. The donor
shell width (--shell_dz) is illustrative.

Usage
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python plot_donor_schematic.py --reg S --zf 0.40 --out donor_schematic_S.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import cosmo, SELECTION, BGSFAINT_RMAG_LIMIT, KCORR_REF_GMR, KCORR_LOA_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--kcorr_dir', default=str(KCORR_LOA_DIR))
    ap.add_argument('--reg', default='S', choices=('N', 'S'))
    ap.add_argument('--zf', type=float, default=0.40, help='slice redshift')
    ap.add_argument('--cols', nargs=2, type=float, default=[0.0, 1.1],
                    help='extreme rest-frame colours for panel (b)')
    ap.add_argument('--shell_dz', type=float, default=0.03, help='donor shell width (illustrative)')
    ap.add_argument('--zrange', nargs=2, type=float, default=[0.0, 0.6])
    ap.add_argument('--Mrange', nargs=2, type=float, default=[-24.0, -12.0])
    ap.add_argument('--out', default='donor_schematic.png')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import kcorrections
    kcorrections.set_kcorr_dir(Path(args.kcorr_dir).expanduser())
    kc = kcorrections.DESI_KCorrection(band='R', file='jmext', photsys=args.reg)

    mB = SELECTION[args.reg]['faint']
    mF = BGSFAINT_RMAG_LIMIT[args.reg]
    Q = SELECTION[args.reg]['Qevol']
    zf = args.zf

    def Mlim(z, c, m):
        z = np.atleast_1d(np.asarray(z, float))
        K = kc.k(z, np.full(z.size, c))
        out = m - cosmo.distmod(z).value - K + Q * (z - 0.1)
        return out if out.size > 1 else float(out[0])

    def zcross(c):
        """Where the faintest class FAINT at zf (colour c) reaches the BRIGHT limit."""
        Mf = Mlim(zf, c, mF)
        return brentq(lambda z: Mlim(z, c, mB) - Mf, 1e-3, zf), Mf

    zg = np.linspace(max(args.zrange[0], 0.003), args.zrange[1], 600)
    cg = KCORR_REF_GMR
    cb, cr = args.cols
    styles = {'global': (cg, 'k'), 'blue': (cb, 'C0'), 'red': (cr, 'C3')}

    fig, axs = plt.subplots(2, 2, figsize=(12.5, 10.5), gridspec_kw={'height_ratios': [1, 1]})

    def draw(ax, names, title, zoom):
        crossings = {}
        dx = {'global': 0.0, 'blue': -0.0012, 'red': 0.0012}   # separate overlapping slice bars
        for n in names:
            c, col = styles[n]
            lab = f'0.1(g-r)={c:g}' + (' (global K)' if n == 'global' else '')
            ax.plot(zg, Mlim(zg, c, mB), color=col, lw=1.6, label=f'BRIGHT limit r={mB}, {lab}')
            ax.plot(zg, Mlim(zg, c, mF), color=col, lw=1.6, ls='--', label=f'FAINT limit r={mF}, {lab}')
            zb, Mf = zcross(c)
            crossings[n] = zb
        ztop = min(crossings.values())
        zbot = ztop - args.shell_dz
        ax.axvspan(zbot, ztop, color='C2', alpha=0.15, lw=0, label='donor shell')
        for n in names:
            c, col = styles[n]
            zb, Mf = crossings[n], Mlim(zf, c, mF)
            MB = Mlim(zf, c, mB)
            # donors of the classes FAINT at the slice, inside the complete donor shell
            ax.fill_between([zbot, ztop], MB, Mf, color=col, alpha=0.30, lw=0,
                            label=('classes FAINT at $z_f$, in the donor shell' if n == names[0] else None))
            ax.plot([zf + dx[n]] * 2, [MB, Mf], color=col, lw=4, solid_capstyle='butt',
                    label=('classes FAINT at the slice' if n == names[0] else None))
            ax.plot([zb, zf], [Mf, Mf], color=col, lw=1.0, ls=':')
            ax.plot([ztop, zf], [MB, MB], color=col, lw=1.0, ls=':')
            ax.plot(zb, Mf, 'o', color=col, ms=6)
        ax.axvline(zf, color='0.6', lw=0.6)
        if zoom:
            x0, x1 = zbot - 0.02, zf + 0.02
            ys = [Mlim(z, styles[n][0], m) for n in names for z in (x0, x1) for m in (mB, mF)]
            ax.set_xlim(x0, x1)
            ax.set_ylim(min(ys) - 0.15, max(ys) + 0.15)
        else:
            ax.set_xlim(*args.zrange)
            ax.set_ylim(*args.Mrange)
            ax.axvspan(zbot - 0.02, zf + 0.02, color='0.5', alpha=0.08, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('z')
        return crossings, (zbot, ztop)

    ca_, sa = draw(axs[0, 0], ['global'], f'(a) one colour (global K), {args.reg}', False)
    draw(axs[1, 0], ['global'], f'(a) zoom: slice $z_f$={zf:.2f}', True)
    cb_, sb = draw(axs[0, 1], ['blue', 'red'], f'(b) two extreme colours, {args.reg}', False)
    draw(axs[1, 1], ['blue', 'red'], f'(b) zoom: slice $z_f$={zf:.2f}', True)
    for a in axs[:, 0]:
        a.set_ylabel(r'$M_r - 5\log h$ (e-corrected)')
    zbl, zrd = cb_['blue'], cb_['red']
    margin = abs(zbl - zrd)
    a = axs[1, 1]
    Mdots = [Mlim(zf, c, mF) for c in (cb, cr)]
    ya = max(Mdots) + 0.15                      # just fainter than both dots
    for zc, Md in ((zbl, Mdots[0]), (zrd, Mdots[1])):
        a.plot([zc, zc], [Md, ya], color='C2', lw=0.7, ls='--')
    a.annotate('', (min(zbl, zrd), ya), (max(zbl, zrd), ya),
               arrowprops=dict(arrowstyle='<->', color='C2', shrinkA=0, shrinkB=0))
    a.text(max(zbl, zrd) + 0.002, ya, f'colour margin $\\Delta z$={margin:.4f}', fontsize=9,
           color='C2', va='center')
    axs[1, 0].annotate(r'$z_b(z_f)$', (ca_['global'], Mlim(zf, cg, mF)),
                       (ca_['global'] - 0.012, Mlim(zf, cg, mF) - 0.25), fontsize=9,
                       arrowprops=dict(arrowstyle='->', lw=0.7))
    for a in axs.flat:
        a.legend(fontsize=7, loc='upper right')

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"region {args.reg}, slice z_f={zf}: BRIGHT limit {mB}, FAINT limit {mF}, Q={Q}")
    print(f"  (a) global 0.1(g-r)={cg}: z_b(z_f) = {ca_['global']:.4f}")
    print(f"  (b) 0.1(g-r)={cb}: z_b = {zbl:.4f};  0.1(g-r)={cr}: z_b = {zrd:.4f};  margin {margin:.4f}")
    print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
