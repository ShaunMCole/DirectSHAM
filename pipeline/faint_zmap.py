"""
faint_zmap.py — Redshift mapping between BGS-FAINT and BGS-BRIGHT.

For a redshift Zfaint, return the redshift Zbright at which the faintest
galaxy included in BGS-FAINT at Zfaint (in terms of the SHAM absolute
magnitude, paper eq. 6) would lie exactly on the BGS-BRIGHT
apparent-magnitude limit.

The SHAM absolute magnitude uses a single global K-correction (reference
colour 0.1(g-r) = KCORR_REF_GMR = 0.77) and the e-correction E(z) = -Q(z-0.1):

    M_SHAM = m - DM(z) - k(z, 0.77) + Q (z - 0.1)

Writing g(z) = DM(z) + k(z, 0.77) - Q (z - 0.1), the faintest M_SHAM at the
limit m_lim is m_lim - g(z), so Zbright is defined by

    g(Zbright) = g(Zfaint) - (m_FAINT - m_BRIGHT)

i.e. the difference in distance modulus plus the K- and e-correction terms
equals the difference in the magnitude limits. DM uses the analysis
cosmology (H0=100), so M_SHAM is M - 5 log h as in the paper.

The mapping is tabulated once per photometric region on a uniform Zfaint
grid and evaluated by linear interpolation. The inverse (Zbright -> Zfaint)
is also provided.

Usage
-----
    from faint_zmap import FaintBrightZMap
    zmap = FaintBrightZMap('S')
    zb = zmap.zbright(zf)        # vectorised
    zf = zmap.zfaint(zb)         # inverse

    # diagnostic table and plot (run from ~/DirectSHAM/pipeline/)
    python faint_zmap.py --plot faint_zmap.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import cosmo, SELECTION, BGSFAINT_RMAG_LIMIT, KCORR_REF_GMR


class FaintBrightZMap:
    """Linear-interpolation look-up table Zfaint <-> Zbright for one region.

    Parameters
    ----------
    reg : {'N', 'S'}
        Photometric region (sets magnitude limits and K-correction).
    zmax_faint : float
        Upper end of the tabulated Zfaint range.
    dz : float
        Spacing of the uniform Zfaint grid.
    m_bright, m_faint : float, optional
        Override the BRIGHT and FAINT apparent-magnitude limits
        (defaults: SELECTION[reg]['faint'] and BGSFAINT_RMAG_LIMIT[reg]).
    kfunc : callable, optional
        k(z) at the reference colour; defaults to the Moore et al. (2026)
        DESI_KCorrection polynomial for the region. For testing only.
    """

    def __init__(self, reg, zmax_faint=0.6, dz=1.0e-4,
                 m_bright=None, m_faint=None, kfunc=None):
        if reg not in ('N', 'S'):
            raise ValueError(f"reg must be 'N' or 'S', not {reg!r}")
        self.reg = reg
        self.m_bright = SELECTION[reg]['faint'] if m_bright is None else m_bright
        self.m_faint = BGSFAINT_RMAG_LIMIT[reg] if m_faint is None else m_faint
        self.delta_m = self.m_faint - self.m_bright
        if self.delta_m <= 0:
            raise ValueError("FAINT limit must be fainter than BRIGHT limit")
        self.Q = SELECTION[reg]['Qr']

        if kfunc is None:
            from kcorrections import DESI_KCorrection   # needs data/ symlink
            kc = DESI_KCorrection(band='R', file='jmext', photsys=reg)
            kfunc = lambda z: kc.k(z, np.full_like(z, KCORR_REF_GMR))
        self._kfunc = kfunc

        # Fine grid for g(z): logarithmic at small z (where DM -> -inf),
        # uniform above. Extends below the smallest Zbright needed.
        z_lo = np.geomspace(1.0e-7, 1.0e-2, 2000, endpoint=False)
        z_hi = np.arange(1.0e-2, zmax_faint + 2 * dz, dz / 4)
        zg = np.concatenate([z_lo, z_hi])
        gg = self.g(zg)
        if not np.all(np.diff(gg) > 0):
            bad = zg[1:][np.diff(gg) <= 0]
            raise RuntimeError(f"g(z) not monotonic near z = {bad[:5]}")

        # Uniform Zfaint grid; Zbright(0) = 0.
        self.zf_grid = np.arange(0.0, zmax_faint + 0.5 * dz, dz)
        zb = np.zeros_like(self.zf_grid)
        target = self.g(self.zf_grid[1:]) - self.delta_m
        if target[0] < gg[0]:
            raise RuntimeError("g grid does not reach low enough redshift")
        zb[1:] = np.interp(target, gg, zg)
        self.zb_grid = zb
        if not np.all(np.diff(self.zb_grid) > 0):
            raise RuntimeError("Zbright(Zfaint) not monotonic")

    def g(self, z):
        """g(z) = DM(z) + k(z, ref colour) - Q (z - 0.1); M_SHAM = m - g(z).

        Accepts a scalar or an array (kcorrections.k needs an array)."""
        z = np.asarray(z, dtype=float)
        z1 = np.atleast_1d(z)
        out = cosmo.distmod(z1).value + self._kfunc(z1) - self.Q * (z1 - 0.1)
        return out[0] if z.ndim == 0 else out.reshape(z.shape)

    def zbright(self, zfaint):
        """Zbright for given Zfaint (linear interpolation; NaN outside table)."""
        zf = np.asarray(zfaint, dtype=float)
        out = np.interp(zf, self.zf_grid, self.zb_grid)
        return np.where((zf < 0) | (zf > self.zf_grid[-1]), np.nan, out)

    def zfaint(self, zbright):
        """Inverse mapping: Zfaint for given Zbright (NaN outside table)."""
        zb = np.asarray(zbright, dtype=float)
        out = np.interp(zb, self.zb_grid, self.zf_grid)
        return np.where((zb < 0) | (zb > self.zb_grid[-1]), np.nan, out)

    def check(self, zf):
        """Residual of the defining relation, in magnitudes (should be ~0)."""
        zf = np.asarray(zf, dtype=float)
        return self.g(zf) - self.g(self.zbright(zf)) - self.delta_m


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--zmax_faint', type=float, default=0.6)
    p.add_argument('--plot', type=str, default=None, help='output PNG')
    args = p.parse_args()

    zs = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6])
    maps = {}
    for reg in ('N', 'S'):
        m = FaintBrightZMap(reg, zmax_faint=args.zmax_faint)
        maps[reg] = m
        # Pure distance-modulus version, for comparison.
        dm = cosmo.distmod
        zg = np.linspace(1e-5, args.zmax_faint, 60001)
        zb_dm = np.interp(dm(zs).value - m.delta_m, dm(zg).value, zg)
        print(f"\nRegion {reg}: m_BRIGHT={m.m_bright}  m_FAINT={m.m_faint}  "
              f"delta_m={m.delta_m:.3f}  Q={m.Q}")
        print(f"{'Zfaint':>7} {'Zbright':>8} {'ratio':>6} {'DM-only':>8} "
              f"{'resid[mag]':>11}")
        for zf, zb, zd, r in zip(zs, m.zbright(zs), zb_dm, m.check(zs)):
            print(f"{zf:7.3f} {zb:8.4f} {zb/zf:6.3f} {zd:8.4f} {r:11.2e}")
        zt = np.linspace(0.005, args.zmax_faint, 20001)
        print(f"max |resid| on fine test grid: {np.nanmax(np.abs(m.check(zt))):.2e} mag")

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(5, 6), sharex=True)
        for reg, ls in (('N', '-'), ('S', '--')):
            m = maps[reg]
            a1.plot(m.zf_grid, m.zb_grid, ls, label=reg)
            a2.plot(m.zf_grid[1:], m.zb_grid[1:] / m.zf_grid[1:], ls, label=reg)
        a1.plot([0, args.zmax_faint], [0, args.zmax_faint], ':', c='grey')
        a1.set_ylabel(r'$z_{\rm bright}$')
        a2.set_ylabel(r'$z_{\rm bright}/z_{\rm faint}$')
        a2.set_xlabel(r'$z_{\rm faint}$')
        a1.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"wrote {args.plot}")


if __name__ == '__main__':
    main()
