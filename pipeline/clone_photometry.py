"""
clone_photometry.py — Observed photometry of a galaxy moved ("cloned") from its
redshift z_old to a new redshift z_new: dereddened g, r, z, W1 magnitudes, the
fibre magnitude and the BGS-FAINT fibre-limit colour.

The magnitudes are shifted differentially from the galaxy's own observed values,
so each galaxy keeps its individual colours (including its scatter about the
colour-binned K polynomials). For each band X = g, r, z, W1:

    m_X(new) = m_X(old) + [DM(z_new) - DM(z_old)]
                        + [K_X(z_new, c) - K_X(z_old, c)] - Q_X (z_new - z_old)

with c = REST_GMR_0P1 (unchanged by the move), K_X the K polynomials of the
galaxy's photometric region (kcorrections.DESI_KCorrection, from KCORR_DIR or
kcorr_dir) and Q_X the e-correction coefficients in config.SELECTION. For r this
is identical to going through M_r = ABSMAG_RP1 (kcorrections.ABSMAG).

The fibre magnitude keeps the galaxy's physical size:

    r_fib(new) = r(new) - 2.5 log10 fraction(MORPHTYPE, SERSIC,
                                    SHAPE_R * D_A(z_old)/D_A(z_new), SHAPE_E1, SHAPE_E2)

(fibre_flux.FibreFraction: Legacy Surveys DR9 FIBERFLUX definition). The fibre
colour is c_fib = (z - W1) - 1.2 (g - r) + 1.2 from the new magnitudes; it is NaN
where a flux was not positive (g, z or W1 magnitude from a clipped flux), which
faint_selection.rfib_limit treats as the c < 0 branch, as in the targeting.

A single redshift is used for both distance and K-correction (as in the
catalogues, where Zcos = Z).

Test (own redshift must reproduce the catalogue; shifted redshifts must agree
with the ABSMAG_RP1 route):
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python clone_photometry.py --cat <catalogue> --kcorr_dir <K dir used for it> --dz 0 0.05 0.1
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import cosmo, SELECTION
from faint_selection import fibre_colour, rfib_limit, passes_faint

BANDS = ('G', 'R', 'Z', 'W1')
MAGCOL = {'G': 'gmag', 'R': 'rmag', 'Z': 'zmag', 'W1': 'w1mag'}
QKEY = {'G': 'Qg', 'R': 'Qr', 'Z': 'Qz', 'W1': 'Qw1'}
BAD_MAG = 40.0      # Y3load_catalogues clips non-positive fluxes to 1e-10 -> 47.5 mag


class _Distances:
    """Distance modulus and angular-diameter distance by interpolation in log z."""
    def __init__(self, zmin=1e-4, zmax=1.0, n=40000):
        self.lz = np.linspace(np.log(zmin), np.log(zmax), n)
        z = np.exp(self.lz)
        self.dm = cosmo.distmod(z).value
        self.lda = np.log(cosmo.angular_diameter_distance(z).value)

    def distmod(self, z):
        return np.interp(np.log(np.asarray(z, dtype=np.float64)), self.lz, self.dm)

    def da(self, z):
        return np.exp(np.interp(np.log(np.asarray(z, dtype=np.float64)), self.lz, self.lda))


class ClonePhotometry:
    def __init__(self, kcorr_dir=None, fibre_table=None):
        import kcorrections
        if kcorr_dir is not None:
            kcorrections.set_kcorr_dir(Path(kcorr_dir).expanduser())
        self.kcorr_dir = kcorrections.KCORR_DIR
        self._k = {(reg, b): kcorrections.DESI_KCorrection(band=b, file='jmext', photsys=reg)
                   for reg in ('N', 'S') for b in BANDS}
        from fibre_flux import FibreFraction
        self.ff = FibreFraction(fibre_table)
        self.dist = _Distances()

    def K(self, band, reg, z, colour):
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        c = np.atleast_1d(np.asarray(colour, dtype=np.float64))
        return self._k[(reg, band)].k(z, c)

    def move(self, src, z_new):
        """Photometry of the galaxies in src (table-like; columns Z, reg,
        REST_GMR_0P1, gmag, rmag, zmag, w1mag, MORPHTYPE, SERSIC, SHAPE_R,
        SHAPE_E1, SHAPE_E2) moved to z_new (scalar or array). Returns a dict of
        arrays: gmag, rmag, zmag, w1mag, shape_r, fibre_frac, rfib, fibcol,
        rfib_limit, passes_faint."""
        z_old = np.asarray(src['Z'], dtype=np.float64)
        n = len(z_old)
        z_new = np.broadcast_to(np.asarray(z_new, dtype=np.float64), (n,)).copy()
        reg = np.char.strip(np.asarray(src['reg']).astype(str))
        col = np.asarray(src['REST_GMR_0P1'], dtype=np.float64)
        ddm = self.dist.distmod(z_new) - self.dist.distmod(z_old)
        out = {}
        for b in BANDS:
            m_old = np.asarray(src[MAGCOL[b]], dtype=np.float64)
            m_new = np.full(n, np.nan)
            for r in ('N', 'S'):
                s = reg == r
                if not s.any():
                    continue
                dk = self.K(b, r, z_new[s], col[s]) - self.K(b, r, z_old[s], col[s])
                m_new[s] = m_old[s] + ddm[s] + dk - SELECTION[r][QKEY[b]] * (z_new[s] - z_old[s])
            if b != 'R':
                m_new[m_old > BAD_MAG] = np.nan     # flux was not positive
            out[MAGCOL[b]] = m_new
        out['shape_r'] = np.asarray(src['SHAPE_R'], dtype=np.float64) * self.dist.da(z_old) / self.dist.da(z_new)
        out['fibre_frac'] = self.ff.fraction(src['MORPHTYPE'], src['SERSIC'], out['shape_r'],
                                             src['SHAPE_E1'], src['SHAPE_E2'])
        out['rfib'] = out['rmag'] - 2.5 * np.log10(out['fibre_frac'])
        out['fibcol'] = fibre_colour(out['gmag'], out['rmag'], out['zmag'], out['w1mag'])
        lim = np.full(n, np.nan)
        ok = np.zeros(n, bool)
        for r in ('N', 'S'):
            s = reg == r
            if s.any():
                lim[s] = rfib_limit(out['fibcol'][s], r)
                ok[s] = passes_faint(out['rmag'][s], out['rfib'][s], out['fibcol'][s], r)
        out['rfib_limit'] = lim
        out['passes_faint'] = ok
        return out


# ---------------------------------------------------------------------- test
def _nmad(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--cat', required=True, help='augmented BRIGHT or FAINT catalogue')
    ap.add_argument('--kcorr_dir', required=True, help='the K directory the catalogue was built with')
    ap.add_argument('--fibre_table', default=None)
    ap.add_argument('--dz', nargs='+', type=float, default=[0.0, 0.05, 0.1])
    ap.add_argument('--nmax', type=int, default=None, help='random subsample size')
    args = ap.parse_args()

    import fitsio
    import kcorrections as k
    names = fitsio.FITS(args.cat)[1].get_colnames()
    cols = ['Z', 'reg', 'REST_GMR_0P1', 'gmag', 'rmag', 'zmag', 'w1mag', 'ABSMAG_RP1',
            'MORPHTYPE', 'SERSIC', 'SHAPE_R', 'SHAPE_E1', 'SHAPE_E2', 'FLUX_R', 'FIBERFLUX_R']
    cols += [c for c in ('rfib', 'FIBCOL') if c in names]
    missing = [c for c in cols if c not in names]
    if missing:
        sys.exit(f"catalogue lacks {missing}")
    d = fitsio.read(args.cat, columns=cols)
    if args.nmax and args.nmax < len(d):
        d = d[np.sort(np.random.default_rng(1).choice(len(d), args.nmax, replace=False))]
    ok = (d['FLUX_R'] > 0) & (d['FIBERFLUX_R'] > 0) & np.isfinite(d['SHAPE_E1'])
    d = d[ok]
    print(f"{args.cat}: using {len(d)} galaxies")
    cp = ClonePhotometry(args.kcorr_dir, args.fibre_table)
    reg = np.char.strip(d['reg'].astype(str))
    rfib_cat = (d['rfib'] if 'rfib' in d.dtype.names
                else d['rmag'] - 2.5 * np.log10(d['FIBERFLUX_R'] / d['FLUX_R']))
    fibcol_cat = fibre_colour(np.where(d['gmag'] > BAD_MAG, np.nan, d['gmag']), d['rmag'],
                              np.where(d['zmag'] > BAD_MAG, np.nan, d['zmag']),
                              np.where(d['w1mag'] > BAD_MAG, np.nan, d['w1mag']))

    for dz in args.dz:
        z_new = d['Z'] + dz
        keep = (z_new > 0.002) & (z_new < 0.65)
        o = cp.move(d[keep], z_new[keep])
        print(f"\n=== dz = {dz:+.3f} ({keep.sum()} galaxies)")
        if dz == 0:
            for b in BANDS:
                m = MAGCOL[b]
                diff = o[m] - d[m][keep]
                print(f"  {m}: max |new - catalogue| = {np.nanmax(np.abs(diff)):.2e}")
            dr = o['rfib'] - rfib_cat[keep]
            print(f"  rfib - catalogue rfib: median {np.median(dr):+.5f} nmad {_nmad(dr):.5f} "
                  f"p1 {np.percentile(dr, 1):+.4f} p99 {np.percentile(dr, 99):+.4f}")
            dc = o['fibcol'] - fibcol_cat[keep]
            print(f"  fibcol - catalogue colour: max |diff| {np.nanmax(np.abs(dc)):.2e}; "
                  f"NaN in both: {np.sum(np.isnan(o['fibcol']) & np.isnan(fibcol_cat[keep]))}")
            if 'FIBCOL' in d.dtype.names:
                fc = d['FIBCOL'][keep]
                same = (np.isnan(fc) & np.isnan(o['fibcol'])) | (np.sign(fc) == np.sign(o['fibcol']))
                print(f"  fibre-limit branch agrees with FIBCOL for {same.mean():.5f}")
            print(f"  passes FAINT selection at own redshift: {o['passes_faint'].mean():.5f}")
        # r through the ABSMAG route must agree for any dz
        r_abs = np.full(keep.sum(), np.nan)
        for r in ('N', 'S'):
            s = reg[keep] == r
            if s.any():
                zz = z_new[keep][s]
                r_abs[s] = (d['ABSMAG_RP1'][keep][s] + cp.dist.distmod(zz)
                            + cp.K('R', r, zz, d['REST_GMR_0P1'][keep][s]) - SELECTION[r]['Qr'] * (zz - 0.1))
        print(f"  r(new) - (ABSMAG_RP1 + DM + K - Q(z-0.1)): max |diff| {np.nanmax(np.abs(o['rmag'] - r_abs)):.2e}")
        if dz != 0:
            print(f"  median shifts: dr {np.nanmedian(o['rmag'] - d['rmag'][keep]):+.3f}  "
                  f"drfib {np.nanmedian(o['rfib'] - rfib_cat[keep]):+.3f}  "
                  f"dfibcol {np.nanmedian(o['fibcol'] - fibcol_cat[keep]):+.4f}  "
                  f"shape_r ratio {np.median((o['shape_r'] / d['SHAPE_R'][keep])[d['SHAPE_R'][keep] > 0]):.4f}")
            print(f"  fraction passing the FAINT selection: {o['passes_faint'].mean():.4f}")
    print(f"\nK directory: {cp.kcorr_dir}; fibre table: {cp.ff.path}")


if __name__ == '__main__':
    main()
