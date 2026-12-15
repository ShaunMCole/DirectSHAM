"""
fibre_flux.py — Fibre fluxes from Tractor profile parameters, using the look-up
table made by make_fibre_table.py (Legacy Surveys DR9 FIBERFLUX definition:
1" FWHM Gaussian seeing, 1.5" diameter fibre). Plain numpy: runs in cosmodesi.

    ff = FibreFraction()                         # reads config.FIBRE_TABLE
    frac = ff.fraction(MORPHTYPE, SERSIC, SHAPE_R, SHAPE_E1, SHAPE_E2)
    fiberflux = flux * frac

For a clone moved from redshift z_old to z_new, keep the physical size:
    r_new = rescale_radius(SHAPE_R, z_old, z_new)   # SHAPE_R * D_A(z_old)/D_A(z_new)
and use r_new (with the clone's new total flux) in fraction().

Interpolation: bilinear in (log10 r, |e|) for REX/EXP/DEV and trilinear in
(n, |e|, log10 r) for SER, of the fraction (interp='linear', default) or of
log10(fraction) (interp='log'). With the 150-radius table, linear reproduces the
catalogue FIBERFLUX_R with median ratio 1.0000 (log: 0.9996); with a 50-radius
table linear overestimates between grid radii at large r (up to ~0.6%) and log
underestimates (~0.1%); PSF and DUP (Gaia) sources use the point-source
fraction. Radii below the grid use the smallest-radius value (the profile is then
unresolved); radii above it are clipped (counted in .n_clipped).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _interp_axis(x, grid):
    """Indices i and weights w for linear interpolation between grid[i], grid[i+1]."""
    x = np.clip(x, grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, x, side='right') - 1, 0, len(grid) - 2)
    w = (x - grid[i]) / (grid[i + 1] - grid[i])
    return i, w


class FibreFraction:
    def __init__(self, path=None, interp='linear'):
        if interp not in ('log', 'linear'):
            raise ValueError("interp must be 'log' or 'linear'")
        self.interp = interp
        from astropy.io import fits
        if path is None:
            from config import FIBRE_TABLE
            path = FIBRE_TABLE
        with fits.open(path) as h:
            self.psf = float(h[0].header['PSFFRAC'])
            self.edr_types = h[0].header['EDRTYPES'].split(',')
            self.F_edr = h['FRAC_EDR'].data.astype(np.float64)
            self.F_ser = h['FRAC_SER'].data.astype(np.float64)
            self.logr = h['LOGR'].data.astype(np.float64)
            self.ell = h['ELL'].data.astype(np.float64)
            self.sersic = h['SERSIC'].data.astype(np.float64)
            self.header = h[0].header
        if self.interp == 'log':
            self.F_edr = np.log10(self.F_edr)
            self.F_ser = np.log10(self.F_ser)
        self.path = str(path)
        self.n_clipped = 0

    def _bilinear(self, F, lr, e):
        ir, wr = _interp_axis(lr, self.logr)
        ie, we = _interp_axis(e, self.ell)
        return ((1 - we) * ((1 - wr) * F[ie, ir] + wr * F[ie, ir + 1])
                + we * ((1 - wr) * F[ie + 1, ir] + wr * F[ie + 1, ir + 1]))

    def fraction(self, morphtype, sersic, shape_r, e1, e2):
        """FIBERFLUX/FLUX for arrays of Tractor parameters (r in arcsec)."""
        t = np.char.strip(np.asarray(morphtype).astype(str))
        r = np.asarray(shape_r, dtype=np.float64)
        e = np.hypot(np.asarray(e1, dtype=np.float64), np.asarray(e2, dtype=np.float64))
        n = np.asarray(sersic, dtype=np.float64)
        lr = np.log10(np.clip(r, 1e-6, None))
        self.n_clipped = int(np.sum(lr > self.logr[-1]))
        out = np.full(r.shape, np.nan)
        out[(t == 'PSF') | (t == 'DUP')] = self.psf
        for k, name in enumerate(self.edr_types):
            m = t == name
            if m.any():
                out[m] = self._bilinear(self.F_edr[k], lr[m], e[m])
        m = t == 'SER'
        if m.any():
            im, wm = _interp_axis(n[m], self.sersic)
            lrm, em = lr[m], e[m]
            lo = np.empty(m.sum())
            hi = np.empty(m.sum())
            for j in np.unique(im):            # loop over Sersic-index bins only
                s = im == j
                lo[s] = self._bilinear(self.F_ser[j], lrm[s], em[s])
                hi[s] = self._bilinear(self.F_ser[j + 1], lrm[s], em[s])
            out[m] = (1 - wm) * lo + wm * hi
        if self.interp == 'log':
            ext = ~((t == 'PSF') | (t == 'DUP'))
            out[ext] = 10.0 ** out[ext]
        return out


def rescale_radius(shape_r, z_old, z_new, cosmo=None):
    """Angular half-light radius at z_new for fixed physical size."""
    if cosmo is None:
        from config import cosmo
    da_old = cosmo.angular_diameter_distance(np.asarray(z_old)).value
    da_new = cosmo.angular_diameter_distance(np.asarray(z_new)).value
    return np.asarray(shape_r) * da_old / da_new


def add_vac_shapes(dat, path):
    """Add SHAPE_E1, SHAPE_E2, SERSIC (Tractor shape parameters, from the shape
    VAC, e.g. sdata/vac.fits) to table dat, matched on TARGETID; NaN where
    unmatched. Duplicate TARGETIDs (brick overlaps) keep the first. Returns the
    number matched."""
    import fitsio
    vs = fitsio.read(str(path), columns=['TARGETID', 'SHAPE_E1', 'SHAPE_E2', 'SERSIC'])
    vs = vs[np.argsort(vs['TARGETID'], kind='stable')]
    first = np.concatenate([[True], vs['TARGETID'][1:] != vs['TARGETID'][:-1]])
    vs = vs[first]
    t = np.asarray(dat['TARGETID'])
    j = np.clip(np.searchsorted(vs['TARGETID'], t), 0, len(vs) - 1)
    hit = vs['TARGETID'][j] == t
    for c in ('SHAPE_E1', 'SHAPE_E2', 'SERSIC'):
        col = np.full(len(t), np.nan, np.float32)
        col[hit] = vs[c][j[hit]]
        dat[c] = col
    return int(hit.sum())
