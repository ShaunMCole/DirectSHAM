"""
make_fibre_table.py — Fibre-flux fraction look-up table, computed exactly as the
Legacy Surveys DR9 pipeline computes FIBERFLUX.

legacypipe (runbrick.get_fiber_fluxes, DR9.6.7) renders each source's Tractor
model on the brick pixel grid (0.262"/pix) with a 1" FWHM circular Gaussian PSF
and sums it with photutils in a circular aperture of diameter 1.5" centred on
the source. FIBERFLUX/FLUX therefore depends only on the source profile: type
(PSF, REX, EXP, DEV, SER), Sersic index, half-light radius (arcsec) and
ellipticity |e| = sqrt(e1^2 + e2^2) (not orientation: the aperture is circular).

This script renders unit-flux models on a grid of those parameters, using the
same classes legacypipe's catalogue reader uses (legacypipe.catalog
.fits_reverse_typemap; shapes as tractor EllipseE(r, e1, e2)), each averaged over
--noffsets random sub-pixel positions, and writes the fractions to FITS.

It needs Tractor and legacypipe, so run it in the DR9 legacypipe container
(Python 3.6), from a shell WITHOUT cosmodesi_env:

    shifter --image=legacysurvey/legacypipe:DR9.6.7 python make_fibre_table.py --quick --out $SCRATCH/fibre_quick.fits
    shifter --image=legacysurvey/legacypipe:DR9.6.7 python make_fibre_table.py --out <FIBRE_TABLE>

Output HDUs: FRAC_EDR (3, NE, NR) for REX, EXP, DEV; FRAC_SER (NN, NE, NR);
FRACSIG_* the scatter over sub-pixel positions; axes LOGR (log10 arcsec),
ELL (|e|), SERSIC (n); PSF fraction in the primary header (PSFFRAC).
"""

from __future__ import print_function

import argparse
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description='Fibre-flux fraction table (DR9 legacypipe definition)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--pixscale', type=float, default=0.262)
    ap.add_argument('--seeing', type=float, default=1.0, help='Gaussian FWHM, arcsec')
    ap.add_argument('--fibersize', type=float, default=1.5, help='fibre diameter, arcsec')
    ap.add_argument('--size', type=int, default=301, help='image size in pixels')
    ap.add_argument('--noffsets', type=int, default=3, help='random sub-pixel positions per grid point')
    ap.add_argument('--rmin', type=float, default=0.02)
    ap.add_argument('--rmax', type=float, default=30.0)
    ap.add_argument('--nr', type=int, default=150,
                    help='radii (150: interpolation error < 0.05%%; 50 gave ~0.1-0.6%%)')
    ap.add_argument('--ne', type=int, default=20, help='|e| grid 0 .. emax')
    ap.add_argument('--emax', type=float, default=0.95)
    ap.add_argument('--nmin', type=float, default=0.5)
    ap.add_argument('--nmax', type=float, default=6.0)
    ap.add_argument('--dn', type=float, default=0.25)
    ap.add_argument('--quick', action='store_true', help='coarse grid, 1 offset (test)')
    ap.add_argument('--seed', type=int, default=12345)
    args = ap.parse_args()
    if args.quick:
        args.nr, args.ne, args.dn, args.noffsets = 8, 4, 1.5, 1

    import photutils
    from astropy.io import fits
    from astrometry.util.util import Tan
    from tractor import GaussianMixturePSF, RaDecPos, NanoMaggies
    from tractor.image import Image
    from tractor.basics import LinearPhotoCal
    from tractor.ellipses import EllipseE
    from tractor.sersic import SersicIndex
    from tractor.galaxy import ExpGalaxy, DevGalaxy
    from tractor.sersic import SersicGalaxy
    from legacypipe.catalog import fits_reverse_typemap
    from legacypipe.survey import LegacySurveyWcs
    from tractor.tractortime import TAITime
    import astropy.time

    H = W = args.size
    ps = args.pixscale
    # as get_fiber_fluxes: 1" FWHM -> pixels FWHM -> sigma -> variance
    v = ((args.seeing / ps) / 2.35) ** 2
    psf = GaussianMixturePSF(1., 0., 0., v, v, 0.)
    targetwcs = Tan(180.0, 0.0, W / 2. + 0.5, H / 2. + 0.5,
                    -ps / 3600., 0., 0., ps / 3600., float(W), float(H))
    tai = TAITime(None, mjd=astropy.time.Time(2020.0, format='jyear').tai.mjd)
    wcs = LegacySurveyWcs(targetwcs, tai)
    data = np.zeros((H, W), np.float32)
    faketim = Image(data=data, inverr=np.ones((H, W), np.float32), psf=psf,
                    wcs=wcs, photocal=LinearPhotoCal(1., 'r'))
    fiberrad = (args.fibersize / ps) / 2.
    br = NanoMaggies(order=['r'], r=1.0)
    rng = np.random.RandomState(args.seed)
    offsets = rng.uniform(0., 1., size=(args.noffsets, 2))
    x0c, y0c = W // 2, H // 2

    def measure(make_src):
        """Mean and scatter of the aperture fraction over sub-pixel offsets."""
        fr = []
        for dx, dy in offsets:
            sx, sy = x0c + dx, y0c + dy
            ra, dec = targetwcs.pixelxy2radec(sx + 1., sy + 1.)   # Tan is 1-indexed; returns (ra, dec)
            src = make_src(RaDecPos(ra, dec))
            patch = src.getUnitFluxModelPatches(faketim)[0]
            data[:, :] = 0.
            patch.addTo(data)
            px, py = faketim.getWcs().positionToPixel(src.getPosition())
            aper = photutils.CircularAperture((px, py), fiberrad)
            f = photutils.aperture_photometry(data, aper).field('aperture_sum')[0]
            fr.append(f)
        fr = np.array(fr)
        return fr.mean(), fr.std()

    logr = np.linspace(np.log10(args.rmin), np.log10(args.rmax), args.nr)
    ell = np.linspace(0., args.emax, args.ne)
    sersic = np.arange(args.nmin, args.nmax + 1e-9, args.dn)
    t0 = time.time()

    psffrac, psfsig = measure(lambda pos: fits_reverse_typemap['PSF'](pos, br))
    print('PSF fraction %.5f (+- %.5f over offsets); analytic Gaussian %.5f'
          % (psffrac, psfsig, 1. - np.exp(-(args.fibersize / 2.) ** 2 / (2. * (args.seeing / 2.35) ** 2))))
    sys.stdout.flush()

    edr = ['REX', 'EXP', 'DEV']
    F_edr = np.zeros((3, args.ne, args.nr), np.float32)
    S_edr = np.zeros_like(F_edr)
    for k, t in enumerate(edr):
        clazz = fits_reverse_typemap[t]
        for j, e in enumerate(ell):
            if t == 'REX' and j > 0:          # REX is round: copy e=0
                F_edr[k, j], S_edr[k, j] = F_edr[k, 0], S_edr[k, 0]
                continue
            for i, lr in enumerate(logr):
                r = 10. ** lr
                F_edr[k, j, i], S_edr[k, j, i] = measure(
                    lambda pos: clazz(pos, br, EllipseE(r, e, 0.)))
        print('%s done (%.0fs)' % (t, time.time() - t0))
        sys.stdout.flush()

    clazz = fits_reverse_typemap['SER']
    F_ser = np.zeros((len(sersic), args.ne, args.nr), np.float32)
    S_ser = np.zeros_like(F_ser)
    for m, n in enumerate(sersic):
        for j, e in enumerate(ell):
            for i, lr in enumerate(logr):
                r = 10. ** lr
                F_ser[m, j, i], S_ser[m, j, i] = measure(
                    lambda pos: clazz(pos, br, EllipseE(r, e, 0.), SersicIndex(n)))
        print('SER n=%.2f done (%.0fs)' % (n, time.time() - t0))
        sys.stdout.flush()

    hdr = fits.Header()
    hdr['PSFFRAC'] = float(psffrac)
    hdr['PSFSIG'] = float(psfsig)
    hdr['PIXSCALE'] = ps
    hdr['SEEING'] = args.seeing
    hdr['FIBSIZE'] = args.fibersize
    hdr['NOFFSET'] = args.noffsets
    hdr['IMSIZE'] = args.size
    hdr['EDRTYPES'] = ','.join(edr)
    hdr['LPVERS'] = 'legacypipe container (see shifter image tag)'
    hdr['COMMENT'] = 'FIBERFLUX/FLUX as legacypipe get_fiber_fluxes (DR9.6.7): unit-flux Tractor model,'
    hdr['COMMENT'] = '1" FWHM Gaussian PSF, photutils circular aperture of diameter FIBSIZE on PIXSCALE pixels.'
    hdus = fits.HDUList([
        fits.PrimaryHDU(header=hdr),
        fits.ImageHDU(F_edr, name='FRAC_EDR'),
        fits.ImageHDU(S_edr, name='FRACSIG_EDR'),
        fits.ImageHDU(F_ser, name='FRAC_SER'),
        fits.ImageHDU(S_ser, name='FRACSIG_SER'),
        fits.ImageHDU(logr.astype(np.float64), name='LOGR'),
        fits.ImageHDU(ell.astype(np.float64), name='ELL'),
        fits.ImageHDU(sersic.astype(np.float64), name='SERSIC'),
    ])
    hdus.writeto(args.out, overwrite=True)
    print('wrote %s (%.0fs); max sub-pixel scatter: EDR %.4f, SER %.4f'
          % (args.out, time.time() - t0, S_edr.max(), S_ser.max()))


if __name__ == '__main__':
    main()
