"""
make_release.py — Build a public release file from a cut-sky or lightcone mock.

Reads the NGC and SGC halves of the mock (the files that carry the propagated
CIGALE and FastSpecFit stellar masses and SFRs) and writes one all-sky FITS
file with:
  * the same columns, names and float32 precision for cut-sky and lightcone
    (RELEASE_COLUMNS below), plus CAP ('NGC'/'SGC') and PHOTSYS ('N'/'S');
  * rmag and gmag at the mock redshift Z — recomputed here unless the input
    header says the pipeline already did so (APPMAGZ = 'Z'), which is the case
    for mocks made after the Dec 2026 fix to make_mock.py / make_mock_snap.py;
  * a clean header: model, selection, cosmology, sky fraction, provenance;
  * units on every column (TUNIT).

Outputs
-------
cut-sky   : model_dir/BGS_BRIGHT_DR2_Uchuu_DirectSHAM_cutsky_v1.fits
lightcone : lightcone_dir/BGS_BRIGHT_DR2_Uchuu_DirectSHAM_lightcone_v1.fits

Usage (from the pipeline directory; login node is fine)
-----
python make_release.py
python make_release.py --lightcone
python make_release.py --version v2
"""

import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits import getheader
from astropy.io.fits.verify import VerifyWarning
from astropy.table import Table, vstack
import astropy.units as u

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (cosmo, cosmo_uchuu, LBOX, LIGHTCONE_SHELLS, LC_SHELL_MOCK_TEMPLATE,
                    DEFAULT_OBS_SEED, DEFAULT_SIG_LGV_REF, DEFAULT_SIG_LGV_SLOPE,
                    DEFAULT_F_COLOUR, DEFAULT_ALPHA, DEFAULT_LGV_PIVOT)
from pipeline_utils import make_paths, make_lightcone_paths, setup_logging

warnings.filterwarnings("ignore", category=VerifyWarning)

# Release columns, in order: (name, input names to accept, unit)
RELEASE_COLUMNS = [
    ("RA",           ("RA",),                "deg"),
    ("DEC",          ("DEC",),               "deg"),
    ("Z",            ("Z",),                 ""),
    ("Zobs",         ("Zobs",),              ""),
    ("Vpeak",        ("Vpeak",),             "km/s"),
    ("Mvir_all",     ("Mvir_all", "Mvir"),   "Msun/h"),
    ("Mhost",        ("Mhost",),             "Msun/h"),
    ("sub_ID",       ("sub_ID", "ID"),       ""),
    ("pid",          ("pid",),               ""),
    ("upid",         ("upid",),              ""),
    ("ABSMAG_RP1",   ("ABSMAG_RP1",),        "mag"),
    ("ABSMAG_GP1",   ("ABSMAG_GP1",),        "mag"),
    ("ABSMAG_R",     ("ABSMAG_R",),          "mag"),
    ("REST_GMR_0P1", ("REST_GMR_0P1",),      "mag"),
    ("rmag",         ("rmag",),              "mag"),
    ("gmag",         ("gmag",),              "mag"),
    ("TARGETID",     ("TARGETID",),          ""),
    ("LOGM",         ("LOGM",),              "log(Msun)"),
    ("LOGSFR",       ("LOGSFR",),            "log(Msun/yr)"),
    ("cigflag",      ("cigflag",),           ""),
    ("LOGMSTAR",     ("LOGMSTAR",),          "log(Msun)"),
    ("SFR",          ("SFR",),               "Msun/yr"),
    ("fsfflag",      ("fsfflag",),           ""),
    ("CAP",          (),                     ""),
    ("PHOTSYS",      (),                     ""),
]

# Input header keys carried into the release header unchanged
KEEP_KEYS = ["OBS_SEED", "SIGLGVREF", "SIGLGVSLP", "FCOLOUR", "ALPHA", "MIN_VPEAK", "NNVPEAK",
             "FAINT_N", "FAINT_S", "QR_N", "QR_S", "QG_N", "QG_S", "BGSFILE"]

CIGALE_VAC = "BGS_BRIGHT-loa-LSSv2.1-cigale-v1.0"
FSF_VAC = "BGS_ANY-y3gqp-parent-fsf-v1.0"
PAPER = "Cole et al. (DESI), DESI DocDB 10288"
CODE_URL = "https://github.com/ShaunMCole/DirectSHAM"


def photsys(ra, dec):
    north = (ra > 85.0) & (ra < 305.0) & (dec > 32.375)
    return np.where(north, 'N', 'S')


def cap(ra, dec):
    b = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs').galactic.b
    return np.where(b > 0, 'NGC', 'SGC')


def appmags_at_z(t, meta, log):
    """rmag, gmag at the real-space redshift Z (inverse of the K+e-corrected
    ABSMAG_RP1/ABSMAG_GP1), with the K-corrections of each PHOTSYS."""
    from kcorrections import DESI_KCorrection
    z = np.asarray(t['Z'], dtype=np.float64)
    gmr = np.asarray(t['REST_GMR_0P1'], dtype=np.float64)
    dm = 5.0 * np.log10(cosmo.luminosity_distance(z).value) + 25.0
    ps = np.char.strip(np.asarray(t['PHOTSYS']).astype(str))
    rmag = np.full(len(t), np.nan)
    gmag = np.full(len(t), np.nan)
    for reg in ('N', 'S'):
        m = ps == reg
        if not m.any():
            continue
        kr = DESI_KCorrection(band='R', file='jmext', photsys=reg).k(z[m], gmr[m])
        kg = DESI_KCorrection(band='G', file='jmext', photsys=reg).k(z[m], gmr[m])
        qr, qg = float(meta[f'QR_{reg}']), float(meta[f'QG_{reg}'])
        rmag[m] = np.asarray(t['ABSMAG_RP1'])[m] + dm[m] + kr - qr * (z[m] - 0.1)
        gmag[m] = np.asarray(t['ABSMAG_GP1'])[m] + dm[m] + kg - qg * (z[m] - 0.1)
    for name, old, new in (('rmag', t['rmag'], rmag), ('gmag', t['gmag'], gmag)):
        d = np.asarray(old, dtype=np.float64) - new
        log.info(f"  {name}: old - new median {np.nanmedian(d):+.3f}, "
                 f"5-95% [{np.nanpercentile(d, 5):+.3f}, {np.nanpercentile(d, 95):+.3f}]")
    if np.isnan(rmag).any() or np.isnan(gmag).any():
        raise RuntimeError(f"{int(np.isnan(rmag).sum())} NaN rmag, {int(np.isnan(gmag).sum())} NaN gmag")
    return rmag, gmag


def code_version():
    try:
        here = Path(__file__).resolve().parent
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def observer_position(obs_seed):
    if obs_seed == 0:
        return (LBOX / 2.0,) * 3
    from make_checkpoint import observer_position as op
    import logging
    return op(obs_seed, LBOX, logging.getLogger("make_release"))


def build(path_ngc, path_sgc, fsky_files, zinsuf_files, path_out, mocktype, version, obs_seed, log):
    for p in (path_ngc, path_sgc, *fsky_files):
        if not Path(p).exists():
            log.error(f"Input file not found: {p}")
            sys.exit(1)

    log.info(f"Reading {path_ngc}")
    ngc = Table.read(path_ngc)
    log.info(f"Reading {path_sgc}")
    sgc = Table.read(path_sgc)
    meta_in = dict(ngc.meta)
    appmag_done = (str(ngc.meta.get('APPMAGZ', '')) == 'Z' and str(sgc.meta.get('APPMAGZ', '')) == 'Z')
    n_ngc = len(ngc)
    t = vstack([ngc, sgc], metadata_conflicts='silent')
    del ngc, sgc

    t['CAP'] = cap(np.asarray(t['RA']), np.asarray(t['DEC']))
    t['PHOTSYS'] = photsys(np.asarray(t['RA']), np.asarray(t['DEC']))
    n_bad = int(np.sum(t['CAP'][:n_ngc] != 'NGC') + np.sum(t['CAP'][n_ngc:] != 'SGC'))
    if n_bad:
        log.error(f"{n_bad} rows have a CAP that disagrees with the file they came from")
        sys.exit(1)

    if appmag_done:
        log.info("Input header APPMAGZ = 'Z': rmag, gmag already at the mock redshift")
    else:
        log.info("Recomputing rmag, gmag at the mock redshift Z (input predates the pipeline fix)")
        t['rmag'], t['gmag'] = appmags_at_z(t, meta_in, log)

    # Release columns: renamed, float32, in a fixed order
    out = Table()
    units = {}
    for name, sources, unit in RELEASE_COLUMNS:
        if not sources:
            col = t[name]
        else:
            src = next((s for s in sources if s in t.colnames), None)
            if src is None:
                log.error(f"Input has none of {sources} for release column {name}")
                sys.exit(1)
            col = t[src]
        arr = np.asarray(col)
        if arr.dtype.kind == 'f':
            arr = arr.astype(np.float32)
        out[name] = arr
        units[name] = unit
    dropped = sorted(set(t.colnames) - {s for _, ss, _ in RELEASE_COLUMNS for s in ss} - {'CAP', 'PHOTSYS'})
    log.info(f"Dropped columns: {', '.join(dropped)}")
    del t

    # Header
    fsky = sum(float(getheader(str(p), 1)['FSKY']) for p in fsky_files)
    zins = [getheader(str(p), 1).get(k) for p in zinsuf_files for k in ('Z_INSUF', 'ZINSUFFY')]
    zins = [float(z) for z in zins if z is not None and float(z) > 0]
    xo, yo, zo = observer_position(obs_seed)
    h = {
        'RELEASE':  (version, 'Release version of this file'),
        'MOCKTYPE': (mocktype, 'cutsky (one snapshot) or lightcone (onion shells)'),
        'SURVEY':   ('DESI DR2 BGS BRIGHT', 'Survey sample modelled'),
        'SIM':      ('Uchuu', 'N-body simulation (2000 Mpc/h box)'),
        'PAPER':    (PAPER, 'Method and validation'),
        'CODE':     (CODE_URL, 'Pipeline code'),
        'CODEVER':  (code_version(), 'git commit of the code that wrote this file'),
        'OBS_X':    (xo, 'Observer position in the box [Mpc/h]'),
        'OBS_Y':    (yo, 'Observer position in the box [Mpc/h]'),
        'OBS_Z':    (zo, 'Observer position in the box [Mpc/h]'),
        'FSKY':     (fsky, 'Sky fraction of the footprint (NGC+SGC)'),
        'LGVPIVOT': (DEFAULT_LGV_PIVOT, 'log10 Vpeak pivot of the scatter relation'),
        'NNLUM':    (int(meta_in.get('NNLUM', meta_in.get('N_NEIGH', 50))), 'Neighbours in luminosity for colours'),
        'APPMAGZ':  ('Z', 'rmag, gmag evaluated at the real-space redshift Z'),
        'CIGVAC':   (CIGALE_VAC, 'CIGALE VAC: LOGM, LOGSFR'),
        'FSFVAC':   (FSF_VAC, 'FastSpecFit VAC: LOGMSTAR, SFR (converted to Msun)'),
        'H0':       (float(cosmo.H0.value), 'Catalogue cosmology (distances in Mpc/h)'),
        'OM0':      (float(cosmo.Om0), 'Catalogue cosmology'),
        'TCMB0':    (float(cosmo.Tcmb0.value), 'Catalogue cosmology'),
        'OM0_SIM':  (float(cosmo_uchuu.Om0), 'Uchuu cosmology (positions to redshifts)'),
    }
    if zins:
        h['ZINSUF'] = (max(zins), 'Below this z the simulation lacks subhaloes for the faintest galaxies')
    for k in KEEP_KEYS:
        if k in meta_in:
            h[k] = meta_in[k]

    # Build the HDU and its header in memory and write once: reopening the
    # file in update mode needs mmap, which fails on CFS (Errno 38).
    hdu = fits.table_to_hdu(out)
    hdr = hdu.header
    hdr['EXTNAME'] = 'MOCK'
    for k, v in h.items():
        hdr[k] = v
    for i, (name, _, _) in enumerate(RELEASE_COLUMNS, start=1):
        if units[name]:
            hdr[f'TUNIT{i}'] = units[name]
    tmp = Path(str(path_out) + ".tmp")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp, overwrite=True)
    os.replace(tmp, path_out)

    nN = int(np.sum(out['PHOTSYS'] == 'N'))
    log.info(f"Written {len(out):,} rows, {len(out.colnames)} columns (NGC {n_ngc:,}, "
             f"SGC {len(out) - n_ngc:,}; PHOTSYS N {nN:,}, S {len(out) - nN:,}); "
             f"FSKY={fsky:.6f} → {path_out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lightcone", action="store_true", help="Release the lightcone mock")
    p.add_argument("--version", default="v1", help="Release version tag (default v1)")
    p.add_argument("--obs_seed", type=int, default=DEFAULT_OBS_SEED)
    p.add_argument("--sig_lgv_ref", type=float, default=DEFAULT_SIG_LGV_REF)
    p.add_argument("--sig_lgv_slope", type=float, default=DEFAULT_SIG_LGV_SLOPE)
    p.add_argument("--f_colour", type=float, default=DEFAULT_F_COLOUR)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging("make_release")
    model = dict(sig_lgv_ref=args.sig_lgv_ref, sig_lgv_slope=args.sig_lgv_slope,
                 f_colour=args.f_colour, alpha=args.alpha)
    stem = f"BGS_BRIGHT_DR2_Uchuu_DirectSHAM_{{}}_{args.version}.fits"
    if args.lightcone:
        lc = make_lightcone_paths(**model)
        d = Path(lc["lightcone_dir"])
        snap0 = LIGHTCONE_SHELLS[0][0]
        build(lc["mock_lightcone_NGC"], lc["mock_lightcone_SGC"],
              fsky_files=(d / "mock_lightcone_N.fits", d / "mock_lightcone_S.fits"),
              zinsuf_files=[d / LC_SHELL_MOCK_TEMPLATE.format(snap=snap0, reg=r) for r in ('N', 'S')
                            if (d / LC_SHELL_MOCK_TEMPLATE.format(snap=snap0, reg=r)).exists()],
              path_out=d / stem.format("lightcone"), mocktype="lightcone",
              version=args.version, obs_seed=0, log=log)
    else:
        paths = make_paths(obs_seed=args.obs_seed, **model)
        d = Path(paths["model_dir"])
        build(paths["mock_NGC"], paths["mock_SGC"],
              fsky_files=(d / "mock_N.fits", d / "mock_S.fits"),
              zinsuf_files=[d / "mock_N.fits", d / "mock_S.fits"],
              path_out=d / stem.format("cutsky"), mocktype="cutsky",
              version=args.version, obs_seed=args.obs_seed, log=log)


if __name__ == "__main__":
    main()
