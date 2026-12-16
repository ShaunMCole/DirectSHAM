"""
combine_ngcsgc.py — Stitch the NGC and SGC halves of a mock (and optionally
its formock randoms) back into a single all-sky file, for release.

Each output row carries two flag columns:
  CAP      'NGC' or 'SGC'   (galactic latitude b > 0 is NGC, as in split_ngcsgc.py)
  PHOTSYS  'N' or 'S'       (photometric region: N = 85 < RA < 305 and DEC > 32.375,
                             the same geometric cut make_mock.py / make_random use)

The inputs are the NGC/SGC files, not mock_N/mock_S, because the NGC/SGC
files are the ones that carry the propagated stellar masses and SFRs
(propagate_stellar_masses.sh).

FSKY in the output header: for a mock it is the sum of the FSKY of the
photometric-region files (mock_N + mock_S), because the FSKY in the mock
NGC/SGC headers is not reliable (split_ngcsgc.py's vstack keeps only one of
the N/S values and then splits it by galaxy count).  For the randoms it is
the sum of the NGC and SGC values, which are correct.

Outputs
-------
cut-sky   : model_dir/mock_combined.fits
lightcone : lightcone_dir/mock_lightcone_combined.fits
randoms   : DATA_DATE_DIR/rancat_formock_combined.fits   (--randoms)

Usage (from ~/DirectSHAM/pipeline, defaults = the model in config.py)
-----
python combine_ngcsgc.py                  # cut-sky mock (login node is fine)
python combine_ngcsgc.py --lightcone      # lightcone mock
python combine_ngcsgc.py --randoms        # formock randoms only (compute node: ~72M rows)
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from astropy.io.fits import getheader
import astropy.units as u
from astropy.io.fits.verify import VerifyWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (DEFAULT_OBS_SEED, DEFAULT_SIG_LGV_REF, DEFAULT_SIG_LGV_SLOPE,
                    DEFAULT_F_COLOUR, DEFAULT_ALPHA)
from pipeline_utils import (make_paths, make_lightcone_paths, write_fits_meta,
                            setup_logging)

warnings.filterwarnings("ignore", category=VerifyWarning)


def photsys(ra, dec):
    """'N' for the BASS/MzLS region, 'S' otherwise (same cut as make_mock/make_random)."""
    north = (ra > 85.0) & (ra < 305.0) & (dec > 32.375)
    return np.where(north, 'N', 'S')


def cap(ra, dec):
    """'NGC' for galactic latitude b > 0, else 'SGC' (same as split_ngcsgc.py)."""
    b = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs').galactic.b
    return np.where(b > 0, 'NGC', 'SGC')


def combine(path_ngc, path_sgc, path_out, log, stage_meta, fsky_from=None):
    """fsky_from: optional (path_N, path_S) whose header FSKY values are summed."""
    for p in (path_ngc, path_sgc):
        if not p.exists():
            log.error(f"Input file not found: {p}")
            sys.exit(1)

    log.info(f"Reading {path_ngc}")
    ngc = Table.read(path_ngc)
    log.info(f"Reading {path_sgc}")
    sgc = Table.read(path_sgc)

    if set(ngc.colnames) != set(sgc.colnames):
        log.error("NGC and SGC files have different columns: "
                  f"only NGC {sorted(set(ngc.colnames) - set(sgc.colnames))}, "
                  f"only SGC {sorted(set(sgc.colnames) - set(ngc.colnames))}")
        sys.exit(1)

    fsky = None
    if fsky_from is not None:
        if all(Path(p).exists() for p in fsky_from):
            fsky = sum(float(getheader(str(p), 1)['FSKY']) for p in fsky_from)
            log.info("FSKY from " + " + ".join(Path(p).name for p in fsky_from))
        else:
            log.warning(f"FSKY files not found ({fsky_from}); FSKY left out of the header")
    elif 'FSKY' in ngc.meta and 'FSKY' in sgc.meta:
        fsky = ngc.meta['FSKY'] + sgc.meta['FSKY']

    n_ngc, n_sgc = len(ngc), len(sgc)
    out = vstack([ngc, sgc], metadata_conflicts='silent')
    del ngc, sgc

    out['CAP'] = cap(np.asarray(out['RA']), np.asarray(out['DEC']))
    out['PHOTSYS'] = photsys(np.asarray(out['RA']), np.asarray(out['DEC']))

    # Consistency: the recomputed CAP must reproduce the input split exactly
    n_bad = int(np.sum(out['CAP'][:n_ngc] != 'NGC') + np.sum(out['CAP'][n_ngc:] != 'SGC'))
    if n_bad:
        log.error(f"{n_bad} rows have a CAP that disagrees with the file they came from")
        sys.exit(1)

    out.meta.pop('REG', None)
    out.meta.pop('FSKY', None)
    if fsky is not None:
        out.meta['FSKY'] = fsky
    write_fits_meta(out.meta, stage_meta)
    out.write(path_out, overwrite=True)

    nN = int(np.sum(out['PHOTSYS'] == 'N'))
    log.info(f"Written {len(out):,} rows (NGC {n_ngc:,}, SGC {n_sgc:,}; "
             f"PHOTSYS N {nN:,}, S {len(out) - nN:,})"
             + (f"  FSKY={fsky:.6f}" if fsky is not None else "") + f" → {path_out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--obs_seed", type=int, default=DEFAULT_OBS_SEED)
    p.add_argument("--sig_lgv_ref", type=float, default=DEFAULT_SIG_LGV_REF)
    p.add_argument("--sig_lgv_slope", type=float, default=DEFAULT_SIG_LGV_SLOPE)
    p.add_argument("--f_colour", type=float, default=DEFAULT_F_COLOUR)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--lightcone", action="store_true",
                   help="Combine the lightcone mock instead of the cut-sky mock")
    p.add_argument("--randoms", action="store_true",
                   help="Combine the formock randoms (instead of a mock)")
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging("combine_ngcsgc")
    model = dict(sig_lgv_ref=args.sig_lgv_ref, sig_lgv_slope=args.sig_lgv_slope,
                 f_colour=args.f_colour, alpha=args.alpha)
    paths = make_paths(obs_seed=args.obs_seed, **model)

    if args.randoms:
        combine(paths["formock_ran_NGC"], paths["formock_ran_SGC"],
                Path(paths["formock_ran_NGC"]).with_name("rancat_formock_combined.fits"),
                log, {"STAGE": "combine_ngcsgc"})
    elif args.lightcone:
        lc = make_lightcone_paths(**model)
        lcdir = Path(lc["lightcone_dir"])
        combine(lc["mock_lightcone_NGC"], lc["mock_lightcone_SGC"],
                lcdir / "mock_lightcone_combined.fits",
                log, {"STAGE": "combine_ngcsgc"},
                fsky_from=(lcdir / "mock_lightcone_N.fits", lcdir / "mock_lightcone_S.fits"))
    else:
        combine(paths["mock_NGC"], paths["mock_SGC"],
                Path(paths["model_dir"]) / "mock_combined.fits",
                log, {"STAGE": "combine_ngcsgc"},
                fsky_from=(Path(paths["model_dir"]) / "mock_N.fits",
                           Path(paths["model_dir"]) / "mock_S.fits"))


if __name__ == "__main__":
    main()
