"""
config.py — Central configuration for the DirectSHAM pipeline.

All hardcoded paths, survey parameters, simulation parameters and
default algorithmic settings live here. Every other pipeline script
imports from this module rather than defining its own constants.

To adapt the pipeline to a new data release or a different machine,
edit this file only.
"""

import os
from pathlib import Path
from astropy.cosmology import FlatLambdaCDM

# =============================================================================
# Cosmology
# =============================================================================

# Analysis cosmology: the single definition for the whole pipeline
# (cosmology.py, used by catalogue_analysis.py, kcorrections.py and MockCode.py,
# imports it from here). All comoving distances are in Mpc/h (H0=100).
# Om0=0.315 (bgs-faint, Dec 2026): DESI fiducial (cosmoprimo DESI(),
# Omega_m=0.3152 with 0.06 eV neutrino) to <2e-4 mag in distance modulus at
# z<0.6, and FastSpecFit's DM (Om0=0.315) to <6e-5 mag. The CWR (cwr-dec2026)
# results used Om0=0.313; the CWR worktree keeps its own copies.
cosmo = FlatLambdaCDM(H0=100, Om0=0.315, Tcmb0=2.725)

# The Uchuu simulation was run with a slightly different cosmology (Om0=0.3089,
# consistent with Planck 2015).  This value is used ONLY in make_checkpoint.py
# when converting Uchuu comoving distances to redshifts.  Everywhere else the
# analysis cosmology above is used, including when pycorr converts mock
# redshifts back to distances for the clustering measurement.  The resulting
# sub-percent inconsistency in the mock redshifts is negligible.
cosmo_uchuu = FlatLambdaCDM(H0=100, Om0=0.3089, Tcmb0=2.725)


def override_cosmology(Om0):
    """Replace the analysis cosmology, for regression tests that must reproduce
    an older product (e.g. Om0=0.313 for the CWR catalogues). Must be called
    before cosmology / catalogue_analysis / kcorrections are imported, as they
    bind config.cosmo at import time."""
    import sys
    global cosmo
    for m in ('cosmology', 'catalogue_analysis', 'kcorrections', 'redshift_weights'):
        if m in sys.modules:
            raise RuntimeError(f"override_cosmology: {m} already imported; call this first")
    cosmo = FlatLambdaCDM(H0=100, Om0=Om0, Tcmb0=2.725)
    print(f"config: analysis cosmology OVERRIDDEN to {cosmo}")
    return cosmo

# =============================================================================
# Top-level directory layout
# =============================================================================

# Root of the pipeline source tree (this file's parent directory's parent).
PIPELINE_DIR = Path(__file__).resolve().parent
REPO_DIR     = PIPELINE_DIR.parent

# All large output files (catalogues, checkpoints, clustering results) live
# under DATA_DIR.  This is placed under the shared DESI CFS allocation so
# that collaborators (e.g. efdez at IAA) can read and write here without
# needing access to smcole's home directory.
# Permissions should be set with:  chmod -R g+rX <DATA_DIR>
# and the directory should belong to the desi group (gid=58102).
DATA_DIR = Path("/global/cfs/cdirs/desi/users/smcole/DirectSHAM")

# =============================================================================
# Input data files
# =============================================================================

# Date/version tags used throughout the pipeline.  Changing these here
# updates all downstream filenames automatically.
# bgs-faint: "LOA_14thDec" = loa-v1 v2.1 LSS catalogues, Loa FastSpecFit
# model-only K-corrections, Om0 = 0.315. The CWR results used "16thNov"
# (read-only; reproduce them from the CWR worktree, ~/DirectSHAM-cwr).
DATA_DATE     = "LOA_14thDec"
LSS_VERSION   = "v2.1"
DATA_DATE_DIR = DATA_DIR / DATA_DATE   # root for all date-specific files

# Processed BGS catalogue produced by Augment_BGS_cat.ipynb upstream.
# Date is kept in the filename so the file is self-describing when shared.
BGS_CAT = DATA_DATE_DIR / f"BGS_BRIGHT_{DATA_DATE}.fits"

# Official DESI parent catalogues (read-only; not produced by this pipeline).
DESI_LSS_BASE = Path(
    f"/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/{LSS_VERSION}/PIP/"
)
# Format with i=0,1,2,... to get successive random catalogue files.
DESI_RANDOMS_TEMPLATE = str(DESI_LSS_BASE / "BGS_BRIGHT_{i}_clustering.ran.fits")

# Official DESI tiles file used for the survey mask.
TILES_FILE = Path(
    "/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/tiles-BRIGHT.fits"
)

# Uchuu halo catalogue directory template (filled in with snapshot index).
UCHUU_HALODIR_TEMPLATE = (
    "/global/cfs/cdirs/desi/mocks/cai/Uchuu-SHAM/"
    "Uchuu-halo-catalogs/halodir_{index:03d}"
)

# =============================================================================
# Survey selection parameters  (per photometric region)
# =============================================================================
# Values taken directly from catalogue_analysis.selection().
# If that function is updated, update these to match.

# Sky areas in units of fraction of the full sphere (as used in ca.selection).
# Values are from Y3 (DR2) catalogues:
#   North: 3827.50 sq deg,  South: 8527.58 sq deg
_AREA_N = 3827.50 / (4 * 3.141592653589793 * (180.0 / 3.141592653589793)**2)
_AREA_S = 8527.58 / (4 * 3.141592653589793 * (180.0 / 3.141592653589793)**2)

SELECTION = {
    "N": {
        "faint":  19.54,   # BGS apparent-magnitude faint limit in the North
        "bright":  0.0,    # BGS apparent-magnitude bright limit
        "zmin":    0.01,
        "zmax":    0.60,
        "area":   _AREA_N, # sky area as fraction of full sphere
        "Qevol":   0.78,   # luminosity evolution parameter (same as Qr)
        "Qr":      0.78,   # r-band evolution correction coefficient
        "Qg":      0.91,   # g-band evolution correction coefficient
        "Qz":      0.45,   # z-band evolution correction coefficient
        "Qw1":     0.70,   # W1-band evolution correction coefficient
    },
    "S": {
        "faint":  19.50,   # BGS apparent-magnitude faint limit in the South
        "bright":  0.0,
        "zmin":    0.01,
        "zmax":    0.60,
        "area":   _AREA_S,
        "Qevol":   0.78,
        "Qr":      0.78,
        "Qg":      0.91,
        "Qz":      0.45,
        "Qw1":     0.70,
    },
}

# BGS-FAINT selection limits (dereddened magnitudes), verified against
# loa-v1 v2.1 BGS_ANY_full with check_bgs_cuts.py (Dec 7 2026). The FAINT
# bright edge is the BRIGHT limit above (SELECTION[reg]['faint']).
# North limits = South + 0.04 (BASS-DECaLS offset applied to the limits only,
# Hahn et al. 2023 Sec. 2.1), except the upper r limit: 20.22 (+0.045).
# The selection itself is coded once, in faint_selection.py.
BGSFAINT_RMAG_LIMIT = {"N": 20.22, "S": 20.175}
# Fibre-magnitude limits (Hahn et al. 2023 eq. 7): (c < 0, c >= 0),
# c = (z - W1) - 1.2 (g - r) + 1.2
BGSFAINT_RFIB_LIMIT = {"N": (20.79, 21.54), "S": (20.75, 21.50)}

# BGS-FAINT data: in the same tree as BRIGHT (BGS_FAINT_{DATA_DATE}.fits).
# (The superseded CWR-K version is in DATA_DIR / "FAINT_7thDec".)
FAINT_DATA_DATE = DATA_DATE
FAINT_DATA_DIR  = DATA_DATE_DIR
BGS_ANY_CLUSTERING = DESI_LSS_BASE / "BGS_ANY_clustering.dat.fits"
BGS_ANY_FULL       = DESI_LSS_BASE.parent / "BGS_ANY_full_HPmapcut.dat.fits"
# BGS-BRIGHT inputs to augment_bgs.py (as in Augment_BGS_cat.ipynb, FileSet='Y3').
BGS_BRIGHT_CLUSTERING = DESI_LSS_BASE / "BGS_BRIGHT_clustering.dat.fits"
BGS_BRIGHT_FULL       = DESI_LSS_BASE.parent / "BGS_BRIGHT_full_HPmapcut.dat.fits"
# BRIGHT catalogue for FAINT donors: the augmented BRIGHT catalogue itself, which
# has zfmax (the redshift at which each galaxy reaches the FAINT limit) and the
# Tractor shape columns for fibre fluxes.
BGS_DONOR_CAT      = BGS_CAT

# FastSpecFit Loa v2.0 (DR2 VAC) — source of the model-only rest-frame colours
# and fixed-band K-corrections for the new (switch-free) look-up table and
# K polynomials. Outputs go to their own directory; kcorr_data (CWR) untouched.
FSF_LOA_DIR        = Path("/global/cfs/cdirs/desi/vac/dr2/fastspecfit/loa/v2.0/catalogs")
KCORR_LOA_DIR      = DATA_DIR / "kcorr_loa_model"
FSF_TRAINING_TABLE = KCORR_LOA_DIR / "fsf_loa_v2.0_main_bright_model.fits"
# Iron FSF catalogue from which the CWR look-up tables / K polynomials
# (kcorr_data) were built, via catalogue_analysis.read_fsf.
FSF_IRON_FILE      = Path.home() / "ShaunColeDESI" / "data" / "fastspec-iron-main-bright.fits"
# The CWR K-correction directory (pipeline/data symlink target); never written.
KCORR_CWR_DIR      = DATA_DIR / "kcorr_data"
# Default K-correction directory for kcorrections.py (and so for every script
# that does not pass --kcorr_dir): the Loa model-only set on bgs-faint.
KCORR_DIR          = KCORR_LOA_DIR
# Fibre-flux fraction table (make_fibre_table.py, in the DR9 legacypipe container):
# FIBERFLUX/FLUX vs Tractor profile, 1" FWHM Gaussian seeing, 1.5" fibre.
FIBRE_TABLE        = DATA_DIR / "fibre" / "fibre_fraction_dr9.fits"
# Shape VAC with Tractor SHAPE_E1, SHAPE_E2, SERSIC by TARGETID (not in the LSS
# full catalogues); used by augment_bgs.py and make_faint_catalogue.py.
VACSHAPE_FILE      = Path.home() / "ShaunColeDESI" / "sdata" / "vac.fits"

# Sky mask boundaries that define North vs South within the DESI footprint.
# North: RA in [85, 305] AND DEC > 32.375 (AND inside official mask).
# South: inside official mask AND NOT North.
NORTH_RA_MIN  =  85.0
NORTH_RA_MAX  = 305.0
NORTH_DEC_MIN =  32.375

# =============================================================================
# Uchuu simulation parameters
# =============================================================================

LBOX           = 2000.0   # Simulation box side length [Mpc/h]
FRAC_BOX       = 0.8      # Sphere radius = FRAC_BOX * LBOX
SNAPSHOT_INDEX = 45       # Snapshot used for cut-sky mocks (z ≈ 0.19)

# Columns to read from the Uchuu hdf5 files.
# Assembly-history proxies (Consistent Trees columns):
#   Mpeak_Scale    — scale factor at which Mpeak was reached (≈ infall time for
#                    satellites; equals the snapshot scale for growing centrals)
#   Halfmass_Scale — scale factor at which the main progenitor first reached
#                    0.5*Mpeak (formation time; age matching)
#   Starve_Scale   — derived, min(Halfmass_Scale, Mpeak_Scale): formation time
#                    for growing centrals, the earlier of formation and infall
#                    for satellites (cf. Hearin & Watson 2013 z_starve, without
#                    the characteristic-mass term)
# ALPHA_PROXY feeds the alpha_v term of the Vpeak scatter (pre-scatter FracZpeak);
# COLOUR_PROXY drives the colour assignment (post-scatter FracZpeak).
#
# DEFAULT_ASSEMBLY_PROXY sets BOTH. Changing this one line changes the default
# model for every script (checkpoint, mock, clustering, plots).
#
# Overrides, in order of precedence (environment variables, so that all scripts
# in a run agree on the model directory):
#   DIRECTSHAM_ALPHA_PROXY / DIRECTSHAM_COLOUR_PROXY  — set one term only
#   DIRECTSHAM_PROXY                                  — set both terms
#
# Model-directory suffix = colour tag + alpha tag, so existing directories keep
# their names:  Mpeak/Mpeak -> ""   colour Halfmass, alpha Mpeak -> "_hm"
#               colour Starve, alpha Mpeak -> "_st"
#               colour Halfmass, alpha Halfmass -> "_hm_ahm"
DEFAULT_ASSEMBLY_PROXY = "Halfmass_Scale"   # Dec 2 2026: was "Mpeak_Scale" (Mpeak = satellite infall, not formation)

_PROXY_BOTH  = os.environ.get("DIRECTSHAM_PROXY", DEFAULT_ASSEMBLY_PROXY)
ALPHA_PROXY  = os.environ.get("DIRECTSHAM_ALPHA_PROXY",  _PROXY_BOTH)
COLOUR_PROXY = os.environ.get("DIRECTSHAM_COLOUR_PROXY", _PROXY_BOTH)
COLOUR_PROXY_TAGS = {"Mpeak_Scale": "", "Halfmass_Scale": "_hm",  "Starve_Scale": "_st"}
ALPHA_PROXY_TAGS  = {"Mpeak_Scale": "", "Halfmass_Scale": "_ahm", "Starve_Scale": "_ast"}
for _name, _val in (("alpha", ALPHA_PROXY), ("colour", COLOUR_PROXY)):
    if _val not in COLOUR_PROXY_TAGS:
        raise ValueError(f"{_name} proxy {_val!r} must be one of {list(COLOUR_PROXY_TAGS)}")
MODEL_PROXY_TAG = COLOUR_PROXY_TAGS[COLOUR_PROXY] + ALPHA_PROXY_TAGS[ALPHA_PROXY]

UCHUU_COLUMNS = (
    "id", "pid", "upid", "Mvir_all", "Vpeak",
    "x", "y", "z", "vx", "vy", "vz",
    "Mpeak_Scale",
) + (("Halfmass_Scale",)
     if {ALPHA_PROXY, COLOUR_PROXY} & {"Halfmass_Scale", "Starve_Scale"} else ())

# Minimum log10(Mvir_all / [Msun/h]) when reading Uchuu files.
MIN_LOG_MVIR = 9.0

# =============================================================================
# Random catalogue parameters
# =============================================================================

DELTA_Z  = 0.03   # Maximum redshift displacement when cloning a galaxy
NMULT    = 7      # Target oversampling factor of randoms relative to data
NSAMP    = 10     # Mean clones per galaxy per iteration in random_catalogue()
N_ITER   = 5      # Number of overdensity iterations in random_catalogue()

# Random seed used when downsampling the South randoms to match North NMULT.
NMULT_DOWNSAMPLE_SEED = 12345

# =============================================================================
# Mock catalogue parameters (defaults; overridden on the command line)
# =============================================================================

# Vpeak scatter parametrisation: sig_lgv = sig_lgv_ref + sig_lgv_slope * (log10(Vpeak) - 2.6)
# sig_lgv_ref: scatter at log10(Vpeak/km/s) = 2.6  (~Mr = -21)
# sig_lgv_slope: gradient with log10(Vpeak) (positive = more scatter for brighter/more massive haloes)
DEFAULT_SIG_LGV_REF   = 0.24   # Nov 27 2026: was 0.18 (CWR / 16thNov fiducial)
DEFAULT_SIG_LGV_SLOPE = 0.42   # Nov 27 2026: was 0.30; sigma_v held at ~0.035 at log10(Vpeak)=2.12
DEFAULT_LGV_PIVOT     = 2.6   # log10(Vpeak/[km/s]) pivot point
DEFAULT_F_COLOUR      = 0.0   # Gaussian scatter (sigma_col) in log10(COLOUR_PROXY) for assembly-bias colour assignment
DEFAULT_ALPHA         = 0.03  # Dec 2 2026: was 0.02. Assembly-history scatter amplitude (luminosity-dependent suppression, SIGMA_MIN=0.035 hardwired)
DEFAULT_SEED_FCOLOUR  = 42    # RNG seed for f_colour noise
DEFAULT_OBS_SEED = 0       # Observer position seed (0 = box centre)
MIN_VPEAK        = 70.0    # Discard subhalos below this Vpeak [km/s]
N_NEIGH_VPEAK    = 1000    # Neighbours used to compute FracZpeak
N_NEIGH_LUM      = 50      # Neighbours in luminosity for colour matching
N_ZBINS          = 200     # Number of redshift slices for SHAM

# K-correction reference colour used for the global (colour-independent)
# absolute magnitude ABSMAG_R, following the GAMA/Moore+2026 convention.
KCORR_REF_GMR = 0.77

# =============================================================================
# Filename conventions
# =============================================================================
# All filename construction is centralised in pipeline_utils.py (see
# make_paths()), which uses the templates below.  Do not construct
# filenames ad-hoc in other scripts.

# N_neigh_lum directory — sits between DATA_DATE_DIR and the model directory,
# grouping all runs with the same luminosity-neighbourhood size.
# e.g. DATA_DATE_DIR / "N_neigh_lum50/"
NLUM_DIR_TEMPLATE = "N_neigh_lum{n_neigh_lum:d}"

# Model directory name — all files for one scatter realisation live here,
# under the N_neigh_lum directory.
# e.g. DATA_DATE_DIR / "N_neigh_lum50" / "seed000_sig_lgv0.24_0.42_fc0.00_al0.03_hm_ahm/"
MODEL_DIR_TEMPLATE = ("seed{obs_seed:03d}_sig_lgv{sig_lgv_ref:.2f}_{sig_lgv_slope:.2f}"
                      "_fc{f_colour:.2f}_al{alpha:.2f}" + MODEL_PROXY_TAG)




# ------------------------------------------------------------------
# Lightcone: onion-shell snapshot/redshift/boundary definitions
# ------------------------------------------------------------------
# Each entry: (snapshot_index, z_snap, z_shell_min, z_shell_max)
# Boundaries are in real-space cosmological redshift (Z column), not Zobs.
# Snapshot redshifts from MockCode.redshift_table.
# Boundaries (Dec 3 2026) lie midway between neighbouring snapshot redshifts,
# so each shell is as close as possible to its snapshot (max offset 0.065);
# snapshot 39 added to cover 0.525-0.60. Previously Elena Fernandez-Garcia's
# boundaries 0/0.05/0.10/0.25/0.40/0.45/0.60 with snapshots 50-40 (max offset 0.11).
LIGHTCONE_SHELLS = [
    (50, 0.00, 0.000, 0.045),
    (47, 0.09, 0.045, 0.140),
    (45, 0.19, 0.140, 0.245),
    (43, 0.30, 0.245, 0.365),
    (41, 0.43, 0.365, 0.460),
    (40, 0.49, 0.460, 0.525),
    (39, 0.56, 0.525, 0.600),
]

# Directory template for a lightcone model (sits alongside MODEL_DIR_TEMPLATE
# entries inside DATA_DATE_DIR).
LIGHTCONE_DIR_TEMPLATE = (
    'lightcone_sig_lgv{sig_lgv_ref:.2f}_{sig_lgv_slope:.2f}'
    '_fc{f_colour:.2f}_al{alpha:.2f}'
) + MODEL_PROXY_TAG

# Filename templates for per-snapshot checkpoint and shell-mock files
# (relative to the lightcone model directory).
# snap is formatted as two digits with leading zero (e.g. 39, 40, … 50).
LC_SUBHALO_TEMPLATE = 'subhalos_{reg}_snap{snap:02d}.fits'
LC_SHELL_MOCK_TEMPLATE = 'shell_snap{snap:02d}_mock_{reg}.fits'

# Final assembled lightcone catalogue names (one per region).
LC_MOCK_TEMPLATE    = 'mock_lightcone_{reg}.fits'
LC_MOCK_NGC_TEMPLATE = 'mock_lightcone_NGC.fits'
LC_MOCK_SGC_TEMPLATE = 'mock_lightcone_SGC.fits'

# Lightcone clustering output sits inside lightcone_dir/clustering/
LC_CLUSTERING_TEMPLATE = (
    '{reg}_z{zmin:.2f}-{zmax:.2f}'
)


# fordata random catalogue — shared across all models; date captured by
# parent directory, so not repeated in filename.
RANCAT_FORDATA_TEMPLATE    = "rancat_fordata_{reg}.fits"
RANCAT_FORDATA_NS_TEMPLATE = "rancat_fordata.fits"        # N+S combined

# formock random catalogue — shared across all models.
RANCAT_FORMOCK_TEMPLATE     = "rancat_formock_{reg}.fits"
RANCAT_FORMOCK_NGC_TEMPLATE = "rancat_formock_NGC.fits"
RANCAT_FORMOCK_SGC_TEMPLATE = "rancat_formock_SGC.fits"

# Uchuu checkpoint file — lives inside the model directory.
# obs_seed and sig_lgv are encoded in the model directory name, not here.
SUBHALO_FITS_TEMPLATE = (
    "subhalos_{reg}_{min_vpeak:.1f}_N_neigh_vpeak{n_neigh_vpeak:04d}.fits"
)

# Mock galaxy catalogue — lives inside the model directory.
MOCK_TEMPLATE     = "mock_{reg}.fits"
MOCK_NGC_TEMPLATE = "mock_NGC.fits"
MOCK_SGC_TEMPLATE = "mock_SGC.fits"

# Clustering output — lives inside the model directory under clustering/.
# cap, mr_cut and redshift range distinguish samples within the model dir.
CLUSTERING_TEMPLATE = (
    "xi_{cap}_Mr{mr_cut:.1f}_z{zmin:.2f}-{zmax:.2f}.npy"
)

