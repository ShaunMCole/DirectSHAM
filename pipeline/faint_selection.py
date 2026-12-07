"""
faint_selection.py — Single definition of the BGS-FAINT target selection,
for use on data, clones and mock galaxies alike.

Selection (Hahn et al. 2023 eq. 7, all magnitudes dereddened; limits verified
against loa-v1 v2.1 BGS_ANY_full with check_bgs_cuts.py, Dec 2026):

    r_BRIGHT,lim(reg) <= r < r_FAINT,lim(reg)
    r_fib < rfib_lim_blue(reg)   if c <  0
    r_fib < rfib_lim_red(reg)    if c >= 0
    c = (z - W1) - 1.2 (g - r) + 1.2

North limits are the South limits + 0.04 (BASS-DECaLS offset, Hahn et al.
Sec. 2.1), except the upper r limit, which is 20.22 (+0.045) in the North.
Only the limits are offset; magnitudes are used as measured.

Objects whose colour c is undefined (non-positive W1 flux, ~0.04% of FAINT
with redshifts) are put in the c < 0 branch (r_fib < 20.75 + offset). This is
empirical: all 1337 such objects in the loa-v1 v2.1 FAINT clustering sample
have r_fib below the c < 0 limit (none between it and the c >= 0 limit),
consistent with W1 flux <= 0 giving W1 -> +inf, c -> -inf in targeting.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SELECTION, BGSFAINT_RMAG_LIMIT, BGSFAINT_RFIB_LIMIT


def flux_to_mag(flux, mwtrans=None):
    """22.5 - 2.5 log10(flux / mwtrans); NaN for non-positive flux."""
    f = np.asarray(flux, dtype=np.float64)
    if mwtrans is not None:
        f = f / np.asarray(mwtrans, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(f > 0, 22.5 - 2.5 * np.log10(f), np.nan)


def fibre_colour(gmag, rmag, zmag, w1mag):
    """c = (z - W1) - 1.2 (g - r) + 1.2  (Hahn et al. 2023 eq. 7)."""
    return (zmag - w1mag) - 1.2 * (gmag - rmag) + 1.2


def rfib_limit(colour, reg):
    """Fibre-magnitude limit for each object in region reg."""
    blue, red = BGSFAINT_RFIB_LIMIT[reg]
    c = np.asarray(colour, dtype=np.float64)
    return np.where((c < 0) | ~np.isfinite(c), blue, red)   # undefined c -> c < 0 branch


def passes_faint(rmag, rfib, colour, reg, tol=0.0):
    """Boolean mask: object satisfies the BGS-FAINT selection in region reg.

    tol (mag) widens every limit slightly; use a small value (e.g. 1e-4) only
    when validating targeted data, to absorb float32 rounding at the edges."""
    rmag = np.asarray(rmag, dtype=np.float64)
    rfib = np.asarray(rfib, dtype=np.float64)
    r_lo = SELECTION[reg]['faint']             # BRIGHT limit = FAINT bright edge
    r_hi = BGSFAINT_RMAG_LIMIT[reg]
    return ((rmag >= r_lo - tol) & (rmag < r_hi + tol)
            & (rfib < rfib_limit(colour, reg) + tol))
