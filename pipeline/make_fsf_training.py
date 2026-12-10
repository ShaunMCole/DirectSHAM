"""
make_fsf_training.py — Build the FastSpecFit (FSF) training table for a new
colour look-up table and K-correction polynomials based on MODEL-ONLY
rest-frame magnitudes (no nearest-band anchoring, so no jumps in redshift).

Input: the Loa v2.0 fastspec main-bright catalogues (12 nside=1 HEALPix files;
METADATA and SPECPHOT HDUs, row-aligned, both carrying TARGETID).

Facts verified on loa v2.0 (Dec 2026):
  * FSF distance modulus = flat LCDM, Om0 = 0.315, H0 = 100 (h = 1):
      m_r,model - KCORR01_SDSS_R - ABSMAG01_SYNTH_SDSS_R = DM to 1e-4 mag
  * METADATA FLUX_* are already corrected for Galactic extinction.

Columns written (names follow kcorrections.read_fsf / construct_colour_table
/ gen_kcorr, so those can run unchanged on this table):
  TARGETID, Z, PHOTSYS
  GMAG_DRED, RMAG_DRED, ZMAG_DRED, W1MAG_DRED  observed (dereddened) mags
  OBS_GMR, gmr_obs                             observed g-r (look-up input)
  REST_GMR_0P1         model-only 0.1(g-r) = ABSMAG01_SYNTH_SDSS_G - _R
  REST_GMR_0P1_CAT     FSF catalogue 0.1(g-r) (nearest-band anchored), for comparison
  K{G,R,Z,W1}_DERIVED  model K-correction from the SAME observed band at all z:
                       K_QB = m_B,model - DM_FSF(z) - ABSMAG01_SYNTH_Q
                       (Q = 0.1g, 0.1r, 0.1z, 0.1W1 for B = g, r, z, W1)
  ABSMAG01_SDSS_R      r-anchored absolute magnitude RMAG_DRED - DM_FSF - KR_DERIVED,
                       i.e. what the r polynomials should reproduce (Q = 0)
  ABSMAG01_SDSS_R_CAT  FSF catalogue value (nearest-band anchored)
  ABSMAG01_SYNTH_SDSS_R, RCHI2_PHOT (if present)
Cuts (as read_fsf): FLUX_G, FLUX_R > 0; 0.01 < Z < 0.6; -0.25 < 0.1(g-r) < 1.5;
plus ZWARN == 0 and SPECTYPE != 'STAR' when those columns exist (--no_quality
to drop these two).

Diagnostics printed: DM check; per PHOTSYS and redshift bin, the median of
(catalogue - model) colour, overall and for red galaxies, showing where the
catalogue colours jump; optionally (--lss_check) observed g-r and r compared
with the LSS BGS_ANY full catalogue (its FLUX/MW_TRANSMISSION), i.e. the
look-up training input vs the input it is applied to.

Usage (compute node recommended: ~13M rows)
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python make_fsf_training.py --lss_check
"""

import argparse
import sys
import time
from pathlib import Path

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FSF_LOA_DIR, FSF_TRAINING_TABLE, BGS_ANY_FULL

BANDS = {'G': 'SDSS_G', 'R': 'SDSS_R', 'Z': 'SDSS_Z', 'W1': 'W1'}   # observed -> 0.1 rest band
COSMO_FSF = FlatLambdaCDM(H0=100.0, Om0=0.315)


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def mag(f):
    f = np.asarray(f, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(f > 0, 22.5 - 2.5 * np.log10(f), np.nan)


def dm_fsf(z):
    zg = np.linspace(1e-4, 0.7, 7001)
    return np.interp(z, zg, COSMO_FSF.distmod(zg).value)


def read_one(path, quality):
    with fitsio.FITS(path) as f:
        mc = f['METADATA'].get_colnames()
        sc = f['SPECPHOT'].get_colnames()
        mcols = ['TARGETID', 'Z', 'PHOTSYS'] + [f'FLUX_{b}' for b in BANDS] \
            + [c for c in ('ZWARN', 'SPECTYPE') if c in mc]
        scols = ['TARGETID'] + [f'FLUX_SYNTH_PHOTMODEL_{b}' for b in BANDS] \
            + [f'ABSMAG01_SYNTH_{q}' for q in BANDS.values()] \
            + ['ABSMAG01_SDSS_G', 'ABSMAG01_SDSS_R'] \
            + [c for c in ('RCHI2_PHOT',) if c in sc]
        m = f['METADATA'].read(columns=mcols)
        s = f['SPECPHOT'].read(columns=scols)
    if not np.array_equal(m['TARGETID'], s['TARGETID']):
        raise RuntimeError(f"{path}: METADATA and SPECPHOT rows not aligned")
    keep = (m['FLUX_G'] > 0) & (m['FLUX_R'] > 0) & (m['Z'] > 0.01) & (m['Z'] < 0.6)
    nq = 0
    if quality:
        q = np.ones(len(m), bool)
        if 'ZWARN' in m.dtype.names:
            q &= m['ZWARN'] == 0
        if 'SPECTYPE' in m.dtype.names:
            q &= np.char.strip(m['SPECTYPE'].astype(str)) != 'STAR'
        nq = np.sum(keep & ~q)
        keep &= q
    return m[keep], s[keep], len(m), nq


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fsf_dir', default=str(FSF_LOA_DIR))
    ap.add_argument('--pattern', default='fastspec-loa-main-bright-nside1-hp??.fits')
    ap.add_argument('--out', default=str(FSF_TRAINING_TABLE))
    ap.add_argument('--no_quality', action='store_true')
    ap.add_argument('--lss_check', action='store_true',
                    help='compare observed g-r, r with the LSS BGS_ANY full catalogue')
    args = ap.parse_args()

    files = sorted(Path(args.fsf_dir).glob(args.pattern))
    if not files:
        raise RuntimeError(f"no files matching {args.pattern} in {args.fsf_dir}")
    M, S = [], []
    for p in files:
        m, s, n, nq = read_one(p, not args.no_quality)
        M.append(m)
        S.append(s)
        log(f"{p.name}: {n} rows, kept {len(m)} (quality cut removed {nq})")
    m = np.concatenate(M)
    s = np.concatenate(S)
    del M, S
    z = m['Z'].astype(np.float64)
    dm = dm_fsf(z)

    t = Table()
    t['TARGETID'] = m['TARGETID']
    t['Z'] = z
    t['PHOTSYS'] = np.char.strip(m['PHOTSYS'].astype(str))
    for b in BANDS:
        t[f'{b}MAG_DRED'] = mag(m[f'FLUX_{b}']).astype(np.float32)
    t['OBS_GMR'] = (t['GMAG_DRED'] - t['RMAG_DRED']).astype(np.float32)
    t['gmr_obs'] = t['OBS_GMR']
    t['REST_GMR_0P1'] = (s['ABSMAG01_SYNTH_SDSS_G'] - s['ABSMAG01_SYNTH_SDSS_R']).astype(np.float64)
    t['REST_GMR_0P1_CAT'] = (s['ABSMAG01_SDSS_G'] - s['ABSMAG01_SDSS_R']).astype(np.float64)
    for b, q in BANDS.items():
        t[f'K{b}_DERIVED'] = mag(s[f'FLUX_SYNTH_PHOTMODEL_{b}']) - dm - s[f'ABSMAG01_SYNTH_{q}']
    t['DISTMOD_FSF'] = dm
    t['ABSMAG01_SDSS_R'] = t['RMAG_DRED'] - dm - t['KR_DERIVED']
    t['ABSMAG01_SDSS_R_CAT'] = s['ABSMAG01_SDSS_R']
    t['ABSMAG01_SYNTH_SDSS_R'] = s['ABSMAG01_SYNTH_SDSS_R']
    if 'RCHI2_PHOT' in s.dtype.names:
        t['RCHI2_PHOT'] = s['RCHI2_PHOT']

    col = t['REST_GMR_0P1']
    ok = np.isfinite(col) & (col > -0.25) & (col < 1.5) & np.isfinite(t['KR_DERIVED'])
    log(f"colour range / finite-K cut removes {np.sum(~ok)} of {len(t)}")
    t = t[ok]

    # ---- diagnostics --------------------------------------------------------
    # Below the 0.1r g->r switch FSF anchors 0.1r to observed r, so our r-anchored
    # M_r must equal the catalogue value (tests DM and dereddening conventions).
    low = t['Z'] < 0.25
    print(f"\nConvention check, z<0.25: M_r(r-anchored) - M_r(catalogue) median "
          f"{np.nanmedian((t['ABSMAG01_SDSS_R'] - t['ABSMAG01_SDSS_R_CAT'])[low]):+.5f}  (expect ~0)")
    zb = np.arange(0.05, 0.601, 0.025)
    for reg in ('N', 'S'):
        print(f"\n  PHOTSYS={reg}: catalogue - model 0.1(g-r), and r-anchored - catalogue M_r")
        print(f"  {'z':>13} {'N':>8} {'dcol all':>9} {'dcol red':>9} {'dMr all':>8}")
        for z0, z1 in zip(zb[:-1], zb[1:]):
            b = (t['PHOTSYS'] == reg) & (t['Z'] >= z0) & (t['Z'] < z1)
            if b.sum() < 100:
                continue
            d = (t['REST_GMR_0P1_CAT'] - t['REST_GMR_0P1'])[b]
            red = t['REST_GMR_0P1'][b] > 0.8
            dmr = (t['ABSMAG01_SDSS_R'] - t['ABSMAG01_SDSS_R_CAT'])[b]
            print(f"  [{z0:.3f},{z1:.3f}] {b.sum():8d} {np.median(d):9.4f} "
                  f"{np.median(d[red]) if red.any() else np.nan:9.4f} {np.nanmedian(dmr):8.4f}")

    if args.lss_check:
        log(f"LSS check against {BGS_ANY_FULL}")
        tid_t = np.asarray(t['TARGETID'])
        o = np.argsort(tid_t)
        ts = tid_t[o]
        dg, dr = [], []
        cols = ['TARGETID', 'FLUX_G', 'FLUX_R', 'MW_TRANSMISSION_G', 'MW_TRANSMISSION_R']
        with fitsio.FITS(str(BGS_ANY_FULL)) as f:
            h = f[1]
            n = h.get_nrows()
            for i0 in range(0, n, 2_000_000):
                d = h.read(columns=cols, rows=np.arange(i0, min(n, i0 + 2_000_000)))
                j = np.clip(np.searchsorted(ts, d['TARGETID']), 0, len(ts) - 1)
                hit = ts[j] == d['TARGETID']
                k = o[j[hit]]
                gl = mag(d['FLUX_G'][hit] / d['MW_TRANSMISSION_G'][hit])
                rl = mag(d['FLUX_R'][hit] / d['MW_TRANSMISSION_R'][hit])
                dr.append(np.asarray(t['RMAG_DRED'])[k] - rl)
                dg.append(np.asarray(t['OBS_GMR'])[k] - (gl - rl))
        dr, dg = np.concatenate(dr), np.concatenate(dg)
        nm = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))
        print(f"  matched {len(dr)}: r(FSF) - r(LSS) median {np.nanmedian(dr):+.4f} nmad {nm(dr):.4f}; "
              f"g-r(FSF) - g-r(LSS) median {np.nanmedian(dg):+.4f} nmad {nm(dg):.4f}")

    t.meta.update({'FSFDIR': args.fsf_dir, 'FSFPAT': args.pattern, 'COLOUR': 'model',
                   'KANCHOR': 'fixed', 'DMOM0': 0.315, 'DMH0': 100.0,
                   'QUALITY': not args.no_quality})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, overwrite=True)
    log(f"wrote {out}: {len(t)} rows")


if __name__ == '__main__':
    main()
