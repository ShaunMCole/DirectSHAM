"""
inspect_faint.py — Read-only inspection of a DESI LSS BGS catalogue, aimed at
understanding BGS-FAINT (taken from the BGS_ANY files; there is no BGS_FAINT
data catalogue in loa-v1/LSScats/v2.1, only FAINT randoms).

Prints
  1. every column with dtype and shape, and summary statistics for numeric
     columns (min, percentiles, max, NaN count); columns are read one at a time
  2. the BGS_TARGET bit breakdown (BRIGHT / FAINT / FAINT_HIP / WISE)
  3. r and fibre-r magnitude ranges per PHOTSYS for each target class
     (checks the 19.5/19.54 and 20.175 limits and the fibre cut)

Usage (login node is fine; use --nrows for a quick random subsample)
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    L=/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v2.1
    python inspect_faint.py $L/PIP/BGS_ANY_clustering.dat.fits
    python inspect_faint.py $L/BGS_ANY_full_HPmapcut.dat.fits --nrows 2000000
"""

import argparse

import fitsio
import numpy as np

# desitarget main-survey bgs_mask bits; fallback values used only if
# desitarget is not importable (check against the printed source line).
try:
    from desitarget.targetmask import bgs_mask
    BGS_BITS = {n: int(np.log2(bgs_mask[n]))
                for n in ('BGS_BRIGHT', 'BGS_FAINT', 'BGS_FAINT_HIP', 'BGS_WISE')
                if n in bgs_mask.names()}
    BITS_SOURCE = 'desitarget.targetmask.bgs_mask'
except Exception:
    BGS_BITS = {'BGS_FAINT': 0, 'BGS_BRIGHT': 1, 'BGS_WISE': 2, 'BGS_FAINT_HIP': 3}
    BITS_SOURCE = 'HARDWIRED FALLBACK (desitarget not importable) - verify'

PCTS = (0.1, 1, 50, 99, 99.9)


def flux_to_mag(flux, mwtrans=None):
    flux = np.asarray(flux, dtype=float)
    if mwtrans is not None:
        flux = flux / np.asarray(mwtrans, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(flux > 0, 22.5 - 2.5 * np.log10(flux), np.nan)


def summarise(name, x):
    """One line of statistics for a numeric column."""
    if x.ndim > 1:
        return f"{name:24s} {str(x.dtype):>8s} shape{x.shape[1:]}  (per-element stats skipped)"
    if x.dtype.kind in 'US' or x.dtype.kind == 'O':
        u = np.unique(x)
        shown = ', '.join(str(v).strip() for v in u[:8])
        return f"{name:24s} {str(x.dtype):>8s} {len(u)} unique: {shown}{' ...' if len(u) > 8 else ''}"
    if x.dtype.kind == 'b':
        return f"{name:24s} {'bool':>8s} true frac={x.mean():.4f}"
    xf = x.astype(float)
    fin = np.isfinite(xf)
    nbad = (~fin).sum()
    if not fin.any():
        return f"{name:24s} {str(x.dtype):>8s} all non-finite"
    v = xf[fin]
    p = np.percentile(v, PCTS)
    nuniq = len(np.unique(v[:200000]))
    s = (f"{name:24s} {str(x.dtype):>8s} min={v.min():.6g}  "
         + '  '.join(f"p{q:g}={pv:.6g}" for q, pv in zip(PCTS, p))
         + f"  max={v.max():.6g}")
    if nbad:
        s += f"  nonfinite={nbad}"
    if nuniq <= 10:
        vals, cnt = np.unique(v, return_counts=True)
        s += '  values: ' + ', '.join(f"{a:g}:{c}" for a, c in zip(vals, cnt))
    return s


def mag_table(label, mag, groups):
    print(f"\n  {label}")
    print(f"  {'group':28s} {'N':>10s} {'min':>8s} {'p0.1':>8s} {'p50':>8s} "
          f"{'p99.9':>8s} {'max':>8s}")
    for gname, gm in groups:
        v = mag[gm & np.isfinite(mag)]
        if len(v) == 0:
            print(f"  {gname:28s} {0:10d}")
            continue
        p = np.percentile(v, (0.1, 50, 99.9))
        print(f"  {gname:28s} {len(v):10d} {v.min():8.3f} {p[0]:8.3f} {p[1]:8.3f} "
              f"{p[2]:8.3f} {v.max():8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('catalogue')
    ap.add_argument('--nrows', type=int, default=None,
                    help='random subsample of this many rows (default: all)')
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    with fitsio.FITS(args.catalogue) as f:
        h = f[1]
        ntot = h.get_nrows()
        cols = h.get_colnames()
        rows = None
        if args.nrows and args.nrows < ntot:
            rng = np.random.default_rng(args.seed)
            rows = np.sort(rng.choice(ntot, args.nrows, replace=False))
        nuse = ntot if rows is None else len(rows)
        print(f"File: {args.catalogue}\nRows: {ntot}  (using {nuse})  Columns: {len(cols)}")
        hdr = h.read_header()
        for k in ('EXTNAME', 'LSSVER', 'VERSPEC', 'SURVEY', 'PROGRAM', 'TRACER'):
            if k in hdr:
                print(f"  header {k} = {hdr[k]}")

        print("\n=== 1. Columns ===")
        data = {}
        keep = {'BGS_TARGET', 'PHOTSYS', 'FLUX_R', 'MW_TRANSMISSION_R',
                'FIBERFLUX_R', 'FIBERTOTFLUX_R', 'Z', 'ZWARN', 'DELTACHI2'}
        # A row subsample is read in one pass (all columns): FITS tables are
        # stored row by row, so reading scattered rows column by column
        # re-reads most of the file once per column. The full table is
        # read column by column to keep memory down.
        tab = h.read(rows=rows) if rows is not None else None
        for c in cols:
            x = tab[c] if tab is not None else h.read(columns=[c])[c]
            print(summarise(c, x), flush=True)
            if c in keep:
                data[c] = x
        del tab

    print(f"\n=== 2. BGS_TARGET bits (source: {BITS_SOURCE}) ===")
    if 'BGS_TARGET' not in data:
        print("  no BGS_TARGET column")
        return
    bt = data['BGS_TARGET'].astype(np.int64)
    has = {n: (bt & (1 << b)) != 0 for n, b in BGS_BITS.items()}
    for n, m in has.items():
        print(f"  {n:14s} bit {BGS_BITS[n]}: {m.sum():10d}  ({m.mean():.4f})")
    known = np.zeros(len(bt), dtype=np.int64)
    for b in BGS_BITS.values():
        known |= (1 << b)
    # per-region copies of the class bits: BGS_*_NORTH = bit + 8, BGS_*_SOUTH = bit + 16
    for name, b in BGS_BITS.items():
        if name != 'BGS_FAINT_HIP':
            known |= (1 << (b + 8)) | (1 << (b + 16))
    other = (bt & ~known) != 0
    print(f"  {'other bits':14s}      : {other.sum():10d}")
    vals, cnt = np.unique(bt, return_counts=True)
    print("  BGS_TARGET values: " + ', '.join(f"{v}:{c}" for v, c in zip(vals, cnt)))
    br = has.get('BGS_BRIGHT', np.zeros_like(bt, bool))
    fa = has.get('BGS_FAINT', np.zeros_like(bt, bool))
    hip = has.get('BGS_FAINT_HIP', np.zeros_like(bt, bool))
    wi = has.get('BGS_WISE', np.zeros_like(bt, bool))
    print(f"  BRIGHT&FAINT both set: {(br & fa).sum()}   FAINT_HIP without FAINT: {(hip & ~fa).sum()}"
          f"   WISE only: {(wi & ~br & ~fa).sum()}   none of the four: {(~br & ~fa & ~wi & ~hip).sum()}")

    print("\n=== 3. Magnitudes by region and target class ===")
    if 'FLUX_R' not in data:
        print("  no FLUX_R column")
        return
    mw = data.get('MW_TRANSMISSION_R')
    rmag = flux_to_mag(data['FLUX_R'], mw)
    print("  r = 22.5 - 2.5 log10(FLUX_R / MW_TRANSMISSION_R)"
          + ("" if mw is not None else "  [no MW_TRANSMISSION_R: NOT dereddened]"))
    regs = (np.char.strip(data['PHOTSYS'].astype(str)) if 'PHOTSYS' in data
            else np.full(len(bt), '?'))
    groups = []
    for reg in np.unique(regs):
        rm = regs == reg
        groups += [(f"{reg} BRIGHT", rm & br), (f"{reg} FAINT", rm & fa),
                   (f"{reg} FAINT_HIP", rm & hip), (f"{reg} WISE only", rm & wi & ~br & ~fa)]
    mag_table("r (dereddened total)", rmag, groups)
    for fc in ('FIBERFLUX_R', 'FIBERTOTFLUX_R'):
        if fc in data:
            # targeting fibre magnitudes are not dereddened in desitarget; show raw
            mag_table(f"r_fib from {fc} (not dereddened)", flux_to_mag(data[fc]), groups)

    for reg in np.unique(regs):
        rm = regs == reg
        for lim in (19.5, 19.54, 20.175, 20.215):
            print(f"  {reg}: FAINT with r < {lim:<6}: {(rm & fa & (rmag < lim)).sum():9d}"
                  f"   BRIGHT with r >= {lim:<6}: {(rm & br & (rmag >= lim)).sum():9d}")

    if 'Z' in data:
        z = data['Z'].astype(float)
        print("\n  Redshift range by class:")
        for gname, gm in groups:
            v = z[gm & np.isfinite(z)]
            if len(v):
                print(f"  {gname:28s} N={len(v):9d}  z: min={v.min():.4f} "
                      f"p50={np.median(v):.4f} p99.9={np.percentile(v, 99.9):.4f} max={v.max():.4f}")


if __name__ == '__main__':
    main()
