"""
compare_catalogues.py — column-by-column comparison of two FITS catalogues.

Used to verify that a refactored or re-run pipeline stage reproduces an earlier
output: rows must be in the same order (checked on TARGETID if present, else
row count only); every common column is compared, exactly or to a tolerance.

Reports, per column: identical / max |difference| (numeric) / number of
differing values (strings, booleans); NaNs in the same places count as equal.
Columns present in only one file are listed. Exit status 0 if every common
column agrees within --atol, 1 otherwise (and 2 if the row order differs).

Usage
    python compare_catalogues.py A.fits B.fits [--atol 0] [--columns c1 c2 ...]
"""

import argparse
import sys

import fitsio
import numpy as np


def compare_column(a, b, atol):
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        na, nb = np.isnan(a), np.isnan(b)
        if np.any(na != nb):
            return False, f"NaN pattern differs ({np.sum(na != nb)} values)"
        ok = ~na
        if not ok.any():
            return True, "all NaN"
        d = np.max(np.abs(a[ok] - b[ok]))
        return d <= atol, ("identical" if d == 0 else f"max|diff| = {d:.3g}")
    if a.dtype.kind in 'iub' and b.dtype.kind in 'iub':
        d = np.max(np.abs(a.astype(np.int64) - b.astype(np.int64))) if a.size else 0
        return d <= atol, ("identical" if d == 0 else f"max|diff| = {d}")
    a = np.char.strip(a.astype(str))
    b = np.char.strip(b.astype(str))
    n = np.sum(a != b)
    return n == 0, ("identical" if n == 0 else f"{n} values differ")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--atol', type=float, default=0.0,
                    help='tolerance on numeric differences (default 0: exact)')
    ap.add_argument('--columns', nargs='+', default=None,
                    help='compare only these columns')
    ap.add_argument('--ext', default=1)
    args = ap.parse_args()

    fa, fb = fitsio.FITS(args.a), fitsio.FITS(args.b)
    ha, hb = fa[args.ext], fb[args.ext]
    ca, cb = ha.get_colnames(), hb.get_colnames()
    na, nb = ha.get_nrows(), hb.get_nrows()
    print(f"A: {args.a}  ({na} rows, {len(ca)} columns)")
    print(f"B: {args.b}  ({nb} rows, {len(cb)} columns)")
    only_a = [c for c in ca if c not in cb]
    only_b = [c for c in cb if c not in ca]
    if only_a:
        print("only in A:", ' '.join(only_a))
    if only_b:
        print("only in B:", ' '.join(only_b))
    if na != nb:
        print("ROW COUNTS DIFFER")
        sys.exit(2)
    cols = args.columns if args.columns else [c for c in ca if c in cb]
    # one sequential read per file (column-by-column reads rescan the whole
    # row-ordered table each time, which is slow for large catalogues)
    rc = list(dict.fromkeys(cols + (['TARGETID'] if 'TARGETID' in ca and 'TARGETID' in cb else [])))
    da, db = ha.read(columns=rc), hb.read(columns=rc)
    if 'TARGETID' in rc:
        if not np.array_equal(da['TARGETID'], db['TARGETID']):
            print("TARGETID ORDER DIFFERS")
            sys.exit(2)
        print("TARGETID order identical")

    bad = []
    for c in cols:
        ok, msg = compare_column(da[c], db[c], args.atol)
        print(f"  {'ok ' if ok else 'BAD'} {c:<24s} {msg}")
        if not ok:
            bad.append(c)
    print(f"\n{len(cols) - len(bad)} of {len(cols)} columns agree"
          + (f" (atol={args.atol})" if args.atol else " exactly"))
    if bad:
        print("differ:", ' '.join(bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
