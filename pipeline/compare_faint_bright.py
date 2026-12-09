"""
compare_faint_bright.py — Read-only diagnostics comparing the BGS-FAINT data
catalogue with BGS-BRIGHT, to test the premise of the FAINT mock: that FAINT
galaxies at Zfaint can be drawn from BRIGHT galaxies of the same M_SHAM at
Zbright = FaintBrightZMap.zbright(Zfaint), with the fibre cut applied after.

All absolute magnitudes are M_SHAM (paper eq. 6, global K-correction at
0.1(g-r)=0.77, H0=100):  M_SHAM = rmag - g(z),  g from faint_zmap.py.
Colours are rest-frame REST_GMR_0P1. Histograms use the WEIGHT column.

Figures (one set per region; --reg N|S|both)
  1. faint_bright_Mz_{reg}.png
     M_SHAM vs z for BRIGHT and FAINT with the apparent-magnitude limits and
     arrows Zfaint -> Zbright at fixed M_SHAM (the donor mapping).
  2. faint_bright_colour_{reg}.png   (columns: Zfaint shells)
     Selections use per-galaxy zmax (BRIGHT limit) and zfmax (FAINT limit),
     computed with each galaxy's own K-correction (ca.compute_zmax), as in
     the mock construction; M_SHAM is not used here.
     row 1  evolution control: BRIGHT galaxies in the Zfaint shell and in the
            donor shell that would be in BRIGHT at the far edge of the Zfaint
            shell (zmax >= zf_hi); dashed: FSF rest-frame colours of the same
            galaxies (matched on TARGETID; --fsf), bypassing the polynomial
            K-corrections and colour look-up table
     row 2  FAINT galaxies in the Zfaint shell vs donors: BRIGHT galaxies in
            the donor shell with zmax >= zb_hi (complete throughout it), each
            weighted by the fraction of the Zfaint-shell volume in which it
            would be FAINT (zmax <= z < zfmax)
     row 3  number-density ratios vs colour; n_FAINT / n_donor is the
            fibre-cut survival fraction times evolution (cf. the control)
     The donor shell is placed at the mapping Zbright(Zfaint) or lower: a
     low-z reference sample gives the zmax distribution of galaxies that
     would be FAINT in the shell, and 'auto' lowers the shell top to its
     0.1% quantile so that the donor set is complete. Tables printed.
  3. faint_fibre_{reg}.png
     (a) r_fib - r vs log10 SHAPE_R by Sersic class; (b),(c) r vs r_fib for the
     c<0 and c>=0 branches with their limits; (d) distance of r_fib below its
     limit, by branch.

Usage
    cd ~/DirectSHAM/pipeline; cosmodesi_env
    python compare_faint_bright.py --outdir $SCRATCH/faint_diag
"""

import argparse
import sys
from pathlib import Path

import fitsio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (SELECTION, BGSFAINT_RMAG_LIMIT, BGSFAINT_RFIB_LIMIT, cosmo,
                    BGS_DONOR_CAT, FAINT_DATA_DIR, FAINT_DATA_DATE)
from faint_zmap import FaintBrightZMap
from faint_selection import rfib_limit, check_faint_limits

ZF_SHELLS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
HALF_DZ = 0.01   # default; --half_dz
COL_BINS = np.linspace(-0.1, 1.2, 53)
_ZG = np.linspace(0.0, 0.7, 7001)
_DC3 = cosmo.comoving_distance(_ZG).value ** 3


def read(path, cols, reg):
    d = fitsio.read(str(path), columns=cols)
    r = np.char.strip(np.asarray(d['reg']).astype(str))
    return d[r == reg]


def load_fsf(path):
    """TARGETID-sorted unique FSF rest-frame 0.1(g-r) = ABSMAG01_SDSS_G - ABSMAG01_SDSS_R.

    The magnitudes are taken from the first HDU that has them. If that HDU has
    no TARGETID, TARGETID is taken from another HDU with the same number of rows
    (FastSpecFit files keep row-aligned FASTSPEC and METADATA tables).
    Colours outside -0.25 < 0.1(g-r) < 1.5 are dropped (as in read_fsf)."""
    path = str(Path(path).expanduser())
    mags = ('ABSMAG01_SDSS_G', 'ABSMAG01_SDSS_R')
    with fitsio.FITS(path) as f:
        tables = [(h, h.get_colnames() or []) for h in f[1:]]
        habs = next(((h, c) for h, c in tables if all(m in c for m in mags)), None)
        if habs is None:
            raise RuntimeError(f"no HDU in {path} has {mags}; HDUs: "
                               + "; ".join(f"{h.get_extname()}: {c[:15]}" for h, c in tables))
        h, cols = habs
        d = h.read(columns=list(mags))
        gmr = (d['ABSMAG01_SDSS_G'] - d['ABSMAG01_SDSS_R']).astype(np.float64)
        if 'TARGETID' in cols:
            tid = h.read(columns=['TARGETID'])['TARGETID']
            src = h.get_extname()
        else:
            ht = next((hh for hh, c in tables if 'TARGETID' in c
                       and hh.get_nrows() == h.get_nrows()), None)
            if ht is None:
                raise RuntimeError(f"{path}: HDU '{h.get_extname()}' has the magnitudes but no "
                                   f"TARGETID, and no other HDU with {h.get_nrows()} rows has one")
            tid = ht.read(columns=['TARGETID'])['TARGETID']
            src = f"{ht.get_extname()} (row-aligned with {h.get_extname()})"
        print(f"FSF: {path}: magnitudes from HDU '{h.get_extname()}', TARGETID from {src}, "
              f"rows {len(gmr)}")
    ok = np.isfinite(gmr) & (gmr > -0.25) & (gmr < 1.5)
    tid, gmr = tid[ok], gmr[ok]
    o = np.argsort(tid, kind='stable')
    tid, gmr = tid[o], gmr[o]
    first = np.concatenate([[True], tid[1:] != tid[:-1]])
    if (~first).sum():
        print(f"FSF: {(~first).sum()} duplicate TARGETIDs dropped (first kept)")
    return tid[first], gmr[first]


def attach_fsf(D, fsf_tid, fsf_gmr):
    """D['GMR_FSF']: FSF colour for matched TARGETIDs, NaN otherwise."""
    t = D['TARGETID']
    j = np.clip(np.searchsorted(fsf_tid, t), 0, len(fsf_tid) - 1)
    hit = fsf_tid[j] == t
    out = np.full(len(t), np.nan)
    out[hit] = fsf_gmr[j[hit]]
    D['GMR_FSF'] = out


def red_peak(x, w, lo=0.7):
    """Colour of the histogram maximum redward of lo (fine bins)."""
    m = np.isfinite(x) & (x > lo) & (x < 1.3)
    if m.sum() < 50:
        return np.nan
    h, e = np.histogram(x[m], bins=np.arange(lo, 1.3, 0.005), weights=w[m])
    k = np.argmax(h)
    return 0.5 * (e[k] + e[k + 1])


def shell_volume(z0, z1):
    """Comoving shell volume per steradian [(Mpc/h)^3]; area cancels in ratios."""
    dc = cosmo.comoving_distance([z0, z1]).value
    return (dc[1] ** 3 - dc[0] ** 3) / 3.0


def whist(x, w, bins=COL_BINS):
    h, _ = np.histogram(x, bins=bins, weights=w)
    return h


def plot_Mz(B, F, zmap, reg, out, plt):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    zz = np.linspace(0.01, 0.6, 300)
    Mb, Mf = zmap.m_bright - zmap.g(zz), zmap.m_faint - zmap.g(zz)
    for a, D, name in ((ax[0], B, 'BRIGHT'), (ax[1], F, 'FAINT')):
        a.hexbin(D['Z'], D['MSHAM'], gridsize=200, bins='log', mincnt=1,
                 extent=(0, 0.6, -24, -12))
        a.plot(zz, Mb, 'r-', lw=1, label=f'r = {zmap.m_bright}')
        a.plot(zz, Mf, 'm-', lw=1, label=f'r = {zmap.m_faint}')
        for zf in ZF_SHELLS:
            M = zmap.m_faint - zmap.g(zf)
            zb = float(zmap.zbright(zf))
            a.annotate('', xy=(zb, M), xytext=(zf, M),
                       arrowprops=dict(arrowstyle='->', color='k', lw=0.8))
        a.set_xlim(0, 0.6)
        a.set_ylim(-12, -24)
        a.set_xlabel('z')
        a.set_title(f'{reg} {name}')
    ax[0].set_ylabel(r'$M^{\rm SHAM}_r - 5\log h$')
    ax[0].legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def vc(z):
    """Comoving volume per steradian x 3, (Mpc/h)^3: Dc(z)^3 (interpolated)."""
    return np.interp(z, _ZG, _DC3)


def donor_fraction(zmax, zfmax, zf0, zf1):
    """Fraction of the volume of the shell [zf0, zf1] in which a galaxy with
    BRIGHT-limit zmax and FAINT-limit zfmax would be in BGS-FAINT, i.e. where
    zmax <= z < zfmax (r rises monotonically with z)."""
    lo = np.maximum(zmax, zf0)
    hi = np.minimum(zfmax, zf1)
    return np.clip(vc(hi) - vc(lo), 0.0, None) / (vc(zf1) - vc(zf0))


def margin_check(B, zf0, zf1, zb_top_mapped, zref_frac=0.8):
    """zmax distribution of the galaxies that would be FAINT somewhere in the
    Zfaint shell, measured in a low-z BRIGHT reference sample that is complete
    for them (Z < zref <= their zmax). Returns weighted quantiles of zmax and
    the fraction that a donor shell topped at zb_top_mapped would miss."""
    zref = zref_frac * zb_top_mapped
    ref = B['Z'] < zref
    f = donor_fraction(B['zmax'][ref], B['zfmax'][ref], zf0, zf1)
    use = f > 0
    w = (B['WEIGHT'][ref] * f)[use]
    zm = B['zmax'][ref][use]
    if w.sum() == 0:
        return None
    o = np.argsort(zm)
    cw = np.cumsum(w[o]) / w.sum()
    q = {p: zm[o][np.searchsorted(cw, p / 100.0)] for p in (0.1, 1.0, 5.0, 50.0)}
    lost = w[zm < zb_top_mapped].sum() / w.sum()
    below_ref = np.sum(zm < zref)        # should be ~0: such galaxies are
    return q, lost, zref, use.sum(), below_ref  # under-represented in the ref sample


def plot_colour(B, F, zmap, reg, out, plt, half_dz=HALF_DZ, zb_margin='auto'):
    """Colour comparisons using per-galaxy zmax (BRIGHT limit) and zfmax
    (FAINT limit), computed with each galaxy's own K-correction, exactly as
    in the mock construction."""
    n = len(ZF_SHELLS)
    fig, ax = plt.subplots(3, n, figsize=(3.0 * n, 8.5), sharex=True)
    cen = 0.5 * (COL_BINS[1:] + COL_BINS[:-1])
    rows = []
    fsf_rows = []
    print(f"\nRegion {reg}: donor-shell placement (zmax of galaxies that would be "
          f"FAINT in the Zfaint shell, from a low-z reference sample)")
    print(f"{'Zf shell':>13} {'mapped zb':>15} {'zmax q0.1%':>10} {'q1%':>6} {'q5%':>6} "
          f"{'q50%':>6} {'lost@mapped':>11} {'Nref':>8} {'N<zref':>6} {'donor shell':>15}")
    for j, zf in enumerate(ZF_SHELLS):
        zf0, zf1 = zf - half_dz, zf + half_dz
        zb0m, zb1m = float(zmap.zbright(zf0)), float(zmap.zbright(zf1))
        mc = margin_check(B, zf0, zf1, zb1m)
        if mc is None:
            print(f"  z_f={zf}: no reference galaxies; skipped")
            for k in range(3):
                ax[k, j].set_visible(False)
            continue
        q, lost, zref, nref, nbelow = mc
        if zb_margin == 'auto':
            zb1 = min(zb1m, q[0.1])
        else:
            zb1 = zb1m - float(zb_margin)
        zb0 = zb1 - (zb1m - zb0m)
        print(f"[{zf0:.3f},{zf1:.3f}] [{zb0m:.4f},{zb1m:.4f}] {q[0.1]:10.4f} {q[1.0]:6.4f} "
              f"{q[5.0]:6.4f} {q[50.0]:6.4f} {lost:11.4f} {nref:8d} {nbelow:6d} "
              f"[{zb0:.4f},{zb1:.4f}]")
        Vf, Vb = vc(zf1) - vc(zf0), vc(zb1) - vc(zb0)

        inF = (F['Z'] >= zf0) & (F['Z'] < zf1)
        inBf = (B['Z'] >= zf0) & (B['Z'] < zf1)
        inBb = (B['Z'] >= zb0) & (B['Z'] < zb1)
        # row 1: BRIGHT galaxies that would be in BRIGHT at the far edge zf1
        mC1 = inBf & (B['zmax'] >= zf1)
        mC2 = inBb & (B['zmax'] >= zf1)
        # rows 2-3: donors complete throughout the donor shell, weighted by the
        # fraction of the Zfaint shell volume in which each would be FAINT
        mD = inBb & (B['zmax'] >= zb1)
        fD = donor_fraction(B['zmax'][mD], B['zfmax'][mD], zf0, zf1)
        wD = B['WEIGHT'][mD] * fD

        hF = whist(F['REST_GMR_0P1'][inF], F['WEIGHT'][inF]) / Vf
        hD = whist(B['REST_GMR_0P1'][mD], wD) / Vb
        hC1 = whist(B['REST_GMR_0P1'][mC1], B['WEIGHT'][mC1]) / Vf
        hC2 = whist(B['REST_GMR_0P1'][mC2], B['WEIGHT'][mC2]) / Vb
        nF, nD = np.sum(F['WEIGHT'][inF]) / Vf, wD.sum() / Vb
        nC1, nC2 = np.sum(B['WEIGHT'][mC1]) / Vf, np.sum(B['WEIGHT'][mC2]) / Vb
        rows.append((zf, zb0, zb1, nF, nD, nC1, nC2))

        a = ax[0, j]
        a.step(cen, hC1 / max(hC1.sum(), 1e-30), where='mid', color='C0', label='BRIGHT, Zf shell')
        a.step(cen, hC2 / max(hC2.sum(), 1e-30), where='mid', color='C3', label='BRIGHT, Zb shell')
        if 'GMR_FSF' in B:
            for m, col, lab in ((mC1, 'C0', 'Zf'), (mC2, 'C3', 'Zb')):
                g = B['GMR_FSF'][m]
                ok = np.isfinite(g)
                hf = whist(g[ok], B['WEIGHT'][m][ok])
                a.step(cen, hf / max(hf.sum(), 1e-30), where='mid', color=col, ls='--',
                       lw=0.9, label=f'FSF, {lab} shell')
                lk = B['REST_GMR_0P1'][m][ok]
                d = lk - g[ok]
                red = g[ok] > 0.8
                fsf_rows.append((zf, lab, m.sum(), ok.mean() if m.sum() else np.nan,
                                 red_peak(lk, B['WEIGHT'][m][ok]),
                                 red_peak(g[ok], B['WEIGHT'][m][ok]),
                                 np.median(d) if ok.any() else np.nan,
                                 np.median(d[red]) if red.any() else np.nan,
                                 1.4826 * np.median(np.abs(d - np.median(d))) if ok.any() else np.nan))
        a.set_title(f'z_f=[{zf0:.2f},{zf1:.2f}] z_b=[{zb0:.3f},{zb1:.3f}]\n'
                    f'ctrl: zmax >= {zf1:.2f}', fontsize=8)
        a = ax[1, j]
        a.step(cen, hF / max(hF.sum(), 1e-30), where='mid', color='C2', label='FAINT, Zf shell')
        a.step(cen, hD / max(hD.sum(), 1e-30), where='mid', color='C3', label='donors -> Zf shell')
        a.set_title('donors: zmax >= z_b,hi, weight = FAINT volume frac.', fontsize=7)
        a = ax[2, j]
        with np.errstate(divide='ignore', invalid='ignore'):
            a.step(cen, np.where(hD > 0, hF / hD, np.nan), where='mid', color='k',
                   label='n_FAINT / n_donor')
            a.step(cen, np.where(hC2 > 0, hC1 / hC2, np.nan), where='mid', color='C0',
                   ls=':', label='ctrl n(Zf) / n(Zb)')
        a.axhline(1, color='grey', lw=0.5)
        a.set_ylim(0, 1.6)
        a.set_xlabel('0.1(g-r)')
        for k in range(2):
            ax[k, j].legend(fontsize=6)
    ax[2, 0].legend(fontsize=6)
    ax[0, 0].set_ylabel('evolution control\n(normalised)')
    ax[1, 0].set_ylabel('FAINT vs donors\n(normalised)')
    ax[2, 0].set_ylabel('density ratio')
    fig.suptitle(f'Region {reg}: FAINT vs BRIGHT donors (per-galaxy zmax, zfmax)')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)

    print(f"\nRegion {reg}: weighted densities (h/Mpc)^3 x 1e3")
    print(f"{'Zf':>5} {'donor shell':>15} {'n_FAINT':>8} {'n_donor':>8} {'ratio':>6} | "
          f"{'n_B(Zf)':>8} {'n_B(Zb)':>8} {'ctrl':>6} | {'ratio/ctrl':>10}")
    for zf, zb0, zb1, nF, nD, nC1, nC2 in rows:
        r1 = nF / nD if nD else np.nan
        r2 = nC1 / nC2 if nC2 else np.nan
        print(f"{zf:5.2f} [{zb0:.4f},{zb1:.4f}] {1e3*nF:8.3f} {1e3*nD:8.3f} {r1:6.3f} | "
              f"{1e3*nC1:8.3f} {1e3*nC2:8.3f} {r2:6.3f} | {r1/r2:10.3f}")
    if fsf_rows:
        print(f"\nRegion {reg}: top-row (control) samples, lookup REST_GMR_0P1 vs FSF "
              f"ABSMAG01_SDSS_G - ABSMAG01_SDSS_R, matched galaxies only")
        print(f"{'Zf':>5} {'shell':>5} {'N':>8} {'FSF match':>9} {'red peak lookup':>15} "
              f"{'red peak FSF':>12} {'med(lookup-FSF)':>15} {'same, FSF>0.8':>13} {'NMAD':>6}")
        for zf, lab, nn, fm, pl, pf, md, mdr, nm in fsf_rows:
            print(f"{zf:5.2f} {lab:>5} {nn:8d} {fm:9.3f} {pl:15.3f} {pf:12.3f} "
                  f"{md:15.4f} {mdr:13.4f} {nm:6.3f}")


def plot_fibre(F, reg, out, plt):
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    r, rfib, c = F['rmag'], F['rfib'], F['FIBCOL']
    lim = rfib_limit(c, reg)
    blue = (c < 0) | ~np.isfinite(c)
    dfib = rfib - r
    a = ax[0, 0]
    lsr = np.log10(np.clip(F['SHAPE_R'], 0.05, None))
    a.hexbin(lsr, dfib, gridsize=120, bins='log', mincnt=1, extent=(-1.4, 1.3, 0, 3))
    sers = F['SERSIC']
    bins = np.linspace(-1.3, 1.2, 26)
    bc = 0.5 * (bins[1:] + bins[:-1])
    for lo, hi, col in ((0, 1.5, 'k'), (1.5, 3.0, 'C1'), (3.0, 99, 'r')):
        m = (sers >= lo) & (sers < hi)
        med = [np.nanmedian(dfib[m & (lsr >= b0) & (lsr < b1)])
               if np.sum(m & (lsr >= b0) & (lsr < b1)) > 50 else np.nan
               for b0, b1 in zip(bins[:-1], bins[1:])]
        a.plot(bc, med, '-', color=col, lw=1.5, label=f'Sersic [{lo},{hi})')
    a.set_xlabel('log10 SHAPE_R [arcsec] (PSF at -1.3)')
    a.set_ylabel('r_fib - r')
    a.legend(fontsize=7)
    a.set_title(f'{reg} FAINT: fibre deficit vs size')
    lb, lr = BGSFAINT_RFIB_LIMIT[reg]
    rlo, rhi = SELECTION[reg]['faint'], BGSFAINT_RMAG_LIMIT[reg]
    for a, m, l, name in ((ax[0, 1], blue, lb, 'c<0 (or undefined)'), (ax[1, 0], ~blue, lr, 'c>=0')):
        a.hexbin(r[m], rfib[m], gridsize=120, bins='log', mincnt=1,
                 extent=(rlo - 0.02, rhi + 0.02, 19.5, 22.0))
        a.axhline(l, color='r', lw=1)
        a.set_xlabel('r')
        a.set_ylabel('r_fib')
        a.set_title(f'{reg} FAINT {name}: limit {l}')
    a = ax[1, 1]
    hb = np.linspace(-2.5, 0.05, 103)
    for m, col, name in ((blue, 'C0', 'c<0'), (~blue, 'C3', 'c>=0')):
        a.hist((rfib - lim)[m], bins=hb, weights=F['WEIGHT'][m], histtype='step',
               color=col, label=name)
    a.set_xlabel('r_fib - limit')
    a.set_ylabel('weighted N')
    a.legend()
    a.set_title(f'{reg} FAINT: distance below fibre limit')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--faint', default=str(FAINT_DATA_DIR / f"BGS_FAINT_{FAINT_DATA_DATE}.fits"))
    ap.add_argument('--bright', default=str(BGS_DONOR_CAT),
                    help='BRIGHT catalogue with zmax and zfmax columns')
    ap.add_argument('--zb_margin', default='auto',
                    help="'auto': top of donor shell = min(mapped, 0.1%% quantile of zmax of "
                         "would-be-FAINT galaxies); or a number subtracted from the mapped top")
    ap.add_argument('--fsf', default='~/ShaunColeDESI/data/fastspec-iron-main-bright.fits',
                    help='FastSpecFit catalogue for the FSF rest-frame colours (top row); '
                         "'none' to skip")
    ap.add_argument('--skip_limit_check', action='store_true',
                    help='do not compare FAINT limits with catalogue_analysis.selection()')
    ap.add_argument('--reg', default='both', choices=('N', 'S', 'both'))
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--half_dz', type=float, default=HALF_DZ,
                    help='half-width of the Zfaint shells')
    args = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not args.skip_limit_check:
        check_faint_limits()
    fsf = None if args.fsf.lower() == 'none' else load_fsf(args.fsf)
    regs = ('N', 'S') if args.reg == 'both' else (args.reg,)
    base = ['Z', 'reg', 'rmag', 'REST_GMR_0P1', 'WEIGHT']
    bcols = base + ['zmax', 'zfmax', 'TARGETID']
    fcols = base + ['rfib', 'FIBCOL', 'SHAPE_R', 'SERSIC']
    for reg in regs:
        zmap = FaintBrightZMap(reg)
        B = read(args.bright, bcols, reg)
        F = read(args.faint, fcols, reg)
        B = {k: np.asarray(B[k]) for k in bcols if k != 'reg'}
        F = {k: np.asarray(F[k]) for k in fcols if k != 'reg'}
        for D in (B, F):
            D['MSHAM'] = D['rmag'] - zmap.g(D['Z'])
        if fsf is not None:
            attach_fsf(B, *fsf)
            print(f"  BRIGHT matched to FSF: {np.isfinite(B['GMR_FSF']).mean():.3f}")
        print(f"\nRegion {reg}: BRIGHT {len(B['Z'])}  FAINT {len(F['Z'])}")
        # sanity: FAINT M_SHAM must lie between the two limit curves
        lo = zmap.m_bright - zmap.g(F['Z'])
        hi = zmap.m_faint - zmap.g(F['Z'])
        bad = (F['MSHAM'] < lo - 1e-3) | (F['MSHAM'] > hi + 1e-3)
        print(f"  FAINT outside M_SHAM limits: {bad.sum()}")
        plot_Mz(B, F, zmap, reg, outdir / f'faint_bright_Mz_{reg}.png', plt)
        plot_colour(B, F, zmap, reg, outdir / f'faint_bright_colour_{reg}.png', plt,
                    half_dz=args.half_dz, zb_margin=args.zb_margin)
        plot_fibre(F, reg, outdir / f'faint_fibre_{reg}.png', plt)
        print(f"  wrote figures to {outdir}")


if __name__ == '__main__':
    main()
