"""
check_checkpoint_trim.py — How deep must a checkpoint be?

The SHAM in MockCode.abundance_match_subhalos_to_randoms matches a subhalo of
global rank i1 (1 = highest scattered Vpeak in the ranking sphere of volume
V_sim) in the slice with top z to donor number i1/R in the shell, R = V_sim /
V_shell, and only if that number is < Nran. So a subhalo at distance d is used
only if

    i1  <  n_vis(z) * V_sim ,

where n_vis(z) is the number density of donors visible at the slice top z.
The randoms are clones spread uniformly in volume over each galaxy's
[zmin, zmax], so n_vis(z) = sum_{zmax_i >= z} w_i / Vmax_i (independent of the
shell width). For BGS-FAINT mocks the BRIGHT+FAINT sample is ranked together;
its classes visible at z are those with zfmax >= z, with density again from
their BRIGHT 1/Vmax (fibre cut ignored, so this is conservative).

This script
  1. tabulates n_vis(z) for BRIGHT (zmax) and BRIGHT+FAINT (zfmax) from the
     augmented BRIGHT catalogue, and (optional check) for BRIGHT directly from
     the fordata randoms as the matcher counts them;
  2. reads Vpeak, i1 and dist from an existing checkpoint. The joint
     distribution of scattered Vpeak and rank does not depend on position, so
     for each slice it is sampled where the checkpoint is complete: within the
     distance d_c at which the default curve is --complete_frac (0.5) of its
     value at the slice (and at least --d_near, where the curve is below
     MIN_VPEAK). Slices whose lowest needed Vpeak reaches the completeness
     floor are flagged (FLOOR = 1): there the true value may be lower;
  3. for each slice top z (distance in the Uchuu cosmology, as the checkpoint's
     'dist'), gives the rank limit, the lowest Vpeak that the SHAM needs, and
     the fraction of needed subhalos that the default Vpeak(dist) curve
     (MockCode.trim_poly_limit) would have removed.

The output table (DIST, N_VIS_BRIGHT, N_VIS_FAINT, ...) is the input of
make_checkpoint.py --trim rank --trim_table.

The Vpeak values depend on the scatter model of the checkpoint; the rank limits
do not.

Usage (login node, from ~/DirectSHAM/pipeline):
    python check_checkpoint_trim.py --reg S \\
        --checkpoint <model_dir>/subhalos_S_70.0_N_neigh_vpeak1000.fits \\
        --randoms <data_dir>/rancat_fordata_S.fits \\
        --out_table trim_S.fits --out_plot trim_S.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import fitsio
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BGS_CAT, LBOX, FRAC_BOX, cosmo, cosmo_uchuu
import catalogue_analysis as ca
from MockCode import trim_poly_limit


def comoving(cos, z):
    return cos.comoving_distance(np.atleast_1d(z)).value


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reg', required=True, choices=['N', 'S'])
    ap.add_argument('--checkpoint', required=True, help='an existing checkpoint file')
    ap.add_argument('--bright', default=str(BGS_CAT),
                    help='augmented BRIGHT catalogue with zmin, zmax, zfmax (default config.BGS_CAT)')
    ap.add_argument('--weight', default='WEIGHT', help='weight column (default WEIGHT)')
    ap.add_argument('--randoms', default=None,
                    help='optional fordata randoms (Z, zmax; header NMULT, DELTAZ) for the BRIGHT check')
    ap.add_argument('--d_near', type=float, default=150.0,
                    help='distance [Mpc/h] within which the checkpoint is complete (default 150)')
    ap.add_argument('--complete_frac', type=float, default=0.5,
                    help='sample each slice within the distance where the default curve is '
                         'this fraction of its value at the slice (default 0.5)')
    ap.add_argument('--dz', type=float, default=0.005, help='slice-top grid step (default 0.005)')
    ap.add_argument('--out_table', required=True)
    ap.add_argument('--out_plot', default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    Sel = ca.selection(args.reg)
    zlo, zhi, fsky = Sel['zmin'], Sel['zmax'], Sel['area']
    v_sim = (4.0 * np.pi / 3.0) * (LBOX * FRAC_BOX)**3
    print(f'reg={args.reg}  z=[{zlo},{zhi}]  fsky={fsky:.5f}  V_sim={v_sim:.4e} (Mpc/h)^3')

    # ---- 1. n_vis(z) from 1/Vmax --------------------------------------------
    cols = ['Z', 'zmin', 'zmax', 'zfmax', 'reg', args.weight]
    d = fitsio.read(args.bright, columns=cols)
    reg = np.char.strip(np.asarray(d['reg']).astype(str))
    m = (reg == args.reg) & (d['Z'] >= zlo) & (d['Z'] < zhi)
    d = d[m]
    w = np.asarray(d[args.weight], dtype=np.float64)
    z1 = np.clip(d['zmin'], zlo, zhi)
    z2 = np.clip(d['zmax'], zlo, zhi)
    vmax = fsky * (4.0 * np.pi / 3.0) * (comoving(cosmo, z2)**3 - comoving(cosmo, z1)**3)
    good = vmax > 0
    print(f'{args.bright}: {len(d):,} galaxies in {args.reg}; '
          f'{np.count_nonzero(~good)} with Vmax <= 0 dropped')
    d, w, vmax = d[good], w[good], vmax[good]
    wv = w / vmax

    ztop = np.arange(zlo + args.dz, zhi + 0.5 * args.dz, args.dz)

    def n_above(zcol):
        o = np.argsort(zcol)
        zs, cs = zcol[o], np.cumsum(wv[o][::-1])[::-1]     # cs[k] = sum over zs >= zs[k]
        k = np.searchsorted(zs, ztop, side='left')
        return np.where(k < len(zs), cs[np.minimum(k, len(zs) - 1)], 0.0)

    n_b = n_above(np.asarray(d['zmax'], dtype=np.float64))
    n_f = n_above(np.asarray(d['zfmax'], dtype=np.float64))

    # Optional: the matcher's own count from the fordata randoms.
    n_r = np.full_like(ztop, np.nan)
    if args.randoms:
        hdr = fitsio.read_header(args.randoms, 1)
        nmult, deltaz = float(hdr['NMULT']), float(hdr['DELTAZ'])
        r = fitsio.read(args.randoms, columns=['Z', 'zmax'])
        rz, rzmax = np.asarray(r['Z']), np.asarray(r['zmax'])
        for j, zt in enumerate(ztop):
            zb = max(zlo, zt - deltaz)
            nr = np.count_nonzero((rz >= zb) & (rz < zt) & (rzmax >= zt))
            vsh = fsky * nmult * (4.0 * np.pi / 3.0) * (comoving(cosmo, zt)[0]**3 - comoving(cosmo, zb)[0]**3)
            n_r[j] = nr / vsh
        print(f'{args.randoms}: {len(rz):,} randoms, NMULT={nmult:.4f}, DELTAZ={deltaz}')

    # ---- 2. scattered Vpeak, rank and distance from the checkpoint ----------
    hdr = fitsio.read_header(args.checkpoint, 1)
    min_vpeak = float(hdr.get('MIN_VPEAK', 70.0))
    c = fitsio.read(args.checkpoint, columns=['Vpeak', 'i1', 'dist'])
    o = np.argsort(c['dist'], kind='stable')
    c_d = np.asarray(c['dist'][o], dtype=np.float64)
    c_v = np.asarray(c['Vpeak'][o], dtype=np.float64)
    c_i = np.asarray(c['i1'][o], dtype=np.int64)
    del c, o
    poly_dnear = float(trim_poly_limit(args.d_near))
    print(f'{args.checkpoint}: {len(c_d):,} subhalos; MIN_VPEAK={min_vpeak}; '
          f'default curve at d_near={args.d_near}: {poly_dnear:.1f} km/s')
    if poly_dnear > min_vpeak:
        print('WARNING: the default curve exceeds MIN_VPEAK at d_near; reduce --d_near.')
    # Rank sanity check: ranks <= 1e7 within d_near vs the volume fraction.
    n_dn = np.searchsorted(c_d, args.d_near)
    v_dn = fsky * (4.0 * np.pi / 3.0) * args.d_near**3
    print(f'ranks i1 <= 1e7 within d_near: {np.count_nonzero(c_i[:n_dn] <= 1e7):,}; '
          f'expected ~{1e7 * v_dn / v_sim:,.0f} (data fsky; approximate)')
    # Monotone inverse of the default curve on a grid, for d_c.
    dgrid = np.linspace(0.0, c_d[-1], 4000)
    pgrid = np.maximum.accumulate(trim_poly_limit(dgrid))

    # ---- 3. per slice top ----------------------------------------------------
    dist = comoving(cosmo_uchuu, ztop)
    vpoly = trim_poly_limit(dist)
    vfloor_target = args.complete_frac * vpoly
    d_c = np.maximum(args.d_near, np.interp(vfloor_target, pgrid, dgrid))
    d_c = np.minimum(d_c, dist)                         # never beyond the slice
    vfloor = np.maximum(trim_poly_limit(d_c), min_vpeak)
    k_c = np.searchsorted(c_d, d_c)
    out = {k: np.full(len(ztop), np.nan) for k in
           ['RANK_BRIGHT', 'RANK_FAINT', 'VNEED_BRIGHT', 'VNEED_FAINT',
            'LOST_BRIGHT', 'LOST_FAINT', 'NSAMP_BRIGHT', 'NSAMP_FAINT',
            'FLOOR_BRIGHT', 'FLOOR_FAINT']}
    for lab, n in [('BRIGHT', n_b), ('FAINT', n_f)]:
        rank = n * v_sim
        out[f'RANK_{lab}'] = rank
        for j in range(len(ztop)):
            sel = c_i[:k_c[j]] <= rank[j]
            v = c_v[:k_c[j]][sel]
            out[f'NSAMP_{lab}'][j] = len(v)
            if len(v) == 0:
                continue
            out[f'VNEED_{lab}'][j] = v.min()
            out[f'LOST_{lab}'][j] = np.mean(v < vpoly[j])
            out[f'FLOOR_{lab}'][j] = float(v.min() <= 1.02 * vfloor[j])

    t = Table()
    t['Z_TOP'] = ztop
    t['DIST'] = dist
    t['N_VIS_BRIGHT'] = n_b
    t['N_VIS_FAINT'] = n_f
    t['N_VIS_BRIGHT_RAN'] = n_r
    t['VPOLY'] = vpoly
    t['D_SAMPLE'] = d_c
    t['VFLOOR'] = vfloor
    for k_, v_ in out.items():
        t[k_] = v_
    t.meta.update({'REG': args.reg, 'V_SIM': v_sim, 'FSKY': fsky, 'D_NEAR': args.d_near,
                   'CPLFRAC': args.complete_frac, 'CKPT': Path(args.checkpoint).name, 'BRIGHT': Path(args.bright).name,
                   'WEIGHT': args.weight})
    t.write(args.out_table, overwrite=True)
    print(f'-> {args.out_table}')

    print(f"\n{'z_top':>6} {'dist':>7} {'n_B':>9} {'n_B(ran)':>9} {'n_F':>9} "
          f"{'Vpoly':>6} {'Vfloor':>6} {'Vneed_B':>7} {'Vneed_F':>7} {'lost_B':>7} {'lost_F':>7} {'Nsamp_F':>8}")
    for j in range(0, len(ztop), max(1, int(round(0.025 / args.dz)))):
        print(f'{ztop[j]:6.3f} {dist[j]:7.1f} {n_b[j]:9.3e} {n_r[j]:9.3e} {n_f[j]:9.3e} '
              f'{vpoly[j]:6.1f} {vfloor[j]:6.1f} {out["VNEED_BRIGHT"][j]:7.1f}'
              f'{"*" if out["FLOOR_BRIGHT"][j] == 1 else " "}{out["VNEED_FAINT"][j]:7.1f}'
              f'{"*" if out["FLOOR_FAINT"][j] == 1 else " "}'
              f'{out["LOST_BRIGHT"][j]:7.4f} {out["LOST_FAINT"][j]:7.4f} {int(out["NSAMP_FAINT"][j]):8d}')
    print('* = lowest needed Vpeak at the completeness floor (true value may be lower)')

    if args.out_plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(6.5, 10), sharex=True)
        ax[0].semilogy(dist, n_b, 'C0-', label='BRIGHT (1/Vmax, zmax)')
        if args.randoms:
            ax[0].semilogy(dist, n_r, 'C0:', label='BRIGHT (fordata randoms)')
        ax[0].semilogy(dist, n_f, 'C3-', label='BRIGHT+FAINT (1/Vmax, zfmax)')
        ax[0].set_ylabel(r'$n_{\rm vis}$ at slice top [$(h^{-1}{\rm Mpc})^{-3}$]')
        ax[0].legend(fontsize=8)
        ax[1].plot(dist, vpoly, 'k-', label='default trim curve')
        ax[1].plot(dist, out['VNEED_BRIGHT'], 'C0-', label='lowest Vpeak needed, BRIGHT')
        ax[1].plot(dist, out['VNEED_FAINT'], 'C3-', label='lowest Vpeak needed, BRIGHT+FAINT')
        ax[1].plot(dist, vfloor, color='grey', ls=':', lw=1, label='completeness floor of sample')
        ax[1].set_ylabel(r'$V_{\rm peak}$ (scattered) [km/s]')
        ax[1].legend(fontsize=8)
        ax[2].semilogy(dist, np.maximum(out['LOST_BRIGHT'], 1e-6), 'C0-', label='BRIGHT')
        ax[2].semilogy(dist, np.maximum(out['LOST_FAINT'], 1e-6), 'C3-', label='BRIGHT+FAINT')
        ax[2].set_ylabel('fraction of needed subhalos\nremoved by default curve')
        ax[2].set_xlabel(r'comoving distance (Uchuu) [$h^{-1}$Mpc]')
        ax[2].set_ylim(1e-6, 1.5)
        ax[2].legend(fontsize=8)
        ax[0].set_title(f'{args.reg}: {Path(args.checkpoint).name}', fontsize=9)
        fig.tight_layout()
        fig.savefig(args.out_plot, dpi=120)
        print(f'-> {args.out_plot}')


if __name__ == '__main__':
    main()
