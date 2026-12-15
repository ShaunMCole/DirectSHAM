"""
make_checkpoint.py — Read the full Uchuu halo catalogue, apply scatter to
Vpeak, sort, mask to the survey footprint, and write a compact checkpoint
file containing only the subhalos needed for the SHAM step.

This is the expensive step: it requires an exclusive CPU node at NERSC
(~128 GB RAM) and takes ~30 minutes.  Everything downstream (make_mock.py)
can run on a login node using the checkpoint file.

Usage examples
--------------
# North and South in one pass (recommended — reads Uchuu only once):
python make_checkpoint.py --reg NS

# Both regions, non-default scatter parametrisation:
python make_checkpoint.py --reg NS --sig_lgv_ref 0.16 --sig_lgv_slope 0.30 --obs_seed 1

# Trim by global rank instead of the default Vpeak(dist) curve: keep subhalos
# with i1 <= margin * n_vis(dist) * V_sim, n_vis tabulated by
# check_checkpoint_trim.py (column N_VIS_FAINT for BGS-FAINT mocks). The
# checkpoint name gets a tag (default trim_<col>_x<margin>); pass the same
# --checkpoint_tag to make_mock.py.
python make_checkpoint.py --reg NS --trim rank --trim_table trim_S.fits \
    --trim_col N_VIS_FAINT --trim_margin 1.2
"""

import multiprocessing
multiprocessing.set_start_method('fork', force=True)

import argparse
import gc
import glob
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

import fitsio
from desimodel.footprint import is_point_in_desi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DEFAULT_OBS_SEED,
    DEFAULT_SIG_LGV_REF,
    DEFAULT_SIG_LGV_SLOPE,
    DEFAULT_LGV_PIVOT,
    DEFAULT_F_COLOUR,
    DEFAULT_SEED_FCOLOUR,
    DEFAULT_ALPHA,
    MIN_VPEAK,
    N_NEIGH_VPEAK,
    LBOX,
    FRAC_BOX,
    UCHUU_COLUMNS,
    ALPHA_PROXY,
    COLOUR_PROXY,
    MIN_LOG_MVIR,
    SNAPSHOT_INDEX,
    UCHUU_HALODIR_TEMPLATE,
    TILES_FILE,
    NORTH_RA_MIN,
    NORTH_RA_MAX,
    NORTH_DEC_MIN,
    cosmo_uchuu,
)
from pipeline_utils import make_paths, write_fits_meta, setup_logging


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reg', required=True, choices=['N', 'S', 'NS'])
    p.add_argument('--obs_seed',      type=int,   default=DEFAULT_OBS_SEED)
    p.add_argument('--sig_lgv_ref',   type=float, default=DEFAULT_SIG_LGV_REF)
    p.add_argument('--sig_lgv_slope', type=float, default=DEFAULT_SIG_LGV_SLOPE)
    p.add_argument('--min_vpeak',     type=float, default=MIN_VPEAK)
    p.add_argument('--n_neigh_vpeak', type=int,   default=N_NEIGH_VPEAK)
    p.add_argument('--snapshot_index',type=int,   default=SNAPSHOT_INDEX)
    p.add_argument('--f_colour',      type=float, default=DEFAULT_F_COLOUR)
    p.add_argument('--seed_fcolour',  type=int,   default=DEFAULT_SEED_FCOLOUR)
    p.add_argument('--alpha',         type=float, default=DEFAULT_ALPHA,
                   help=f'Correlated scatter parameter alpha_v (default: {DEFAULT_ALPHA})')
    p.add_argument('--plot',          action='store_true')
    p.add_argument('--trim', choices=['poly', 'rank', 'none'], default='poly',
                   help="distance trimming: poly = original Vpeak(dist) curve "
                        "(default, as CWR); rank = keep i1 <= margin*n_vis(dist)*V_sim "
                        "from --trim_table; none = keep all (very large output)")
    p.add_argument('--trim_table', default=None,
                   help='table from check_checkpoint_trim.py (columns DIST and --trim_col)')
    p.add_argument('--trim_col', default='N_VIS_FAINT',
                   help='number-density column of --trim_table [(Mpc/h)^-3]')
    p.add_argument('--trim_margin', type=float, default=1.2,
                   help='factor on the rank limit (default 1.2)')
    p.add_argument('--checkpoint_tag', default=None,
                   help='suffix for the checkpoint filename; default none for '
                        '--trim poly, trimnone, or trim_<col>_x<margin>')
    return p.parse_args()


def observer_position(obs_seed, lbox, log):
    if obs_seed == 0:
        xobs = yobs = zobs = lbox / 2.0
        log.info(f'Observer at box centre: ({xobs}, {yobs}, {zobs})')
    else:
        rng  = np.random.default_rng(obs_seed + 58)
        xobs = lbox * rng.random()
        yobs = lbox * rng.random()
        zobs = lbox * rng.random()
        log.info(f'Observer position [Mpc/h] (seed={obs_seed}): ({xobs:.1f}, {yobs:.1f}, {zobs:.1f})')
    return xobs, yobs, zobs


def add_sky_coords(subhalos, obs_seed, log):
    import MockCode as mc

    if obs_seed != 0:
        t0 = time.time()
        phi, theta, psi = mc.random_euler_angles(seed=obs_seed)
        log.info(f'Euler angles[radians]: phi={phi:.4f}  theta={theta:.4f}  psi={psi:.4f}')
        R = mc.euler_rotation_matrix(phi, theta, psi)
        R64 = R.astype(np.float64)
        vxr, vyr, vzr = mc._rotate_coords_parallel(
            np.asarray(subhalos['vx'], dtype=np.float32),
            np.asarray(subhalos['vy'], dtype=np.float32),
            np.asarray(subhalos['vz'], dtype=np.float32), R64)
        subhalos['vx'] = vxr; subhalos['vy'] = vyr; subhalos['vz'] = vzr
        del vxr, vyr, vzr
        xr, yr, zr = mc._rotate_coords_parallel(
            np.asarray(subhalos['x'], dtype=np.float64),
            np.asarray(subhalos['y'], dtype=np.float64),
            np.asarray(subhalos['z'], dtype=np.float64), R64)
        subhalos['x'] = xr; subhalos['y'] = yr; subhalos['z'] = zr
        del xr, yr, zr, R64
        log.info(f'Rotation done in {time.time()-t0:.1f}s')
    else:
        log.info('obs_seed=0: no rotation applied.')

    t0 = time.time()
    # Build interpolation grid once — passed to numba as plain arrays
    z_grid  = np.linspace(0.0, 1.0, 10000)
    Dc_grid = cosmo_uchuu.comoving_distance(z_grid).value

    dist, ra, dec, zu, zobs = mc.compute_sky_coords(
        np.asarray(subhalos['x'],  dtype=np.float64),
        np.asarray(subhalos['y'],  dtype=np.float64),
        np.asarray(subhalos['z'],  dtype=np.float64),
        np.asarray(subhalos['vx'], dtype=np.float32),
        np.asarray(subhalos['vy'], dtype=np.float32),
        np.asarray(subhalos['vz'], dtype=np.float32),
        Dc_grid, z_grid,
    )
    del z_grid, Dc_grid

    subhalos['dist'] = dist
    subhalos['RA']   = ra
    subhalos['DEC']  = dec
    subhalos['Zu']   = zu
    subhalos['Zobs'] = zobs
    del dist, ra, dec, zu, zobs

    for col in ('vx', 'vy', 'vz'):
        subhalos.remove_column(col)
    gc.collect()

    log.info(f'Sky coords + redshifts done in {time.time()-t0:.1f}s')
    return subhalos


def apply_sky_mask(subhalos, reg, log):
    t0 = time.time()
    log.info(f'Applying DESI DR2 sky mask for region {reg}')
    tiles   = fitsio.read(str(TILES_FILE))
    in_desi = is_point_in_desi(tiles, subhalos['RA'], subhalos['DEC'])
    north   = (
        (subhalos['RA']  > NORTH_RA_MIN) &
        (subhalos['RA']  < NORTH_RA_MAX) &
        (subhalos['DEC'] > NORTH_DEC_MIN)
    )
    mask   = in_desi & north if reg == 'N' else in_desi & ~north
    result = subhalos[mask]
    log.info(f'After mask: {len(result):,} subhalos ({time.time()-t0:.1f}s)')
    return result


def write_checkpoint(subhalos_reg, reg, args, redshift, out_path, log):
    if 'id' in subhalos_reg.colnames:
        subhalos_reg.rename_column('id', 'ID')

    write_fits_meta(subhalos_reg.meta, {
        'STAGE':     'make_checkpoint',
        'REG':       reg,
        'OBS_SEED':  args.obs_seed,
        'SIGLGVREF': args.sig_lgv_ref,
        'SIGLGVSLP': args.sig_lgv_slope,
        'LGVPIVOT':  DEFAULT_LGV_PIVOT,
        'FCOLOUR':   args.f_colour,
        'ALPHA':     args.alpha,
        'SEEDFC':    args.seed_fcolour,
        'ALPPROXY':  ALPHA_PROXY,
        'COLPROXY':  COLOUR_PROXY,
        'SCATRNG':   'numpy-seeded',   # scatter deviates: default_rng((SEEDFC, OBS_SEED))
        'MIN_VPEAK': args.min_vpeak,
        'NNVPEAK':   args.n_neigh_vpeak,
        'SNAPIDX':   args.snapshot_index,
        'SNAPZ':     redshift,
        'LBOX':      LBOX,
        'FRAC_BOX':  FRAC_BOX,
        'TRIM':      args.trim,
        'TRIMTAB':   str(args.trim_table) if args.trim == 'rank' else '',
        'TRIMCOL':   args.trim_col if args.trim == 'rank' else '',
        'TRIMMARG':  args.trim_margin if args.trim == 'rank' else 0.0,
        'CKPTTAG':   args.checkpoint_tag or '',
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    subhalos_reg.write(str(out_path), overwrite=True)
    log.info(f'Written {len(subhalos_reg):,} subhalos in {time.time()-t0:.1f}s')
    log.info(f'→ {out_path}')


def main():
    args = parse_args()
    import MockCode as mc

    log = setup_logging('make_checkpoint')
    log.info(
        f'reg={args.reg}  obs_seed={args.obs_seed}  '
        f'sig_lgv_ref={args.sig_lgv_ref}  sig_lgv_slope={args.sig_lgv_slope}  '
        f'f_colour={args.f_colour}  alpha={args.alpha}  '
        f'alpha_proxy={ALPHA_PROXY}  colour_proxy={COLOUR_PROXY}  '
        f'min_vpeak={args.min_vpeak}  '
        f'n_neigh_vpeak={args.n_neigh_vpeak}  snapshot_index={args.snapshot_index}'
    )

    if args.snapshot_index not in mc.redshift_table:
        log.error(f'snapshot_index={args.snapshot_index} not in redshift_table.')
        sys.exit(1)
    redshift = mc.redshift_table[args.snapshot_index]
    log.info(f'Snapshot {args.snapshot_index} → z={redshift}')

    trim_rank_fn = None
    if args.checkpoint_tag is None and args.trim != 'poly':
        args.checkpoint_tag = ('trimnone' if args.trim == 'none' else
                               f'trim_{args.trim_col}_x{args.trim_margin:.2f}')
    if args.trim == 'rank':
        if args.trim_table is None:
            log.error('--trim rank needs --trim_table'); sys.exit(1)
        tt = Table.read(args.trim_table)
        d_tab = np.asarray(tt['DIST'], dtype=np.float64)
        n_tab = np.asarray(tt[args.trim_col], dtype=np.float64)
        o = np.argsort(d_tab); d_tab, n_tab = d_tab[o], n_tab[o]
        v_sim = (4.0 * np.pi / 3.0) * (LBOX * FRAC_BOX)**3
        scale = args.trim_margin * v_sim
        trim_rank_fn = lambda d: scale * np.interp(d, d_tab, n_tab)
        log.info(f'Rank trim: {args.trim_table} [{args.trim_col}] x{args.trim_margin}; '
                 f'V_sim={v_sim:.4e}; rank limit {scale*n_tab[0]:.3e} at '
                 f'{d_tab[0]:.0f} to {scale*n_tab[-1]:.3e} at {d_tab[-1]:.0f} Mpc/h')
    log.info(f'trim={args.trim}  checkpoint_tag={args.checkpoint_tag}')

    regs = ['N', 'S'] if args.reg == 'NS' else [args.reg]
    out_paths = {}
    for reg in regs:
        paths = make_paths(
            reg=reg,
            obs_seed=args.obs_seed,
            sig_lgv_ref=args.sig_lgv_ref,
            sig_lgv_slope=args.sig_lgv_slope,
            min_vpeak=args.min_vpeak,
            n_neigh_vpeak=args.n_neigh_vpeak,
            f_colour=args.f_colour,
            alpha=args.alpha,
            checkpoint_tag=args.checkpoint_tag,
        )
        out_paths[reg] = paths['subhalo_checkpoint']
        log.info(f'Output checkpoint ({reg}): {out_paths[reg]}')

    halodir   = UCHUU_HALODIR_TEMPLATE.format(index=args.snapshot_index)
    halofiles = sorted(glob.glob(f'{halodir}/halolist_*.h5'))
    if not halofiles:
        log.error(f'No halo files found in {halodir}')
        sys.exit(1)
    log.info(f'Found {len(halofiles)} halo files in {halodir}')

    xobs, yobs, zobs = observer_position(args.obs_seed, LBOX, log)

    t0 = time.time()
    subhalos = mc.read_halolist_parallel(
        halofiles,
        randseed=0,
        columns=UCHUU_COLUMNS,
        min_logMvir=MIN_LOG_MVIR,
        min_Vpeak=args.min_vpeak,
        lbox=LBOX,
        frac_box=FRAC_BOX,
        xobs=xobs,
        yobs=yobs,
        zobs=zobs,
    )
    log.info(f'Read {len(subhalos):,} subhalos in {time.time()-t0:.1f}s '
             f'(parallel read + concatenation + Table construction)')

    subhalos = add_sky_coords(subhalos, args.obs_seed, log)
    t0 = time.time()
    subhalos = mc.make_all_columns_contiguous(subhalos)
    log.info(f'make_all_columns_contiguous done in {time.time()-t0:.1f}s')

    subhalos = mc.pre_sort_subhalos(
        subhalos,
        N_neigh=args.n_neigh_vpeak,
        sig_lgv_ref=args.sig_lgv_ref,
        sig_lgv_slope=args.sig_lgv_slope,
        lgv_pivot=DEFAULT_LGV_PIVOT,
        f_colour=args.f_colour,
        seed_fcolour=args.seed_fcolour,
        alpha_v=args.alpha,
        plot=args.plot,
        alpha_proxy=ALPHA_PROXY,
        colour_proxy=COLOUR_PROXY,
        scatter_seed=(args.seed_fcolour, args.obs_seed),
        trim=args.trim,
        trim_rank_fn=trim_rank_fn,
    )

    subhalos = mc.filter_table_staged(
        subhalos, subhalos['keep'], drop_mask=True, mask_name='keep'
    )
    gc.collect()
    log.info(f'After distance trim: {len(subhalos):,} subhalos')

    for reg in regs:
        log.info(f'=== Region {reg} ===')
        subhalos_reg = apply_sky_mask(subhalos, reg, log)

        # Apply the sort index now — the region table is ~8-18M rows so this
        # is cheap (~1-2s) compared to sorting the full 2.1B row table.
        t0 = time.time()
        sort_idx_reg = np.asarray(subhalos_reg['sort_idx'])
        # sort_idx_reg contains global ranks; we need the local argsort
        # i.e. reorder rows so that sort_idx_reg is ascending (rank order)
        local_order = np.argsort(sort_idx_reg, kind='stable')
        subhalos_reg = subhalos_reg[local_order]
        subhalos_reg.remove_column('sort_idx')
        log.info(f'Region {reg}: physical sort applied in {time.time()-t0:.1f}s')

        write_checkpoint(subhalos_reg, reg, args, redshift, out_paths[reg], log)
        del subhalos_reg
        gc.collect()

    log.info('make_checkpoint.py complete.')


if __name__ == '__main__':
    main()
