"""
plot_sky_footprint.py — Paper Fig. 2: sky coverage of the North and South
mock catalogues (Mollweide projection, galactic plane and ecliptic marked).

Reproduces catalogue_analysis.sky_plot(mock, ('N', 'S')) but with its own
region colours, so that North/South are not drawn in the red/blue used for
randoms/mock in later figures, plus a North/South legend. The point layer is
rasterised so the PDF stays small; a 300-dpi JPEG is also written.

Reads the default model's mock_NGC.fits and mock_SGC.fits (both regions);
the region comes from the 'reg' column, or from PHOTSYS if 'reg' is absent.

Run from ~/DirectSHAM/pipeline after cosmodesi_env (login node is fine):
    python plot_sky_footprint.py
    python plot_sky_footprint.py --colN '#E69F00' --colS '#009E73'
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import fitsio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from desiutil.plots import init_sky

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (DATA_DATE_DIR, MODEL_DIR_TEMPLATE, DEFAULT_SIG_LGV_REF,
                    DEFAULT_SIG_LGV_SLOPE, DEFAULT_F_COLOUR, DEFAULT_ALPHA)

# Okabe-Ito orange / bluish green: colour-blind safe, distinct from red/blue
DEFAULT_COL_N = '#E69F00'
DEFAULT_COL_S = '#009E73'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--colN', default=DEFAULT_COL_N, help='Colour for North')
    p.add_argument('--colS', default=DEFAULT_COL_S, help='Colour for South')
    p.add_argument('--model_dir', default=None,
                   help='Model directory (default: the default model in config.py)')
    p.add_argument('--out', default='sky_footprint',
                   help='Output file stem (written in the current directory)')
    return p.parse_args()


def read_region_cols(path):
    """Return RA, DEC and region ('N'/'S') arrays from one mock file."""
    cols = fitsio.FITS(str(path))[1].get_colnames()
    regcol = 'reg' if 'reg' in cols else 'PHOTSYS'
    if regcol not in cols:
        sys.exit(f"{path}: neither 'reg' nor 'PHOTSYS' column found")
    d = fitsio.read(str(path), columns=['RA', 'DEC', regcol])
    reg = np.char.strip(np.asarray(d[regcol]).astype(str))
    print(f"{path.name}: {len(d):,} rows (region from '{regcol}')")
    return np.asarray(d['RA']), np.asarray(d['DEC']), reg


def main():
    args = parse_args()
    model_dir = Path(args.model_dir) if args.model_dir else (
        DATA_DATE_DIR / 'N_neigh_lum50' / MODEL_DIR_TEMPLATE.format(
            obs_seed=0, sig_lgv_ref=DEFAULT_SIG_LGV_REF,
            sig_lgv_slope=DEFAULT_SIG_LGV_SLOPE,
            f_colour=DEFAULT_F_COLOUR, alpha=DEFAULT_ALPHA))
    print(f"Model directory: {model_dir}")

    ra, dec, reg = [], [], []
    for cap in ('NGC', 'SGC'):
        r, d, g = read_region_cols(model_dir / f'mock_{cap}.fits')
        ra.append(r); dec.append(d); reg.append(g)
    ra, dec, reg = np.concatenate(ra), np.concatenate(dec), np.concatenate(reg)

    fig = plt.figure(figsize=(8, 4.5))
    ax = init_sky()
    handles = []
    for r, col, name in (('N', args.colN, 'North'), ('S', args.colS, 'South')):
        m = reg == r
        print(f"  {name}: {m.sum():,} galaxies")
        ax.scatter(ax.projection_ra(ra[m]), ax.projection_dec(dec[m]),
                   color=col, s=0.25, marker='.', linewidths=0, rasterized=True)
        handles.append(mlines.Line2D([], [], color=col, marker='o', ls='none',
                                     markersize=6, label=name))
    ax.legend(handles=handles, loc='lower right', frameon=False)

    for ext, dpi in (('pdf', 300), ('jpg', 300)):
        out = f"{args.out}.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches='tight')
        print(f"Saved: {out}")


if __name__ == '__main__':
    main()
