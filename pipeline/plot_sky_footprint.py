"""
plot_sky_footprint.py — Paper Fig. 2: sky coverage of the North and South
mock catalogues (Mollweide projection, galactic plane and ecliptic marked).

Reproduces catalogue_analysis.sky_plot(mock, ('N', 'S')) but with its own
region colours, so that North/South are not drawn in the red/blue used for
randoms/mock in later figures, plus a North/South legend. The point layer is
rasterised so the PDF stays small; a 300-dpi JPEG is also written.

Reads the default model's mock_N.fits (North) and mock_S.fits (South); the
mock catalogues carry no region column, so the region is set by the file.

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
    p.add_argument('--width', type=float, default=4.5,
                   help='Figure width in inches (default 4.5; the MNRAS column '
                        'is 3.3 in, so text prints at ~75%% of its nominal size)')
    p.add_argument('--out', default='sky_footprint',
                   help='Output file stem (written in the current directory)')
    return p.parse_args()


def read_radec(path):
    """Return RA, DEC arrays from one mock file."""
    d = fitsio.read(str(path), columns=['RA', 'DEC'])
    print(f"{path.name}: {len(d):,} rows")
    return np.asarray(d['RA']), np.asarray(d['DEC'])


def main():
    args = parse_args()
    model_dir = Path(args.model_dir) if args.model_dir else (
        DATA_DATE_DIR / 'N_neigh_lum50' / MODEL_DIR_TEMPLATE.format(
            obs_seed=0, sig_lgv_ref=DEFAULT_SIG_LGV_REF,
            sig_lgv_slope=DEFAULT_SIG_LGV_SLOPE,
            f_colour=DEFAULT_F_COLOUR, alpha=DEFAULT_ALPHA))
    print(f"Model directory: {model_dir}")

    # Draw at close to single-column size so labels stay legible when the
    # figure is scaled into the paper (init_sky's own default is 10 x 5 in).
    plt.rcParams.update({'font.size': 9, 'xtick.labelsize': 7,
                         'ytick.labelsize': 8, 'legend.fontsize': 8})
    fig = plt.figure(figsize=(args.width, 0.55 * args.width))
    ax = fig.add_subplot(111, projection='mollweide')
    init_sky(ax=ax)
    for coll in ax.collections:               # galactic plane and ecliptic:
        coll.set_sizes([5])                   # init_sky's dots suit a 10-in figure
    ax.spines['geo'].set_linewidth(1.2)       # stronger outer ellipse
    ax.spines['geo'].set_edgecolor('black')
    ax.grid(True, lw=0.5, alpha=0.6)
    handles = []
    for r, col, name in (('N', args.colN, 'North'), ('S', args.colS, 'South')):
        ra, dec = read_radec(model_dir / f'mock_{r}.fits')
        ax.scatter(ax.projection_ra(ra), ax.projection_dec(dec),
                   color=col, s=0.25, marker='.', linewidths=0, rasterized=True)
        handles.append(mlines.Line2D([], [], color=col, marker='o', ls='none',
                                     markersize=5, label=name))
    ax.legend(handles=handles, loc='lower right', frameon=False,
              bbox_to_anchor=(1.08, -0.08), handletextpad=0.2)

    for ext, dpi in (('pdf', 300), ('jpg', 300)):
        out = f"{args.out}.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches='tight')
        print(f"Saved: {out}")


if __name__ == '__main__':
    main()
