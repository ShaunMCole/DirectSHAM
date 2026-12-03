#!/bin/bash
# run_lightcone.sh — Build the onion-shell lightcone mock for the default model
# in config.py. Snapshots and shell boundaries come from LIGHTCONE_SHELLS.
#
# Stages:
#   checkpoint  — make_checkpoint_snap.py, one per snapshot (compute node,
#                 400GB, ~35 min each). Snapshots whose N and S checkpoints
#                 already exist are skipped, so the stage can be resumed in a
#                 new allocation, or split across nodes with --snaps.
#   mock        — make_mock_snap.py for every snapshot, N then S (login node OK)
#   assemble    — make_lightcone.py: slice shells in real-space Z, stack,
#                 split NGC/SGC (login node OK)
#
# Snapshot 45 is the cut-sky snapshot: by default its lightcone checkpoint is
# a symlink to the cut-sky checkpoint of the same model (--no_link45 to build
# it instead).
#
# Compute node:
#   salloc --nodes=1 --qos=interactive --constraint=cpu --account=desi --mem=400GB --time=04:00:00
#
# Examples:
#   bash run_lightcone.sh --stage checkpoint                     # all snapshots
#   bash run_lightcone.sh --stage checkpoint --snaps "50 47 43"  # one node
#   bash run_lightcone.sh --stage checkpoint --snaps "41 40 39"  # another node
#   bash run_lightcone.sh --stage mock
#   bash run_lightcone.sh --stage assemble
#
# Model options (default: config.py): --sig_lgv_ref --sig_lgv_slope --f_colour
#   --alpha --proxy --alpha_proxy --colour_proxy (as for run_pipeline.sh).

set -e

source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
export PYTHONPATH=:$SCRATCH/LSS/py:$HOME/DirectSHAM/pipeline:$PYTHONPATH

cd ~/DirectSHAM/pipeline

read SIG_LGV_REF SIG_LGV_SLOPE F_COLOUR ALPHA <<< "$(python -c 'import config as c; print(c.DEFAULT_SIG_LGV_REF, c.DEFAULT_SIG_LGV_SLOPE, c.DEFAULT_F_COLOUR, c.DEFAULT_ALPHA)')"
STAGE=""
SNAPS=""
LINK45=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --stage)         STAGE=$2;         shift 2 ;;
        --snaps)         SNAPS=$2;         shift 2 ;;
        --no_link45)     LINK45=0;         shift 1 ;;
        --sig_lgv_ref)   SIG_LGV_REF=$2;   shift 2 ;;
        --sig_lgv_slope) SIG_LGV_SLOPE=$2; shift 2 ;;
        --f_colour)      F_COLOUR=$2;      shift 2 ;;
        --alpha)         ALPHA=$2;         shift 2 ;;
        --proxy)         export DIRECTSHAM_PROXY=$2;        shift 2 ;;
        --colour_proxy)  export DIRECTSHAM_COLOUR_PROXY=$2; shift 2 ;;
        --alpha_proxy)   export DIRECTSHAM_ALPHA_PROXY=$2;  shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

case $STAGE in
    checkpoint|mock|assemble) ;;
    *) echo "Give --stage checkpoint|mock|assemble"; exit 1 ;;
esac

ALL_SNAPS=$(python -c "import config as c; print(' '.join(str(s[0]) for s in c.LIGHTCONE_SHELLS))")
[[ -z "$SNAPS" ]] && SNAPS=$ALL_SNAPS

MODEL="--sig_lgv_ref $SIG_LGV_REF --sig_lgv_slope $SIG_LGV_SLOPE --f_colour $F_COLOUR"

# Lightcone directory and the matching cut-sky model directory
read LC_DIR CS_DIR <<< "$(python -c "
import config as c
from pipeline_utils import make_lightcone_paths
lc = make_lightcone_paths(sig_lgv_ref=$SIG_LGV_REF, sig_lgv_slope=$SIG_LGV_SLOPE,
                          f_colour=$F_COLOUR, alpha=$ALPHA)['lightcone_dir']
cs = c.DATA_DATE_DIR / 'N_neigh_lum50' / c.MODEL_DIR_TEMPLATE.format(
    obs_seed=0, sig_lgv_ref=$SIG_LGV_REF, sig_lgv_slope=$SIG_LGV_SLOPE,
    f_colour=$F_COLOUR, alpha=$ALPHA)
print(lc, cs)")"

echo "============================================================"
echo "stage=$STAGE  snapshots: $SNAPS"
echo "$MODEL --alpha $ALPHA"
python -c "import config as c; print(f'alpha_proxy={c.ALPHA_PROXY}  colour_proxy={c.COLOUR_PROXY}')"
echo "lightcone dir: $LC_DIR"
python -c "import config as c; [print(f'  snap{s:02d}  z_snap={zs:.2f}  shell {z0:.3f}-{z1:.3f}') for s, zs, z0, z1 in c.LIGHTCONE_SHELLS]"
echo "============================================================"

if [[ $STAGE == checkpoint ]]; then
    # make_checkpoint_snap.py takes alpha_v from config.py (it has no --alpha option)
    CFG_ALPHA=$(python -c 'import config as c; print(c.DEFAULT_ALPHA)')
    if [[ "$CFG_ALPHA" != "$ALPHA" ]]; then
        echo "make_checkpoint_snap.py uses alpha_v from config.py ($CFG_ALPHA), not --alpha $ALPHA"; exit 1
    fi
    mkdir -p "$LC_DIR"
    for SNAP in $SNAPS; do
        SN=$(printf "%02d" $SNAP)
        if [[ -e "$LC_DIR/subhalos_N_snap$SN.fits" && -e "$LC_DIR/subhalos_S_snap$SN.fits" ]]; then
            echo "--- snap$SN: checkpoints exist, skipping ---"; continue
        fi
        if [[ $SNAP == 45 && $LINK45 == 1 ]]; then
            for R in N S; do
                SRC="$CS_DIR/subhalos_${R}_70.0_N_neigh_vpeak1000.fits"
                [[ -e "$SRC" ]] || { echo "Cut-sky checkpoint missing: $SRC (use --no_link45)"; exit 1; }
                ln -sf "$SRC" "$LC_DIR/subhalos_${R}_snap45.fits"
            done
            echo "--- snap45: linked to cut-sky checkpoints ---"; continue
        fi
        echo "--- snap$SN: make_checkpoint_snap.py ---"
        python make_checkpoint_snap.py --snapshot $SNAP --reg NS $MODEL
    done
fi

if [[ $STAGE == mock ]]; then
    for SNAP in $SNAPS; do
        for R in N S; do     # N must come before S
            echo "--- snap$(printf "%02d" $SNAP) $R: make_mock_snap.py ---"
            python make_mock_snap.py --snapshot $SNAP --reg $R $MODEL --alpha $ALPHA
        done
    done
fi

if [[ $STAGE == assemble ]]; then
    python make_lightcone.py $MODEL --alpha $ALPHA
fi

echo "Stage '$STAGE' complete."
