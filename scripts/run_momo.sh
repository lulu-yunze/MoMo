#!/bin/bash
# Run MoMo (or an ablation / the Shape of Motion baseline) on one scene, with the data flags used in the paper.
#
#   bash scripts/run_momo.sh <scene> [extra run_training.py flags]
#
# <scene>: apple | block | paper-windmill | spin | teddy                                   (DyCheck iPhone, in $DATA_ROOT/iphone)
#          Balloon1 | Balloon2 | Jumping | Playground | Skating | Truck | Umbrella          (NVIDIA, in $DATA_ROOT/nvidia)
#          davis/<seq>                                     (a DAVIS sequence preprocessed in $DATA_ROOT/DAVIS, see README)
#          custom/<seq>                       (a video preprocessed with SoM's process_custom.py in $DATA_ROOT/custom)
# Environment variables: DATA_ROOT (default ./data), OUT (work dir, default outputs/<scene>/momo_s<seed>), SEED (default 42).
# Extra flags go to run_training.py (--data.* flags after the data subcommand), e.g.
#   bash scripts/run_momo.sh teddy --momo.tau 0.1                          # stopping cutoff (Table 2)
#   bash scripts/run_momo.sh teddy --momo.pca-dim 0                        # 2-means without PCA (Table 3)
#   bash scripts/run_momo.sh teddy --init som --num-motion-bases 10        # Shape of Motion with 10 bases
# A finished run is not retrained; an interrupted one resumes from <work dir>/checkpoints/last.ckpt.
set -eo pipefail
[ $# -ge 1 ] || { sed -n 2,15p "$0"; exit 1; }
SCENE=$1; shift
DATA_ROOT=${DATA_ROOT:-data}; SEED=${SEED:-42}
case $SCENE in
  apple|paper-windmill|spin|teddy) DATA=(data:iphone --data.data-dir "$DATA_ROOT/iphone/$SCENE") ;;
  block) DATA=(data:iphone --data.data-dir "$DATA_ROOT/iphone/block" --data.depth-type lidar --data.camera-type original --data.scene-scale-override 0.30) ;;
  Balloon1|Balloon2|Jumping|Playground|Skating|Truck) DATA=(data:nvidia --data.data-dir "$DATA_ROOT/nvidia/$SCENE") ;;
  Umbrella) DATA=(data:nvidia --data.data-dir "$DATA_ROOT/nvidia/Umbrella-fixed") ;;
  davis/*) DATA=(data:davis --data.data-dir "$DATA_ROOT/DAVIS" --data.seq-name "${SCENE#davis/}") ;;
  custom/*) DATA=(data:custom --data.data-dir "$DATA_ROOT/custom" --data.seq-name "${SCENE#custom/}") ;;
  *) echo "unknown scene $SCENE"; sed -n 2,15p "$0"; exit 1 ;;
esac
# Flags of the data subcommand (--data.*) must come after it, all others before it.
ARGS=(); DATA_ARGS=(); to=ARGS
for a in "$@"; do [[ $a == --* ]] && { [[ $a == --data.* ]] && to=DATA_ARGS || to=ARGS; }; eval "$to+=(\"\$a\")"; done
OUT=${OUT:-outputs/$SCENE/momo_s$SEED}
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# The track cache (flow3d_preprocessed/cache) keeps the same 40k-track subset across runs of a scene.
python "$(dirname "$0")/../run_training.py" --work-dir "$OUT" --seed "$SEED" "${ARGS[@]}" "${DATA[@]}" --data.load-from-cache "${DATA_ARGS[@]}" 2>&1 | tee -a "$OUT/train.log"
