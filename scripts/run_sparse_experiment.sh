#!/usr/bin/env bash
# End-to-end sparse-view experiment for one scene and one view count.
#
# Expected layout (clone the official 3DGS repo next to this one):
#   workspace/
#     gaussian-splatting/            <- https://github.com/graphdeco-inria/gaussian-splatting
#     sparse-view-3dgs-depth-priors/ <- this repo
#     data/tandt/truck/{images,sparse/0}   <- Tanks & Temples "truck" (COLMAP format)
#
# Usage:  bash scripts/run_sparse_experiment.sh ../data/tandt/truck 6
set -euo pipefail

SCENE=${1:?path to full COLMAP scene}
N=${2:-6}
NAME=$(basename "$SCENE")
GS=../gaussian-splatting
OUT=experiments/${NAME}_${N}v

# 1) Keep N evenly spaced views (cameras/poses filtered to those views)
python our_method/subsample_views.py --data_dir "$SCENE" --output_dir "$OUT/vanilla" --n_views "$N"
cp -r "$OUT/vanilla" "$OUT/depth"

# 2) Depth-lifted initialization: MiDaS depth -> scale-aligned to COLMAP -> back-projected PLY
python our_method/depth_init.py --data_dir "$OUT/depth" \
       --original_data_dir "$SCENE" \
       --output_ply "$OUT/depth/sparse/0/points3D.ply" --stride 4

# 3) Train + render + score both variants with UNMODIFIED 3DGS.
#    3DGS loads sparse/0/points3D.ply as its initial point cloud, so swapping
#    that file is the only change between the two runs.
for V in vanilla depth; do
  python $GS/train.py  -s "$OUT/$V" -m "$OUT/$V/model" --eval --iterations 30000
  python $GS/render.py -m "$OUT/$V/model"
  python $GS/metrics.py -m "$OUT/$V/model"     # PSNR / SSIM / LPIPS -> results.json
done
