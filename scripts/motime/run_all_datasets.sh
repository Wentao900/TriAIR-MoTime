#!/bin/bash
set -e

DATASETS=(PixelRec Tianchi TaobaoFashion AmazonReview MovieLens News WikiPeople VISUELLE)

for ds in "${DATASETS[@]}"; do
  echo "=== Running MoTime pipeline for ${ds} ==="
  bash scripts/motime/ablation_all.sh "$ds"
done
