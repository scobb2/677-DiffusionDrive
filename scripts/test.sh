#!/bin/bash
# To use SparseDrive on the data
# bash ./tools/dist_test.sh \
#     projects/configs/sparsedrive_small_stage2.py \
#     ckpt/sparsedrive_stage2.pth \
#     8 \
#     --deterministic \
#     --eval bbox
#     # --result_file ./work_dirs/sparsedrive_small_stage2/results.pkl

# to use DiffusionDrive on the test data:
bash ./tools/dist_test.sh \
    projects/configs/diffusiondrive_configs/diffusiondrive_small_stage2.py \
    resources/checkpoints/diffusiondrive_nusc_stage2.pth \
    1 \
    --deterministic \
    --eval bbox