#!/bin/bash
export PYTHONPATH="$(dirname $0)/..":$PYTHONPATH
# export PYTHONMALLOC=debug  # Help catch memory issues
export OMP_NUM_THREADS=1  # Limit OpenMP threads
# export OPENBLAS_NUM_THREADS=1  # Limit OpenBLAS threads
export MKL_NUM_THREADS=1  # Limit MKL thread
# export NUMEXPR_NUM_THREADS=1  # Limit NumExpr threads

# Set memory limits
# Increase process limit
# ulimit -u 32768  # Increase max user processes
# ulimit -n 4096   # Increase max file descriptors
# ulimit -v 6000000  # Memory limit ~7GB

# python tools/data_converter/nuscenes_converter.py nuscenes \
#     --root-path /mnt/d/data/nuscenes \
#     --canbus /mnt/d/data/nuscenes \
#     --out-dir /mnt/d/data/infos \
#     --extra-tag nuscenes \
#     --version v1.0-test

# python tools/data_converter/nuscenes_converter.py nuscenes \
#     --root-path ./data/nuscenes \
#     --canbus ./data/nuscenes \
#     --out-dir ./data/infos/ \
#     --extra-tag nuscenes \
#     --version v1.0-mini

# python -X dev \
#     tools/data_converter/nuscenes_converter.py nuscenes \
#     --root-path /mnt/d/data/nuscenes \
#     --canbus /mnt/d/data/nuscenes \
#     --out-dir /mnt/d/data/infos \
#     --extra-tag nuscenes \
#     --version v1.0 \
#     --batch-scenes 1

python -X dev \
    tools/data_converter/nuscenes_converter.py nuscenes \
    --root-path /mnt/d/data/nuscenes \
    --canbus /mnt/d/data/nuscenes \
    --out-dir /mnt/d/data/infos \
    --extra-tag nuscenes \
    --version v1.0