#!/bin/bash

CONFIG=$1
CHECKPOINT=$2
GPUS=$3
PORT=${PORT:-29611}

# Add this line to enable detailed debugging && CUDA errors
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=1

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/test.py $CONFIG $CHECKPOINT --launcher pytorch ${@:4}

# Optional: Unset the variable afterwards if desired
unset TORCH_DISTRIBUTED_DEBUG