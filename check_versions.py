import torch
import mmcv
import os

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    # Print the name of the first GPU
    print("GPU 0:", torch.cuda.get_device_name(0))
    print("CUDA version (from torch):", torch.version.cuda)
else:
    print("No GPU detected.")

# Try to get nvcc version (if nvcc is in PATH)
nvcc_version = os.popen("nvcc --version").read().strip()
print("NVCC version:\n", nvcc_version)

print("MMCV version:", mmcv.__version__)