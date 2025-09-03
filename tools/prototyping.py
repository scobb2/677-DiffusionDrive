import multiprocessing
n_cores = multiprocessing.cpu_count()
print(f"CPU cores: {n_cores}")





import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU count:    ", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f" • GPU {i}: {torch.cuda.get_device_name(i)}")


