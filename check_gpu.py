import torch

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU             : {props.name}")
    print(f"VRAM            : {props.total_memory / 1024**3:.1f} GB")
    print(f"CUDA version    : {torch.version.cuda}")

    # quick test: matrix multiply on GPU
    x = torch.randn(2000, 2000, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("GPU compute test: OK ✅")
else:
    print("GPU not detected ❌ (driver issue or reboot pending)")
    