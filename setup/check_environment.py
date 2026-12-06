"""Report environment information; does not download any models."""
import platform
import sys


def main():
    print("Python:", sys.version.split()[0])
    print("Platform:", platform.platform())
    for name in ("torch", "transformers"):
        try:
            module = __import__(name)
            print(f"{name}:", module.__version__)
        except ImportError:
            print(f"{name}: NOT INSTALLED")
    try:
        import torch
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA device:", torch.cuda.get_device_name(0))
            print("PyTorch CUDA runtime:", torch.version.cuda)
        elif hasattr(torch.backends, "mps"):
            print("Apple MPS available:", torch.backends.mps.is_available())
    except ImportError:
        pass


if __name__ == "__main__":
    main()
