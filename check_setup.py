import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import sklearn
import torch


def get_device() -> torch.device:
    """
    Select the best available device.

    NVIDIA GPU with CUDA -> cuda
    No CUDA-compatible GPU -> cpu
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def main() -> None:
    device = get_device()

    print("=" * 50)
    print("SYSTEM INFORMATION")
    print("=" * 50)
    print(f"Operating system : {platform.platform()}")
    print(f"Python version   : {sys.version.split()[0]}")

    print("\n" + "=" * 50)
    print("PACKAGE VERSIONS")
    print("=" * 50)
    print(f"PyTorch          : {torch.__version__}")
    print(f"Pandas           : {pd.__version__}")
    print(f"NumPy            : {np.__version__}")
    print(f"Scikit-learn     : {sklearn.__version__}")
    print(f"Matplotlib       : {matplotlib.__version__}")

    print("\n" + "=" * 50)
    print("GPU / CUDA INFORMATION")
    print("=" * 50)

    print(f"CUDA available   : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version     : {torch.version.cuda}")
        print(f"GPU count        : {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} name       : {torch.cuda.get_device_name(i)}")

    else:
        print("GPU name         : No CUDA-compatible NVIDIA GPU detected")

    print(f"Selected device  : {device}")

    print("\n" + "=" * 50)
    print("TENSOR TEST")
    print("=" * 50)

    x = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=torch.float32,
        device=device,
    )

    y = torch.tensor(
        [[2.0, 0.0], [1.0, 2.0]],
        dtype=torch.float32,
        device=device,
    )

    result = torch.matmul(x, y)

    print("Input tensor:")
    print(x)

    print("\nMatrix multiplication result:")
    print(result)

    print("\nTensor device:")
    print(result.device)

    print("\nSetup completed successfully.")


if __name__ == "__main__":
    main()