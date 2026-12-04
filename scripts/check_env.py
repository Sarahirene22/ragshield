"""Environment check. Run:  python scripts/check_env.py

Prints Python/OS/GPU info and which libraries are installed. It never
crashes on a missing library; it just reports it, so you can see exactly
what is wrong.
"""
from __future__ import annotations

import importlib
import platform
import sys

from ragshield.config import in_colab, load_config

LIBS = [
    "numpy", "pandas", "yaml", "tqdm", "sklearn",
    "sentence_transformers", "faiss", "pymupdf", "streamlit", "plotly", "torch",
]


def main() -> int:
    cfg = load_config()
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Platform    : {platform.platform()}")
    print(f"Colab       : {in_colab()}")
    print(f"Results dir : {cfg['paths']['results_dir']}")
    print("-" * 40)

    missing = []
    for name in LIBS:
        try:
            mod = importlib.import_module(name)
            print(f"OK       {name:<22} {getattr(mod, '__version__', '')}")
        except ImportError:
            print(f"MISSING  {name}")
            missing.append(name)

    try:
        import torch
        print("-" * 40)
        if torch.cuda.is_available():
            print(f"GPU         : {torch.cuda.get_device_name(0)}")
        elif torch.backends.mps.is_available():
            print("GPU         : Apple MPS (available)")
        else:
            print("GPU         : none (CPU only)")
    except ImportError:
        pass

    print("-" * 40)
    if missing:
        print(f"{len(missing)} missing: {', '.join(missing)}")
        print("Fix: pip install -r requirements.txt")
        return 1
    print("Environment looks good.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
