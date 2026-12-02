"""
GPU/CPU device configuration for TensorFlow.

By default, uses CPU for maximum portability and reproducibility.
Set environment variable ``USE_GPU=1`` before running to enable GPU
acceleration (requires compatible CUDA toolkit).

Must be called BEFORE importing TensorFlow.
"""

import os
import subprocess


def configure_device():
    """
    Configure TensorFlow device. Call BEFORE importing TensorFlow.

    - Default (USE_GPU=0): CPU only — portable, no CUDA required
    - USE_GPU=1: GPU with auto-detected CUDA toolkit path
    """
    if os.environ.get("USE_GPU", "0") != "1":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return

    # GPU mode: find libdevice.10.bc and tell XLA where it is
    try:
        result = subprocess.run(
            ["find", "/usr", "-name", "libdevice.10.bc", "-print", "-quit"],
            capture_output=True, text=True, timeout=10,
        )
        libdevice = result.stdout.strip()
        if libdevice:
            # XLA expects {dir}/nvvm/libdevice/libdevice.10.bc
            # Build the correct path regardless of where the file actually lives
            from pathlib import Path
            p = Path(libdevice)
            if p.parent.name == "libdevice" and p.parent.parent.name == "nvvm":
                cuda_dir = str(p.parent.parent.parent)
            elif p.parent.name == "libdevice":
                cuda_dir = str(p.parent.parent)
                # Create nvvm/libdevice symlink if missing
                nvvm_dir = p.parent.parent / "nvvm" / "libdevice"
                if not nvvm_dir.exists():
                    try:
                        nvvm_dir.parent.mkdir(parents=True, exist_ok=True)
                        nvvm_dir.symlink_to(p.parent)
                    except PermissionError:
                        pass
            else:
                cuda_dir = str(p.parent)

            os.environ.setdefault("XLA_FLAGS", f"--xla_gpu_cuda_data_dir={cuda_dir}")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
