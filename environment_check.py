"""
environment_check.py
Stage 0.5 - Hardware & software diagnostic for the FlyWire artificial-brain project.
"""

import sys
import os
import platform
import shutil
import subprocess
import importlib
import json


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def safe_import(name):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def get_windows_ram_gb():
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullTotalPhys / (1024 ** 3), stat.ullAvailPhys / (1024 ** 3)


def main():
    report = {}

    section("1. PYTHON")
    print("Python version:", sys.version)
    print("Executable:", sys.executable)
    print("Platform:", platform.platform())
    report["python_version"] = sys.version.split()[0]
    report["platform"] = platform.platform()

    section("2. CPU")
    print("Processor:", platform.processor())
    print("Logical CPU count:", os.cpu_count())
    report["cpu_count"] = os.cpu_count()

    section("3. RAM")
    psutil = safe_import("psutil")
    if psutil:
        vm = psutil.virtual_memory()
        print(f"Total RAM: {vm.total / (1024**3):.1f} GB")
        print(f"Available RAM: {vm.available / (1024**3):.1f} GB")
        report["ram_total_gb"] = round(vm.total / (1024 ** 3), 1)
        report["ram_available_gb"] = round(vm.available / (1024 ** 3), 1)
    elif platform.system() == "Windows":
        total, avail = get_windows_ram_gb()
        print(f"Total RAM: {total:.1f} GB")
        print(f"Available RAM: {avail:.1f} GB")
        report["ram_total_gb"] = round(total, 1)
        report["ram_available_gb"] = round(avail, 1)
    else:
        print("psutil not installed; skipping (non-Windows fallback not implemented).")

    section("4. DISK SPACE")
    total, used, free = shutil.disk_usage(os.getcwd())
    print(f"Total: {total / (1024**3):.1f} GB")
    print(f"Free:  {free / (1024**3):.1f} GB")
    report["disk_free_gb"] = round(free / (1024 ** 3), 1)

    section("5. NVIDIA GPU (via nvidia-smi)")
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0:
            print(out.stdout.strip())
            report["nvidia_smi"] = out.stdout.strip()
        else:
            print("nvidia-smi returned an error:", out.stderr.strip())
    except FileNotFoundError:
        print("nvidia-smi not found on PATH. Is the NVIDIA driver installed?")
    except Exception as e:
        print("Could not run nvidia-smi:", e)

    section("6. PYTORCH / CUDA")
    torch = safe_import("torch")
    if torch is None:
        print("torch is NOT installed yet - expected on a fresh environment.")
        report["torch_installed"] = False
    else:
        print("torch version:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        report["torch_installed"] = True
        report["torch_version"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                cap = torch.cuda.get_device_capability(i)
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / (1024 ** 3)
                print(f"  GPU {i}: {name}, compute capability sm_{cap[0]}{cap[1]}, "
                      f"VRAM {vram_gb:.1f} GB")
            print("torch.version.cuda:", torch.version.cuda)
            try:
                x = torch.randn(1024, 1024, device="cuda")
                y = x @ x
                torch.cuda.synchronize()
                print("GPU matmul sanity check: OK")
                report["gpu_matmul_ok"] = True
            except Exception as e:
                print("GPU matmul sanity check FAILED:", e)
                print("(This usually means the installed torch build doesn't ship")
                print(" kernels for this GPU's compute capability - common on new GPUs.)")
                report["gpu_matmul_ok"] = False

    section("7. SCIENTIFIC PYTHON PACKAGES")
    packages = ["numpy", "scipy", "pandas", "networkx", "matplotlib",
                "sklearn", "numba", "torchvision", "torch_geometric",
                "dgl", "h5py", "pyarrow", "tqdm", "psutil"]
    for pkg in packages:
        mod = safe_import(pkg)
        version = getattr(mod, "__version__", "unknown") if mod else None
        status = f"OK ({version})" if mod else "not installed"
        print(f"  {pkg:16s} {status}")
        report[f"pkg_{pkg}"] = version if mod else None

    section("SUMMARY (copy this whole JSON block back to Claude)")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()