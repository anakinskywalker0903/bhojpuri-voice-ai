"""Hardware Verification Script for Bhojpuri Voice AI.

Reports:
- GPU Name & Driver / VRAM details
- PyTorch version and CUDA recognition status
- CPU model and core counts
- Total and available system RAM
- CUDA Tensor operation test (if CUDA is available)
"""

import ctypes
import os
import platform
import subprocess
import sys


def get_cpu_info():
    """Retrieve CPU model and logical/physical core counts."""
    cpu_info = {
        "processor": platform.processor(),
        "logical_cores": os.cpu_count() or 0,
        "physical_cores": None,
        "model_name": None,
    }

    # Query WMI on Windows for exact CPU name and core count
    if sys.platform == "win32":
        try:
            cmd = "powershell -NoProfile -Command \"Get-CimInstance Win32_Processor | Select-Object -Property Name, NumberOfCores, NumberOfLogicalProcessors | ConvertTo-Json\""
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
            if res.returncode == 0 and res.stdout.strip():
                import json
                data = json.loads(res.stdout.strip())
                # Handle single or multiple processors
                if isinstance(data, list):
                    data = data[0]
                cpu_info["model_name"] = data.get("Name", "").strip()
                cpu_info["physical_cores"] = data.get("NumberOfCores")
                cpu_info["logical_cores"] = data.get("NumberOfLogicalProcessors", cpu_info["logical_cores"])
        except Exception:
            pass

    return cpu_info


def get_system_ram():
    """Retrieve system physical RAM using Windows kernel32 GlobalMemoryStatusEx."""
    ram_info = {"total_gb": None, "available_gb": None}
    if sys.platform == "win32":
        try:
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
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_info["total_gb"] = round(stat.ullTotalPhys / (1024 ** 3), 2)
                ram_info["available_gb"] = round(stat.ullAvailPhys / (1024 ** 3), 2)
        except Exception as e:
            ram_info["error"] = str(e)
    return ram_info


def get_nvidia_smi_info():
    """Fallback / supplementary hardware info queried directly from nvidia-smi."""
    smi_info = {
        "available": False,
        "name": None,
        "total_vram_mb": None,
        "free_vram_mb": None,
        "driver_version": None,
        "cuda_umd_version": None,
    }
    try:
        # Check basic query
        cmd = "nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader,nounits"
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and res.stdout.strip():
            lines = res.stdout.strip().splitlines()
            parts = [p.strip() for p in lines[0].split(",")]
            if len(parts) >= 4:
                smi_info["available"] = True
                smi_info["name"] = parts[0]
                smi_info["total_vram_mb"] = float(parts[1])
                smi_info["free_vram_mb"] = float(parts[2])
                smi_info["driver_version"] = parts[3]
    except Exception:
        pass
    return smi_info


def main():
    print("=" * 70)
    print("Bhojpuri Voice AI — Hardware & Environment Verification")
    print("=" * 70)

    # 1. Python Environment
    print("\n[1] Python Environment:")
    print(f"  Python Version:     {platform.python_version()} ({sys.executable})")
    print(f"  Platform:           {platform.platform()}")

    # 2. CPU Information
    print("\n[2] CPU Information:")
    cpu = get_cpu_info()
    model = cpu["model_name"] or cpu["processor"] or "Unknown CPU"
    cores = cpu["physical_cores"] if cpu["physical_cores"] else "Unknown"
    threads = cpu["logical_cores"]
    print(f"  Processor:          {model}")
    print(f"  Physical Cores:     {cores}")
    print(f"  Logical Processors: {threads}")

    # 3. System RAM
    print("\n[3] System Memory (RAM):")
    ram = get_system_ram()
    if ram["total_gb"] is not None:
        print(f"  Total RAM:          {ram['total_gb']} GB")
        print(f"  Available RAM:      {ram['available_gb']} GB")
    else:
        print("  RAM Info:           Unable to retrieve via Win32 API")

    # 4. Low-level GPU Check via nvidia-smi
    smi = get_nvidia_smi_info()
    print("\n[4] NVIDIA Driver & Hardware (nvidia-smi):")
    if smi["available"]:
        print(f"  GPU Name:           {smi['name']}")
        print(f"  Total VRAM:         {smi['total_vram_mb']:.0f} MiB ({smi['total_vram_mb'] / 1024:.2f} GiB)")
        print(f"  Current Free VRAM:  {smi['free_vram_mb']:.0f} MiB ({smi['free_vram_mb'] / 1024:.2f} GiB)")
        print(f"  Driver Version:     {smi['driver_version']}")
    else:
        print("  nvidia-smi not available or no NVIDIA GPU detected.")

    # 5. PyTorch & CUDA Verification
    print("\n[5] PyTorch & CUDA Verification:")
    torch_installed = False
    try:
        import torch
        torch_installed = True
    except ImportError:
        print("  PyTorch Status:     NOT INSTALLED in this Python environment.")
        print("  Recommendation:     Install PyTorch with CUDA 12.1/12.4 support.")
        print("                      Command: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")

    if torch_installed:
        print(f"  PyTorch Version:    {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"  CUDA Available:     {cuda_avail}")
        if cuda_avail:
            print(f"  CUDA Version (Torch): {torch.version.cuda}")
            print(f"  Device Count:       {torch.cuda.device_count()}")
            dev_name = torch.cuda.get_device_name(0)
            dev_props = torch.cuda.get_device_properties(0)
            total_vram_gb = dev_props.total_memory / (1024 ** 3)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            free_vram_gb = free_bytes / (1024 ** 3)
            print(f"  Device Name:        {dev_name}")
            print(f"  Total VRAM:         {total_vram_gb:.2f} GB")
            print(f"  Free VRAM:          {free_vram_gb:.2f} GB")

            # 6. Small CUDA Tensor Test
            print("\n[6] CUDA Tensor Execution Test:")
            try:
                # Allocation and arithmetic test
                print("  Executing float32 matrix multiplication on cuda:0...")
                device = torch.device("cuda:0")
                size = 1024
                a = torch.randn(size, size, device=device, dtype=torch.float32)
                b = torch.randn(size, size, device=device, dtype=torch.float32)
                torch.cuda.synchronize()
                c = torch.matmul(a, b)
                torch.cuda.synchronize()

                peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                print(f"  Tensor Shape:       ({size}, {size}) x ({size}, {size}) -> ({size}, {size})")
                print(f"  Result Sum Check:   {float(c.sum().item()):.4e}")
                print(f"  Peak Memory Used:   {peak_mem_mb:.2f} MB")
                print("  CUDA Tensor Test:   SUCCESS (Device functional for neural compute)")
            except Exception as e:
                print(f"  CUDA Tensor Test:   FAILED ({e})")
        else:
            print("  CUDA is NOT available to PyTorch.")
            print("  Possible reasons: CPU-only PyTorch build or CUDA driver mismatch.")
    else:
        print("\n[6] CUDA Tensor Execution Test:")
        print("  Skipped: PyTorch is not yet installed.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
