"""Device / GPU introspection (Section 2, lab 2.6)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Max resident blocks per SM by compute capability (CUDA C++ Programming Guide, "Compute Capabilities").
MAX_BLOCKS_PER_SM = {
    (7, 0): 32, (7, 2): 32, (7, 5): 16,
    (8, 0): 32, (8, 6): 16, (8, 7): 16, (8, 9): 24,
    (9, 0): 32, (10, 0): 32, (12, 0): 32,
}


@dataclass
class DeviceInfo:
    available: bool
    name: str = "cpu"
    torch_version: str | None = None
    cuda_version: str | None = None
    driver_version: str | None = None
    compute_capability: str | None = None
    sm_count: int | None = None
    warp_size: int | None = None
    total_memory_gb: float | None = None
    l2_cache_mb: float | None = None
    max_threads_per_sm: int | None = None
    max_warps_per_sm: int | None = None
    max_blocks_per_sm: int | None = None
    registers_per_sm: int | None = None
    shared_mem_per_block_kb: float | None = None
    shared_mem_per_sm_kb: float | None = None
    memory_bus_width_bits: int | None = None
    memory_clock_mhz: int | None = None
    theoretical_bandwidth_gbs: float | None = None
    pcie_link: str | None = None
    # kept for compatibility with v0.1 reports
    major: int | None = None
    minor: int | None = None
    multi_processor_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _nvml_info(index: int) -> dict[str, Any]:
    """Optional extras via NVML (pip install nvidia-ml-py): bus width, memory clock, PCIe link."""
    out: dict[str, Any] = {}
    try:
        import pynvml as nv
    except ImportError:
        return out
    try:
        nv.nvmlInit()
        h = nv.nvmlDeviceGetHandleByIndex(index)
        try:
            dv = nv.nvmlSystemGetDriverVersion()
            out["driver_version"] = dv.decode() if isinstance(dv, bytes) else dv
        except Exception:  # noqa: BLE001
            pass
        try:
            bus = int(nv.nvmlDeviceGetMemoryBusWidth(h))
            clk = int(nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM))
            out["memory_bus_width_bits"] = bus
            out["memory_clock_mhz"] = clk
            # NVML reports the memory clock such that 2 transfers/clock gives the datasheet number
            out["theoretical_bandwidth_gbs"] = round(2 * clk * 1e6 * bus / 8 / 1e9, 1)
        except Exception:  # noqa: BLE001
            pass
        try:
            out["pcie_link"] = (
                f"Gen{nv.nvmlDeviceGetCurrPcieLinkGeneration(h)} x{nv.nvmlDeviceGetCurrPcieLinkWidth(h)}"
                f" (max Gen{nv.nvmlDeviceGetMaxPcieLinkGeneration(h)} x{nv.nvmlDeviceGetMaxPcieLinkWidth(h)})"
            )
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    return out


def get_device_info(index: int | None = None) -> DeviceInfo:
    try:
        import torch
    except ImportError:
        return DeviceInfo(available=False, name="cpu (torch not installed)")

    info = DeviceInfo(available=torch.cuda.is_available(), torch_version=torch.__version__)
    if not info.available:
        info.name = "cpu"
        return info

    idx = torch.cuda.current_device() if index is None else index
    p = torch.cuda.get_device_properties(idx)
    info.name = p.name
    info.cuda_version = getattr(torch.version, "cuda", None)
    info.major, info.minor = p.major, p.minor
    info.compute_capability = f"{p.major}.{p.minor}"
    info.sm_count = info.multi_processor_count = p.multi_processor_count
    info.warp_size = getattr(p, "warp_size", 32)
    info.total_memory_gb = round(p.total_memory / 1024**3, 2)
    l2 = getattr(p, "L2_cache_size", None)
    info.l2_cache_mb = round(l2 / 1024**2, 1) if l2 else None
    info.max_threads_per_sm = getattr(p, "max_threads_per_multi_processor", None)
    if info.max_threads_per_sm:
        info.max_warps_per_sm = info.max_threads_per_sm // (info.warp_size or 32)
    info.max_blocks_per_sm = MAX_BLOCKS_PER_SM.get((p.major, p.minor), 16)
    info.registers_per_sm = getattr(p, "regs_per_multiprocessor", None) or 65536
    smb = getattr(p, "shared_memory_per_block_optin", None) or getattr(p, "shared_memory_per_block", None)
    sms = getattr(p, "shared_memory_per_multiprocessor", None)
    info.shared_mem_per_block_kb = round(smb / 1024, 1) if smb else None
    info.shared_mem_per_sm_kb = round(sms / 1024, 1) if sms else None
    for k, v in _nvml_info(idx).items():
        setattr(info, k, v)
    return info
