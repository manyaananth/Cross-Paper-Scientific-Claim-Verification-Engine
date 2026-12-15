"""Shared GPU/CPU timing, hardware telemetry, NVML sampling, and JSON serialization helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
from typing import Any, Callable

import numpy as np
import psutil
import torch


def _cuda_available() -> bool:
    return torch.cuda.is_available()


class CudaTimer:
    """Context manager measuring elapsed milliseconds on CUDA (via Events) or CPU."""

    def __init__(self, use_cuda: bool | None = None) -> None:
        self.use_cuda = _cuda_available() if use_cuda is None else (use_cuda and _cuda_available())
        self.ms: float = 0.0
        self._start_event: Any = None
        self._end_event: Any = None
        self._start_perf: float = 0.0

    def __enter__(self) -> CudaTimer:
        if self.use_cuda:
            torch.cuda.synchronize()
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        else:
            self._start_perf = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.use_cuda:
            self._end_event.record()
            torch.cuda.synchronize()
            self.ms = float(self._start_event.elapsed_time(self._end_event))
        else:
            self.ms = (time.perf_counter() - self._start_perf) * 1000.0


def reset_peak() -> None:
    """Reset CUDA peak memory stats if CUDA is available."""
    if _cuda_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float:
    """Return peak allocated CUDA memory in gigabytes (base-10 1e9), or 0.0 on CPU."""
    if _cuda_available():
        return float(torch.cuda.max_memory_allocated() / 1e9)
    return 0.0


def peak_reserved_gb() -> float:
    """Return peak reserved CUDA memory in gigabytes (base-10 1e9), or 0.0 on CPU."""
    if _cuda_available():
        return float(torch.cuda.max_memory_reserved() / 1e9)
    return 0.0


def _read_cpu_model() -> str:
    """Return a readable CPU model string across Windows and Linux."""
    proc = platform.processor()
    if platform.system() == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name"):
                        _, _, val = line.partition(":")
                        if val.strip():
                            return val.strip()
            except OSError:
                pass
    return proc or platform.machine() or "unknown"


def _nvml_driver_version() -> str | None:
    """Query NVIDIA driver version via pynvml, returning None if unavailable."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            ver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(ver, bytes):
                return ver.decode("utf-8", errors="replace")
            return str(ver)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def hardware_info() -> dict[str, Any]:
    """Collect CPU, RAM, OS, PyTorch, CUDA, and GPU metadata without raising on CPU-only hosts."""
    gpu_names: list[str] | None = None
    total_vram_gb: float | None = None

    if _cuda_available():
        try:
            count = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(count)]
            if count > 0:
                total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)
        except Exception:
            gpu_names = None
            total_vram_gb = None

    try:
        ram_gb = round(psutil.virtual_memory().total / 1e9, 2)
    except Exception:
        ram_gb = None

    return {
        "gpu_names": gpu_names,
        "total_vram_gb": total_vram_gb,
        "driver_version": _nvml_driver_version(),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "cpu_model": _read_cpu_model(),
        "logical_cores": psutil.cpu_count(logical=True) or os.cpu_count(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
    }


class NvmlSampler(threading.Thread):
    """Background NVML sampler recording GPU util, VRAM, power, and temperature."""

    def __init__(
        self,
        interval_s: float = 1.0,
        writer: Any | None = None,
        device_index: int = 0,
    ) -> None:
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.writer = writer
        self.device_index = device_index
        self._stop_event = threading.Event()
        self._samples: list[dict[str, Any]] = []
        self._pynvml: Any = None
        self._handle: Any = None
        self._nvml_active = False

    def start(self) -> NvmlSampler:
        """Initialize NVML and start sampling; becomes a no-op if NVML is unavailable."""
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._pynvml = pynvml
            self._handle = handle
            self._nvml_active = True
            super().start()
        except Exception:
            self._nvml_active = False
        return self

    def _read_sample(self) -> dict[str, Any] | None:
        if not self._nvml_active or self._pynvml is None or self._handle is None:
            return None
        pynvml = self._pynvml
        handle = self._handle

        util_pct: float | None = None
        mem_used_gb: float | None = None
        power_w: float | None = None
        temperature_c: float | None = None

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            util_pct = float(util.gpu)
        except Exception:
            pass
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used_gb = round(float(mem.used) / 1e9, 4)
        except Exception:
            pass
        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            power_w = round(float(power_mw) / 1000.0, 2)
        except Exception:
            pass
        try:
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            temperature_c = float(temp)
        except Exception:
            pass

        return {
            "timestamp": time.time(),
            "gpu_util_pct": util_pct,
            "mem_used_gb": mem_used_gb,
            "power_w": power_w,
            "temperature_c": temperature_c,
        }

    def run(self) -> None:
        step = 0
        while not self._stop_event.is_set():
            sample = self._read_sample()
            if sample is not None:
                self._samples.append(sample)
                if self.writer is not None:
                    if sample["gpu_util_pct"] is not None:
                        self.writer.add_scalar("gpu/util_pct", sample["gpu_util_pct"], step)
                    if sample["mem_used_gb"] is not None:
                        self.writer.add_scalar("gpu/mem_used_gb", sample["mem_used_gb"], step)
                step += 1
            self._stop_event.wait(self.interval_s)

    def stop(self) -> list[dict[str, Any]]:
        """Stop sampling, shut down NVML cleanly, and return collected samples."""
        self._stop_event.set()
        if self._nvml_active and self.is_alive():
            self.join(timeout=max(2.0, self.interval_s * 2.0))
        if self._nvml_active and self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_active = False
        return list(self._samples)


def git_hash() -> str:
    """Return short HEAD git commit hash, or 'unknown' outside a git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays, torch tensors, and Paths into JSON-safe objects."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def save_json(path: str | Path, obj: Any) -> Path:
    """Save result payload enriched with hardware_info(), git_hash(), and UTC timestamp."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "result": _to_json_safe(obj),
        "hardware": _to_json_safe(hardware_info()),
        "git": git_hash(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def bench(
    fn: Callable[[], Any],
    warmup: int = 1,
    runs: int = 3,
    use_cuda: bool | None = None,
) -> dict[str, Any]:
    """Run warm-up iterations then time `runs` executions of `fn` using CudaTimer."""
    for _ in range(warmup):
        fn()

    reset_peak()
    runs_ms: list[float] = []
    for _ in range(runs):
        with CudaTimer(use_cuda=use_cuda) as timer:
            fn()
        runs_ms.append(timer.ms)

    arr = np.asarray(runs_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)) if runs_ms else 0.0,
        "std_ms": float(np.std(arr)) if runs_ms else 0.0,
        "runs_ms": runs_ms,
        "peak_vram_gb": peak_vram_gb(),
    }
