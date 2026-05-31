from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from config import SETTINGS


@dataclass(frozen=True)
class SystemStats:
    cpu_percent: float
    memory_percent: float
    disk_percent: float
    disk_total_gb: float
    disk_used_gb: float
    disk_free_gb: float


def get_system_stats() -> dict[str, float]:
    """Return a lightweight snapshot of local CPU, memory, and disk usage."""
    disk_root = Path.home().anchor or "/"
    try:
        import psutil

        cpu_percent = psutil.cpu_percent(interval=SETTINGS.cpu_sample_seconds)
        memory_percent = psutil.virtual_memory().percent
        disk_usage = psutil.disk_usage(disk_root)
        disk_percent = disk_usage.percent
    except ImportError:
        cpu_percent = _fallback_cpu_percent()
        memory_percent = _fallback_memory_percent()
        disk_usage = shutil.disk_usage(disk_root)
        disk_percent = round((disk_usage.used / disk_usage.total) * 100.0, 2) if disk_usage.total else 0.0

    stats = SystemStats(
        cpu_percent=cpu_percent,
        memory_percent=memory_percent,
        disk_percent=disk_percent,
        disk_total_gb=round(disk_usage.total / (1024**3), 2),
        disk_used_gb=round(disk_usage.used / (1024**3), 2),
        disk_free_gb=round(disk_usage.free / (1024**3), 2),
    )
    return asdict(stats)


def _fallback_cpu_percent() -> float:
    try:
        load_average = os.getloadavg()[0]
        cpu_count = os.cpu_count() or 1
        return round(min(100.0, (load_average / cpu_count) * 100.0), 2)
    except (AttributeError, OSError):
        return 0.0


def _fallback_memory_percent() -> float:
    meminfo = _read_proc_meminfo()
    total = meminfo.get("MemTotal")
    available = meminfo.get("MemAvailable")
    if not total or not available:
        return 0.0
    used = total - available
    return round((used / total) * 100.0, 2)


def _read_proc_meminfo() -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                key, _, remainder = line.partition(":")
                number = remainder.strip().split(" ", 1)[0]
                if number.isdigit():
                    values[key] = float(number) * 1024.0
    except OSError:
        pass
    return values
