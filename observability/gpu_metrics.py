# observability/gpu_metrics.py
"""
GPU Metrics: pynvml + Prometheus (Module 12.02).

Programmatic access to VRAM, utilization, temperature, power draw.
A background daemon poller exports everything to Prometheus gauges.

    pip install pynvml prometheus-client

Alert thresholds (see observability/prometheus/alert_rules.yml):
    VRAM > 95%              -> OOM imminent: alert IMMEDIATELY
    Temp > 90C              -> Critical: alert IMMEDIATELY
    GPU util < 20% for 5min -> Possible job stall
"""
import time, threading, logging
from dataclasses import dataclass
from prometheus_client import Gauge, start_http_server

try:
    import pynvml
except ImportError:          # No NVIDIA driver / pynvml on this machine
    pynvml = None

logger = logging.getLogger(__name__)


# ── Data ───────────────────────────────────────────────────────────────────────
@dataclass
class GPUMetrics:
    """One sample for one GPU."""
    gpu_index: int
    gpu_name: str
    vram_used_mb: float
    vram_total_mb: float
    vram_percent: float
    utilization_percent: float
    temperature_celsius: float
    power_draw_watts: float

    @property
    def vram_used_bytes(self) -> int:
        return int(self.vram_used_mb * 1024 ** 2)

    @property
    def vram_total_bytes(self) -> int:
        return int(self.vram_total_mb * 1024 ** 2)


# ── Prometheus gauges (labels: gpu_index, gpu_name) ────────────────────────────
GPU_LABELS = ['gpu_index', 'gpu_name']
GPU_VRAM_USED  = Gauge('gpu_vram_used_bytes',       'VRAM used (bytes)',   GPU_LABELS)
GPU_VRAM_TOTAL = Gauge('gpu_vram_total_bytes',      'VRAM total (bytes)',  GPU_LABELS)
GPU_VRAM_PCT   = Gauge('gpu_vram_percent',          'VRAM used %',         GPU_LABELS)
GPU_UTIL       = Gauge('gpu_utilization_percent',   'GPU util %',          GPU_LABELS)
GPU_TEMP       = Gauge('gpu_temperature_celsius',   'GPU temp',            GPU_LABELS)
GPU_POWER      = Gauge('gpu_power_draw_watts',      'GPU power draw (W)',  GPU_LABELS)


# ── Collector ──────────────────────────────────────────────────────────────────
class GPUCollector:
    """
    Reads GPU telemetry through NVML. Safe to construct on a machine without
    an NVIDIA GPU: `available` is False and collect() yields nothing.
    """

    def __init__(self):
        self._device_count = 0
        self.available = False
        if pynvml is None:
            logger.warning("pynvml not installed: GPU metrics disabled")
            return
        try:
            pynvml.nvmlInit()
            self._device_count = pynvml.nvmlDeviceGetCount()
            self.available = self._device_count > 0
            logger.info("NVML initialized: %d GPU(s) found", self._device_count)
        except Exception as e:      # pynvml.NVMLError on machines without a driver
            logger.warning("NVML init failed (%s): GPU metrics disabled", e)

    @property
    def device_count(self) -> int:
        return self._device_count

    def collect(self) -> list[GPUMetrics]:
        """Sample every GPU once."""
        samples: list[GPUMetrics] = []
        for i in range(self._device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            mem   = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util  = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp  = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW -> W
            samples.append(GPUMetrics(
                gpu_index=i,
                gpu_name=name,
                vram_used_mb=mem.used / 1024 ** 2,
                vram_total_mb=mem.total / 1024 ** 2,
                vram_percent=mem.used / mem.total * 100,
                utilization_percent=util.gpu,
                temperature_celsius=temp,
                power_draw_watts=power,
            ))
        return samples

    def update_gauges(self) -> list[GPUMetrics]:
        """Collect once and push every sample into the Prometheus gauges."""
        samples = self.collect()
        for m in samples:
            labels = {'gpu_index': str(m.gpu_index), 'gpu_name': m.gpu_name}
            GPU_VRAM_USED.labels(**labels).set(m.vram_used_bytes)
            GPU_VRAM_TOTAL.labels(**labels).set(m.vram_total_bytes)
            GPU_VRAM_PCT.labels(**labels).set(m.vram_percent)
            GPU_UTIL.labels(**labels).set(m.utilization_percent)
            GPU_TEMP.labels(**labels).set(m.temperature_celsius)
            GPU_POWER.labels(**labels).set(m.power_draw_watts)
        return samples

    def shutdown(self) -> None:
        if pynvml is not None and self.available:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


# ── Background poller ──────────────────────────────────────────────────────────
def start_gpu_metrics_poller(collector: GPUCollector, interval: float = 15.0) -> threading.Thread | None:
    """
    Poll on a daemon thread every `interval` seconds and update the gauges.
    daemon=True: the thread dies with the main process, no explicit cleanup.
    15s balances freshness against overhead: slower than 30s misses the
    transient spikes that indicate OOM conditions.
    """
    if not collector.available:
        logger.warning("No GPU available: metrics poller not started")
        return None

    def _loop():
        while True:
            try:
                collector.update_gauges()
            except Exception as e:
                logger.error("GPU metrics poll failed: %s", e)
            time.sleep(interval)

    thread = threading.Thread(target=_loop, name="gpu-metrics-poller", daemon=True)
    thread.start()
    logger.info("GPU metrics poller started (interval=%.0fs)", interval)
    return thread


if __name__ == "__main__":
    # Standalone exporter: python -m observability.gpu_metrics  ->  http://localhost:9101/metrics
    logging.basicConfig(level=logging.INFO)
    collector = GPUCollector()
    start_http_server(9101)
    start_gpu_metrics_poller(collector, interval=15.0)
    print("GPU metrics exporter on :9101/metrics  (Ctrl+C to stop)")
    try:
        while True:
            for m in collector.collect():
                print(f"GPU{m.gpu_index} {m.gpu_name}: VRAM {m.vram_percent:.0f}% "
                      f"util {m.utilization_percent:.0f}% temp {m.temperature_celsius:.0f}C "
                      f"power {m.power_draw_watts:.0f}W")
            time.sleep(15)
    except KeyboardInterrupt:
        collector.shutdown()
