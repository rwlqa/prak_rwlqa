"""Full operation timing; CUDA synchronization includes queued GPU work."""
import time
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class TimingRecord:
    milliseconds: float
    peak_vram_bytes: int | None

class LatencyProfiler:
    def __init__(self, device): self.device=torch.device(device)
    def synchronize(self):
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
    def measure(self, call):
        if self.device.type=='cuda': torch.cuda.reset_peak_memory_stats(self.device)
        self.synchronize(); start=time.perf_counter()
        result=call()
        self.synchronize(); elapsed=(time.perf_counter()-start)*1000
        peak=torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else None
        return result,TimingRecord(elapsed,peak)
