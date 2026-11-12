"""Single on-device deterministic DDIM implementation for all actions."""
import torch
from adaptive_mid.contracts import SampleState, SampleTrace

class DDIMSampler:
    def __init__(self, adapter):
        self.adapter = adapter
        self.schedule = adapter.var_sched
        if self.schedule.num_steps != 100:
            raise ValueError("MID checkpoint must use 100 noise steps")

    def run(self, context: torch.Tensor, levels: tuple[int, ...], initial: torch.Tensor,
            save_levels: frozenset[int] = frozenset()) -> SampleTrace:
        return self.run_prefix(context, levels, initial, len(levels)-1, save_levels)

    def run_prefix(self, context: torch.Tensor, levels: tuple[int, ...], initial: torch.Tensor,
                   stop_nfe: int, save_levels: frozenset[int] = frozenset()) -> SampleTrace:
        if len(levels) < 2 or levels[-1] != 0 or any(a <= b for a, b in zip(levels, levels[1:])):
            raise ValueError("Levels must strictly decrease to zero")
        if not 0 < stop_nfe <= len(levels)-1:
            raise ValueError("Invalid pre-update stop")
        if max(levels) > 100 or min(levels) < 0:
            raise ValueError("Invalid noise level")
        if initial.ndim != 4 or initial.shape[0] != context.shape[0] or initial.shape[2] not in (11, 12) or initial.shape[3] != 2:
            raise ValueError("Expected x[B,K,11|12,2]")
        x = initial
        states = {levels[0]: SampleState(levels[0], x.detach().clone(), 0)}
        with torch.inference_mode():
            for i, (t, s) in enumerate(zip(levels[:stop_nfe], levels[1:stop_nfe+1]), 1):
                b, k, h, d = x.shape
                eps = self.adapter.predict_noise(x.reshape(b*k, h, d), t, context.repeat_interleave(k, 0)).reshape_as(x)
                at = self.schedule.alpha_bars[t]
                ass = self.schedule.alpha_bars[s]
                x0 = (x - torch.sqrt(1-at)*eps) / torch.sqrt(at)
                x = torch.sqrt(ass)*x0 + torch.sqrt(1-ass)*eps
                if s in save_levels or i == stop_nfe:
                    states[s] = SampleState(s, x.detach().clone(), i)
        return SampleTrace(states, levels, stop_nfe)
