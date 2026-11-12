from dataclasses import dataclass
from typing import Literal
import torch

@dataclass(frozen=True, order=True)
class CaseId:
    fold: str
    source_file: str
    scene_id: str
    agent_id: str
    origin_frame: int

@dataclass(frozen=True)
class SamplingConfig:
    k: int = 20
    dt: float = 0.4
    checkpoints: tuple[int, ...] = (4, 6, 8)
    initial_schedule: tuple[int, ...] = tuple(range(100, -1, -10))

    def __post_init__(self):
        if self.k != 20 or self.dt != 0.4 or self.initial_schedule != tuple(range(100, -1, -10)):
            raise ValueError("Protocol requires K=20, dt=0.4, and 10-NFE DDIM")

@dataclass(frozen=True)
class SampleState:
    level: int
    x: torch.Tensor
    nfe: int

@dataclass(frozen=True)
class SampleTrace:
    states: dict[int, SampleState]
    schedule: tuple[int, ...]
    nfe: int

    def at_nfe(self, nfe: int) -> SampleState:
        return self.states[self.schedule[nfe]]

@dataclass(frozen=True)
class ActionSpec:
    name: str
    source_nfe: int | None
    schedule: tuple[int, ...]
    nfe: int
    kind: Literal["reuse", "fresh"]

@dataclass(frozen=True)
class ActionResult:
    name: str
    positions: torch.Tensor
    nfe: int
    pre_update_nfe: int
    source_level: int
