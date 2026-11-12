"""Joint energy score uses the biased V-statistic, including diagonal pairs."""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class QualityRecord:
    energy: torch.Tensor
    min_ade: torch.Tensor
    min_fde: torch.Tensor

def quality(samples: torch.Tensor, truth: torch.Tensor) -> QualityRecord:
    if samples.ndim != 4 or samples.shape[2:] != (11,2) or truth.shape != (samples.shape[0],11,2):
        raise ValueError("Expected samples [B,K,11,2], truth [B,11,2]")
    k = samples.shape[1]
    first = torch.linalg.vector_norm((samples-truth[:,None]).reshape(samples.shape[0],k,-1),dim=-1).mean(1)/math.sqrt(11)
    pair = torch.linalg.vector_norm((samples[:,:,None]-samples[:,None,:]).reshape(samples.shape[0],k,k,-1),dim=-1).mean((1,2))/math.sqrt(11)
    errors = torch.linalg.vector_norm(samples-truth[:,None],dim=-1)
    return QualityRecord(first-0.5*pair, errors.mean(-1).min(1).values, errors[:,:,-1].min(1).values)
