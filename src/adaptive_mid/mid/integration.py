import torch

def integrate_velocity(velocity: torch.Tensor, anchor: torch.Tensor, dt: float = 0.4) -> torch.Tensor:
    if velocity.ndim != 4 or velocity.shape[-1] != 2 or anchor.shape != (velocity.shape[0], 2):
        raise ValueError("velocity [B,K,H,2], anchor [B,2] required")
    return anchor[:, None, None, :] + torch.cumsum(velocity, dim=2) * dt
