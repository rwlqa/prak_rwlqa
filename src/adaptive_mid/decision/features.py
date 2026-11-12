import torch

def causal_features(old_history: torch.Tensor, new_history: torch.Tensor, old_z: torch.Tensor,
                    new_z: torch.Tensor, current_x: torch.Tensor, level: int) -> torch.Tensor:
    if old_history.shape[-2:] != (8,2) or new_history.shape[-2:] != (8,2):
        raise ValueError("Eight visible positions required")
    v0 = (old_history[:,-1]-old_history[:,-2])/0.4
    v1 = (new_history[:,-1]-new_history[:,-2])/0.4
    innovation = (new_history[:,-1]-(old_history[:,-1]+v0*0.4)).norm(dim=-1)
    turn = torch.atan2(v0[:,0]*v1[:,1]-v0[:,1]*v1[:,0], (v0*v1).sum(-1))
    xflat = current_x.flatten(1)
    return torch.stack([torch.full_like(innovation,level/100),innovation,(v1-v0).norm(dim=-1),turn.abs(),
                        xflat.norm(dim=-1)/xflat.shape[-1]**0.5,xflat.std(dim=-1),
                        (new_z-old_z).norm(dim=-1)],dim=-1)
