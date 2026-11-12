import torch
from torch import nn

class FeatureScaler:
    def fit(self, x: torch.Tensor):
        if not torch.isfinite(x).all(): raise ValueError("Nonfinite train features")
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-6)
        return self
    def transform(self, x):
        if not torch.isfinite(x).all(): raise ValueError("Nonfinite features")
        return (x-self.mean.to(x.device))/self.std.to(x.device)

class LossController(nn.Module):
    def __init__(self, features=7, actions=6, hidden=64):
        super().__init__()
        self.embedding=nn.Embedding(actions,8)
        self.net=nn.Sequential(nn.Linear(features+8,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,x,action_id):
        return self.net(torch.cat([x,self.embedding(action_id)],dim=-1)).squeeze(-1)

class Classifier(nn.Module):
    def __init__(self,features=7,actions=6,hidden=64):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,actions))
    def forward(self,x): return self.net(x)
