"""Load an official MID checkpoint; construct baseline environment from raw protocol."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from adaptive_mid.mid.adapter import MidAdapter
from adaptive_mid.provenance import sha256

_STANDARDIZATION = {'PEDESTRIAN': {
    'position': {axis:{'mean':0,'std':1} for axis in ('x','y')},
    'velocity': {axis:{'mean':0,'std':2} for axis in ('x','y')},
    'acceleration': {axis:{'mean':0,'std':1} for axis in ('x','y')},
}}

def load_mid(mid_root, checkpoint, device='cuda'):
    root=Path(mid_root).resolve()
    checkpoint=Path(checkpoint)
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    if not (root/'models'/'autoencoder.py').is_file(): raise FileNotFoundError(root/'models'/'autoencoder.py')
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    # Pinned MID source predates Python 3.10 / NumPy 1.24. The aliases are
    # required at import time; no numerical behavior is changed.
    import collections, collections.abc, numpy as np
    if not hasattr(collections, 'Sequence'):
        collections.Sequence = collections.abc.Sequence
    if not hasattr(np, 'float'):
        np.float = float
    from environment import Environment, Scene
    from utils.model_registrar import ModelRegistrar
    from utils.trajectron_hypers import get_traj_hypers
    from models.encoders.trajectron import Trajectron
    from models.autoencoder import AutoEncoder
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not isinstance(ckpt,dict) or not {'encoder','ddpm'} <= set(ckpt):
        raise ValueError('MID checkpoint needs encoder and ddpm')
    env=Environment(node_type_list=['PEDESTRIAN'], standardization=_STANDARDIZATION,
                    scenes=[Scene(timesteps=1,dt=.4,name='causal_context')])
    env.attention_radius={(env.NodeType.PEDESTRIAN,env.NodeType.PEDESTRIAN):3.0}
    hp=get_traj_hypers()
    for key in ('enc_rnn_dim_edge','enc_rnn_dim_edge_influence','enc_rnn_dim_history','enc_rnn_dim_future'):
        hp[key]=128
    registrar=ModelRegistrar(str(root),device)
    registrar.load_models(ckpt['encoder'])
    registrar.to(device)
    encoder=Trajectron(registrar,hp,device)
    encoder.set_environment(env)
    encoder.set_annealing_params()
    config=SimpleNamespace(diffnet='TransformerConcatLinear',encoder_dim=256,tf_layer=3)
    model=AutoEncoder(config,encoder).to(device)
    model.load_state_dict(ckpt['ddpm'],strict=True)
    adapter=MidAdapter(model,env,hp)
    adapter.checkpoint_sha256=sha256(checkpoint)
    return adapter
