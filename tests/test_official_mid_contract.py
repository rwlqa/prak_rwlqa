"""Real MID encoder classes, random weights; verifies batch wiring and dropout fix.

The ncls stub is safe here because Node interval-tree methods are never called.
A checkpoint is still required to test compatibility with trained MID weights.
"""
import collections
import collections.abc
import sys
import types
from pathlib import Path
import numpy as np
import torch
from adaptive_mid.data.mid_batch import CausalContextBuilder
from adaptive_mid.mid.adapter import MidAdapter
from adaptive_mid.mid.loader import _STANDARDIZATION
from test_mid_batch import make_window

def test_official_encoder_contract():
    collections.Sequence=collections.abc.Sequence
    if not hasattr(np,'float'): np.float=float
    if 'ncls' not in sys.modules:
        m=types.ModuleType('ncls');m.NCLS=object;sys.modules['ncls']=m
    root=Path(__file__).resolve().parents[2]/'MID'
    if not root.is_dir():
        # Installed package without adjacent official MID: integration test is unavailable.
        return
    sys.path.insert(0,str(root))
    from environment import Environment,Scene
    from utils.trajectron_hypers import get_traj_hypers
    from utils.model_registrar import ModelRegistrar
    from models.encoders.trajectron import Trajectron
    from models.autoencoder import AutoEncoder
    env=Environment(['PEDESTRIAN'],_STANDARDIZATION,scenes=[Scene(1,dt=.4)])
    env.attention_radius={(env.NodeType.PEDESTRIAN,env.NodeType.PEDESTRIAN):3.}
    hp=get_traj_hypers()
    for key in ('enc_rnn_dim_edge','enc_rnn_dim_edge_influence','enc_rnn_dim_history','enc_rnn_dim_future'):
        hp[key]=128
    reg=ModelRegistrar(str(root),'cpu')
    encoder=Trajectron(reg,hp,'cpu')
    encoder.set_environment(env)
    encoder.set_annealing_params()
    model=AutoEncoder(types.SimpleNamespace(diffnet='TransformerConcatLinear',encoder_dim=256,tf_layer=3),encoder)
    adapter=MidAdapter(model,env,hp)
    batch=CausalContextBuilder(env,hp).build(make_window(),1)
    z1=adapter.encode(batch);z2=adapter.encode(batch)
    assert z1.shape==(1,256)
    assert torch.isfinite(z1).all()
    assert torch.equal(z1,z2)
