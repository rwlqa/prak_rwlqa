import torch
from adaptive_mid.mid.sampler import DDIMSampler
from adaptive_mid.mid.integration import integrate_velocity
from adaptive_mid.decision.actions import ActionRegistry, execute_action, FRESH
from adaptive_mid.experiment.quality import quality
from adaptive_mid.decision.policy import select_action

class Schedule:
    num_steps=100
    betas=torch.cat([torch.zeros(1),torch.linspace(1e-4,.05,100)])
    alpha_bars=torch.cumprod(1-betas,0)
class Adapter:
    var_sched=Schedule()
    def predict_noise(self,x,level,context): return torch.zeros_like(x)

def test_ddim_and_actions():
    sampler=DDIMSampler(Adapter())
    ctx=torch.zeros(1,3)
    initial=torch.ones(1,20,12,2)
    trace=sampler.run(ctx,FRESH[10],initial,frozenset(FRESH[10]))
    assert trace.nfe==10
    actions=ActionRegistry().available(trace,6)
    assert [a.name for a in actions]==['continue','rollback_2','rollback_4','fresh_2','fresh_5','fresh_10']
    gen=torch.Generator().manual_seed(5)
    for a in actions:
        out=execute_action(a,trace,ctx,torch.tensor([[2.,3.]]),sampler,gen)
        assert out.positions.shape==(1,20,11,2)
        assert out.nfe==a.nfe
    assert torch.allclose(trace.states[0].x,initial / Schedule.alpha_bars[100].sqrt(),atol=1e-5)

def test_integration_and_quality():
    velocity=torch.ones(2,20,11,2)
    p=integrate_velocity(velocity,torch.zeros(2,2))
    assert torch.allclose(p[0,0,0],torch.tensor([.4,.4]))
    q=quality(torch.zeros(2,20,11,2),torch.zeros(2,11,2))
    assert torch.equal(q.energy,torch.zeros(2))
    assert torch.equal(q.min_ade,torch.zeros(2))

def test_policy_fallback():
    from adaptive_mid.contracts import ActionSpec
    actions=(ActionSpec('fresh_2',None,FRESH[2],2,'fresh'),ActionSpec('fresh_10',None,FRESH[10],10,'fresh'))
    assert select_action(actions,{'fresh_2':1.0,'fresh_10':0.0},{'fresh_2':1,'fresh_10':5},.1,0).name=='fresh_10'

def test_causal_mutation():
    import numpy as np
    from adaptive_mid.data.causal_context import causal_state, history_at, neighbor_graph
    from adaptive_mid.data.raw_tracks import Window
    from adaptive_mid.contracts import CaseId
    w=Window(CaseId('eth','source','scene','1',7),np.arange(16).reshape(8,2).astype(float),np.array([9.,9.]),np.zeros((11,2)),{2:np.array([[8,2,9.,9.],[9,2,100.,100.]])})
    state=causal_state(history_at(w,1))
    assert state.shape==(8,6)
    assert 2 in neighbor_graph(w,1)
    w.truth[:]=1000
    assert np.array_equal(state,causal_state(history_at(w,1)))

def test_integration_matches_mid_expression():
    velocity=torch.randn(2,20,11,2)
    anchor=torch.randn(2,2)
    expected=torch.cumsum(velocity,dim=2)*.4+anchor[:,None,None,:]
    assert torch.allclose(integrate_velocity(velocity,anchor),expected)
