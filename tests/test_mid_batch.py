import numpy as np
import torch
from adaptive_mid.contracts import CaseId
from adaptive_mid.data.raw_tracks import Window
from adaptive_mid.data.mid_batch import CausalContextBuilder

class Env:
    class NodeType:
        PEDESTRIAN='PEDESTRIAN'
    attention_radius={('PEDESTRIAN','PEDESTRIAN'):3.}
    def get_standardize_params(self,state,node_type):
        return np.zeros(6),np.array([1,1,2,2,1,1],dtype=float)
    def standardize(self,array,state,node_type,mean=None,std=None):
        return (array-mean)/std

HP={'state':{'PEDESTRIAN':{'position':['x','y'],'velocity':['x','y'],'acceleration':['x','y']}},
    'incl_robot_node':False,'use_map_encoding':False,'edge_addition_filter':[.25,.5,.75,1.]}

def make_window():
    pos=np.stack([np.arange(20,dtype=float),np.zeros(20)],axis=1)
    history=pos[:8].copy(); observation=pos[8].copy(); truth=pos[9:20].copy()
    other=np.column_stack([np.arange(20),np.full(20,2),pos[:,0]+1,pos[:,1]])
    return Window(CaseId('eth','file','scene','1',7),history,observation,truth,{2:other})

def test_batch_causal_to_all_future_mutations():
    w=make_window(); b=CausalContextBuilder(Env(),HP)
    old=b.build(w,0); new=b.build(w,1)
    assert len(old)==9 and old[1].shape==(1,8,6)
    assert old[3][0,-1,0]==0
    assert new[1][0,-1,0]==8
    assert new[5][('PEDESTRIAN','PEDESTRIAN')][0][0].shape==(8,6)
    old_flat=torch.cat([old[1].flatten(),old[3].flatten(),old[5][('PEDESTRIAN','PEDESTRIAN')][0][0].flatten()])
    new_flat=torch.cat([new[1].flatten(),new[3].flatten(),new[5][('PEDESTRIAN','PEDESTRIAN')][0][0].flatten()])
    w.truth[:]=1e6
    w.visible_agents[2][w.visible_agents[2][:,0]>8,2:]=1e6
    old2=b.build(w,0); new2=b.build(w,1)
    assert torch.equal(old_flat,torch.cat([old2[1].flatten(),old2[3].flatten(),old2[5][('PEDESTRIAN','PEDESTRIAN')][0][0].flatten()]))
    assert torch.equal(new_flat,torch.cat([new2[1].flatten(),new2[3].flatten(),new2[5][('PEDESTRIAN','PEDESTRIAN')][0][0].flatten()]))

def test_translation_invariance_of_encoder_inputs():
    w=make_window(); b=CausalContextBuilder(Env(),HP)
    before=b.build(w,1)
    shift=np.array([31.5,-19.25])
    w.history[:]+=shift;w.observation[:]+=shift
    for rows in w.visible_agents.values(): rows[:,2:4]+=shift
    after=b.build(w,1)
    assert torch.allclose(before[3],after[3],atol=1e-6)
    edge=('PEDESTRIAN','PEDESTRIAN')
    assert torch.allclose(before[5][edge][0][0],after[5][edge][0][0],atol=1e-6)
    assert torch.equal(before[6][edge][0],after[6][edge][0])
    assert torch.allclose(after[1][0,-1,:2]-before[1][0,-1,:2],torch.tensor(shift,dtype=torch.float32))

def test_causal_edge_filter_matches_mid_endpoint():
    w=make_window(); b=CausalContextBuilder(Env(),HP)
    target=np.concatenate([w.history[1:],w.observation[None]])
    state=__import__('adaptive_mid.data.causal_context',fromlist=['causal_state']).causal_state(target)
    rows=w.visible_agents[2]
    assert b._edge_scaling(state,rows,8)==1.0
    one=rows.copy();one[one[:,0]<8,2]+=100
    assert b._edge_scaling(state,one,8)==.25
    absent=rows.copy();absent[absent[:,0]==8,2]+=100
    assert b._edge_scaling(state,absent,8)==0.0
