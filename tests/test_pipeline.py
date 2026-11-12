"""CPU execution test; deliberately makes no scientific claim about MID."""
import numpy as np
import torch
from adaptive_mid.contracts import CaseId
from adaptive_mid.data.raw_tracks import Window
from adaptive_mid.data.causal_context import history_at
from adaptive_mid.mid.sampler import DDIMSampler
from adaptive_mid.experiment.pipeline import ExperimentRunner
from adaptive_mid.provenance import ArtifactStore

class TinyAdapter:
    def __init__(self):
        self.model=torch.nn.Linear(1,1)
        self.var_sched=type('S',(),{})()
        self.var_sched.num_steps=100
        self.var_sched.betas=torch.cat((torch.zeros(1),torch.linspace(1e-4,.05,100)))
        self.var_sched.alpha_bars=torch.cumprod(1-self.var_sched.betas,0)
        self.checkpoint_sha256='synthetic-only'
    def encode(self,batch): return batch.mean(1)
    def predict_noise(self,x,level,context): return torch.zeros_like(x)
class TinyBuilder:
    def build(self,case,cutoff):
        return torch.as_tensor(history_at(case,cutoff)[None],dtype=torch.float32)

def tiny_case(split,shift):
    p=np.stack((np.arange(20,dtype=float)*.4+shift,np.zeros(20)),axis=-1)
    return Window(CaseId('eth',split,split,'1',7),p[:8],p[8],p[9:],{})

def test_cpu_pipeline(tmp_path):
    adapter=TinyAdapter(); store=ArtifactStore(tmp_path,{'code':'synthetic','test':True})
    runner=ExperimentRunner(DDIMSampler(adapter),adapter,TinyBuilder(),tmp_path,store.manifest_hash,store=store)
    train=[tiny_case('train',0.)]; val=[tiny_case('validation',1.)]; test=[tiny_case('test',2.)]
    b1=runner.run_b1(val); assert b1['gate']=='PASS'
    b2=runner.run_b2(val,(1,2)); assert b2['denominator']>0
    train_rows=runner.build_labels(train,(1,2)); val_rows=runner.sweep(val,(1,2),'validation',runner.config.checkpoints,'val')
    assert all(r['split']=='train' for r in train_rows)
    assert all(r['split']=='validation' for r in val_rows)
    runner.fit(train_rows,val_rows,epochs=2)
    spec=runner.calibrate(val_rows)
    b3=runner.run_b3(test,(1,),spec)
    b4=runner.run_b4(b3['rows'],spec)
    assert b3['denominator']>0 and b4['denominator']==b3['denominator']
    assert store.completed('B1-validity.json')
    assert len(store.attempts())>0
    resumed=ArtifactStore(tmp_path,{'test':True,'code':'synthetic'})
    assert resumed.read_shard('B1-validity.json')['gate']=='PASS'
