"""Frozen B1–B4 experiment execution. Test truth is used only for scoring."""
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import random
import torch
from adaptive_mid.contracts import SamplingConfig
from adaptive_mid.data.causal_context import history_at
from adaptive_mid.decision.actions import ActionRegistry, ORDER, execute_action
from adaptive_mid.decision.features import causal_features
from adaptive_mid.decision.policy import select_action
from adaptive_mid.decision.controller import FeatureScaler, LossController, Classifier
from adaptive_mid.experiment.quality import quality
from adaptive_mid.experiment.latency import LatencyProfiler
from adaptive_mid.experiment.trainer import ControllerTrainer
from adaptive_mid.provenance import atomic_json, sha256

SCHEMA=1

def _seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'little')%(2**63)

def _case_id(case):
    return '|'.join(map(str,(case.case_id.fold,case.case_id.source_file,case.case_id.scene_id,
                             case.case_id.agent_id,case.case_id.origin_frame)))

def _tensor(x,device): return torch.as_tensor(x,dtype=torch.float32,device=device)

def _sync(device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize(device)

def _same_nested(left,right):
    if isinstance(left,torch.Tensor) and isinstance(right,torch.Tensor):
        return left.shape==right.shape and torch.equal(left,right)
    if isinstance(left,(tuple,list)) and isinstance(right,type(left)):
        return len(left)==len(right) and all(_same_nested(a,b) for a,b in zip(left,right))
    if isinstance(left,dict) and isinstance(right,dict):
        return left.keys()==right.keys() and all(_same_nested(left[k],right[k]) for k in left)
    return left==right

class ExperimentRunner:
    def __init__(self,sampler,adapter,context_builder,output_dir,manifest_hash,config=SamplingConfig(),store=None):
        self.sampler=sampler; self.adapter=adapter; self.builder=context_builder
        self.output=Path(output_dir); self.output.mkdir(parents=True,exist_ok=True)
        self.manifest_hash=manifest_hash; self.config=config; self.store=store
        self.device=next(adapter.model.parameters()).device if hasattr(adapter,'model') else torch.device('cpu')
        self.profiler=LatencyProfiler(self.device)
        self.registry=ActionRegistry()

    def _write(self,name,payload):
        payload={'schema_version':SCHEMA,'manifest_hash':self.manifest_hash,**payload}
        if self.store: self.store.write_shard(name,payload)
        atomic_json(self.output/name,payload)
        return payload

    def _log(self,record):
        if self.store: self.store.append_attempt(record)
        else:
            path=self.output/'attempts.jsonl'
            with path.open('a') as f: f.write(json.dumps(record,sort_keys=True)+'\n')

    def _encode(self,case,cutoff):
        batch=self.builder.build(case,cutoff)
        with torch.inference_mode(): return self.adapter.encode(batch)

    def _initial(self,case,seed,checkpoint):
        old_z=self._encode(case,0)
        old_history=_tensor(history_at(case,0)[None],self.device)
        gen=torch.Generator(device=self.device).manual_seed(_seed(_case_id(case),seed,'initial'))
        x=torch.randn((1,self.config.k,12,2),device=self.device,generator=gen)
        schedule=self.config.initial_schedule
        trace,timing=self.profiler.measure(lambda:self.sampler.run_prefix(old_z,schedule,x,checkpoint,
                                    frozenset(schedule[1:checkpoint+1])))
        return old_z,old_history,trace,timing

    def _context(self,case,old_z,old_history,trace,checkpoint):
        new_z=self._encode(case,1)
        new_history=_tensor(history_at(case,1)[None],self.device)
        features=causal_features(old_history,new_history,old_z,new_z,trace.at_nfe(checkpoint).x,
                                 trace.schedule[checkpoint])
        anchor=new_history[:,-1]
        return new_z,features,anchor

    def _action(self,case,seed,checkpoint,action,old_z,old_history,trace,pre_timing):
        def full_call():
            new_z,features,anchor=self._context(case,old_z,old_history,trace,checkpoint)
            if not torch.isfinite(features).all(): raise ValueError('nonfinite causal features')
            gen=torch.Generator(device=self.device).manual_seed(_seed(_case_id(case),seed,'fresh'))
            result=execute_action(action,trace,new_z,anchor,self.sampler,gen)
            return result,features
        (result,features),timing=self.profiler.measure(full_call)
        score=quality(result.positions,_tensor(case.truth[None],self.device))
        return {'case_id':_case_id(case),'group':case.case_id.source_file,'split':None,'seed':seed,
                'checkpoint':checkpoint,'action':action.name,'status':'ok','quality':float(score.energy.item()),
                'min_ade':float(score.min_ade.item()),'min_fde':float(score.min_fde.item()),
                'latency_ms':timing.milliseconds,'pre_update_ms':pre_timing.milliseconds,
                'pre_update_nfe':trace.nfe,'nfe':result.nfe,'source_level':result.source_level,
                'features':features[0].detach().cpu().tolist(),'peak_vram_bytes':timing.peak_vram_bytes}

    def sweep(self,cases,seeds,split,checkpoints=(6,),shard_prefix='sweep'):
        if split not in ('train','validation','test'): raise ValueError('Invalid split')
        rows=[]
        for case in cases:
            for checkpoint in checkpoints:
                for repeat,seed in enumerate(seeds):
                    name=f'{shard_prefix}-{split}-{hashlib.sha256((_case_id(case)+str(seed)+str(checkpoint)).encode()).hexdigest()[:20]}.json'
                    if self.store and self.store.completed(name):
                        saved=self.store.read_shard(name)
                        if saved['manifest_hash']!=self.manifest_hash: raise ValueError('Incompatible shard')
                        rows.extend(saved['rows']); continue
                    case_rows=[]
                    try:
                        old_z,old_history,trace,pre_timing=self._initial(case,seed,checkpoint)
                        actions=self.registry.available(trace,checkpoint)
                        for action in actions:
                            try:
                                row=self._action(case,seed,checkpoint,action,old_z,old_history,trace,pre_timing)
                                row['split']=split; row['repeat']=repeat
                                case_rows.append(row); self._log(row)
                            except (RuntimeError,ValueError) as exc:
                                row={'case_id':_case_id(case),'group':case.case_id.source_file,'split':split,
                                     'seed':seed,'repeat':repeat,'checkpoint':checkpoint,'action':action.name,'status':'error',
                                     'reason':repr(exc)}
                                case_rows.append(row); self._log(row)
                    except (RuntimeError,ValueError) as exc:
                        row={'case_id':_case_id(case),'group':case.case_id.source_file,'split':split,
                             'seed':seed,'repeat':repeat,'checkpoint':checkpoint,'action':'initial','status':'error','reason':repr(exc)}
                        case_rows.append(row); self._log(row)
                    ref=next((r for r in case_rows if r['action']=='fresh_10' and r['status']=='ok'),None)
                    if ref:
                        for row in case_rows:
                            if row['status']=='ok': row['delta']=row['quality']-ref['quality']
                    self._write(name,{'split':split,'rows':case_rows})
                    rows.extend(case_rows)
        return rows

    def run_b1(self,cases,seed=0):
        cases=list(cases)[:2]
        causal=[]
        for case in cases:
            mutated=copy.deepcopy(case)
            mutated.truth[:]=mutated.truth+1e4
            for rows in mutated.visible_agents.values():
                rows[rows[:,0]>case.case_id.origin_frame+1,2:]+=1e4
            for cutoff in (0,1):
                batch_a=self.builder.build(case,cutoff)
                batch_b=self.builder.build(mutated,cutoff)
                same=_same_nested(batch_a,batch_b)
                if same:
                    same=torch.equal(self.adapter.encode(batch_a),self.adapter.encode(batch_b))
                causal.append(same)
        rows=self.sweep(cases,(seed,),'validation',(6,),'B1')
        successes=[r for r in rows if r['status']=='ok']
        required={'continue','rollback_2','rollback_4','fresh_2','fresh_5','fresh_10'}
        covered={r['action'] for r in successes}
        checkpoint_hash=getattr(self.adapter,'checkpoint_sha256',None)
        gate=required<=covered and all(causal) and bool(checkpoint_hash) and all(math.isfinite(r['quality']) for r in successes)
        return self._write('B1-validity.json',{'gate':'PASS' if gate else 'FAIL','denominator':len(rows),
                                              'causal_mutation_passed':all(causal),'checkpoint_sha256':checkpoint_hash,
                                              'successes':len(successes),'rows':rows})

    def run_b2(self,cases,seeds=(1,2,3)):
        rows=self.sweep(cases,seeds,'validation',(6,),'B2')
        ok=[r for r in rows if r['status']=='ok']
        by_key={}
        for r in ok: by_key.setdefault((r['case_id'],r['seed'],r['checkpoint']),[]).append(r)
        oracle=[]
        for key,items in by_key.items():
            ref=next((r for r in items if r['action']=='fresh_10'),None)
            if ref:
                acceptable=[r for r in items if r['quality']-ref['quality']<=.05*ref['quality']]
                if acceptable: oracle.append(min(acceptable,key=lambda r:(r['latency_ms'],ORDER.index(r['action'])))['action'])
        means={a:{'quality':statistics.mean(r['quality'] for r in ok if r['action']==a),
                  'latency_ms':statistics.mean(r['latency_ms'] for r in ok if r['action']==a)}
               for a in ORDER if any(r['action']==a for r in ok)}
        fresh_fast=('fresh_2' in means and 'fresh_10' in means and
                    means['fresh_2']['latency_ms'] < means['fresh_10']['latency_ms'])
        gate=len(set(oracle))>1 and fresh_fast
        if ok:
            from adaptive_mid.experiment.plots import frontier
            frontier(ok,self.output/'B2-frontier.png')
        return self._write('B2-pilot.json',{'gate':'PASS' if gate else 'FAIL','denominator':len(rows),
                                          'successes':len(ok),'fresh2_faster':fresh_fast,
                                          'oracle_actions':oracle,'means':means,'rows':rows})

    def build_labels(self,cases,seeds=(1,2,3),split='train'):
        if split!='train': raise ValueError('Labels are train-only')
        return self.sweep(cases,seeds,split,self.config.checkpoints,'labels')

    def fit(self,train_rows,val_rows,epochs=50,resume=False):
        if any(r['split']!='train' for r in train_rows): raise ValueError('Training labels must be train-only')
        if any(r['split']!='validation' for r in val_rows): raise ValueError('Calibration must be validation-only')
        reference=[r['quality'] for r in val_rows if r['status']=='ok' and r['action']=='fresh_10']
        if not reference: raise ValueError('Missing validation fresh10')
        epsilon=.05*statistics.mean(reference)
        trainer=ControllerTrainer(self.device)
        models=trainer.fit(train_rows,val_rows,epsilon,self.output/'controller.pt',self.manifest_hash,
                           epochs=epochs,resume=resume)
        return {'epsilon':epsilon,'checkpoint':str(self.output/'controller-best.pt'),'models':models}

    def calibrate(self,val_rows,epsilon=None):
        if any(r['split']!='validation' for r in val_rows): raise ValueError('Validation rows only')
        ref=[r['quality'] for r in val_rows if r['status']=='ok' and r['action']=='fresh_10']
        if not ref: raise ValueError('Missing validation reference')
        epsilon=.05*statistics.mean(ref) if epsilon is None else epsilon
        cost={a:statistics.mean(r['latency_ms'] for r in val_rows if r['status']=='ok' and r['action']==a)
              for a in ORDER if any(r['status']=='ok' and r['action']==a for r in val_rows)}
        ckpt=torch.load(self.output/'controller-best.pt',map_location=self.device,weights_only=False)
        if ckpt['manifest_hash']!=self.manifest_hash or ckpt['epsilon']!=epsilon: raise ValueError('Controller/spec mismatch')
        model=LossController().to(self.device).eval(); model.load_state_dict(ckpt['loss_model'])
        scaler=FeatureScaler(); scaler.mean=ckpt['scaler_mean']; scaler.std=ckpt['scaler_std']
        available=[r for r in val_rows if r['status']=='ok']
        predictions=[]
        with torch.inference_mode():
            for r in available:
                x=scaler.transform(_tensor([r['features']],self.device))
                pred=float(model(x,torch.tensor([ORDER.index(r['action'])],device=self.device)).item())
                predictions.append((r,pred))
        # Pick the largest conservative margin with mean delta at most epsilon on validation.
        margins=[2*epsilon,epsilon,epsilon*.5,epsilon*.25,0.,-epsilon]
        chosen=2*epsilon
        by_key={}
        for r,pred in predictions: by_key.setdefault((r['case_id'],r['seed'],r['checkpoint']),[]).append((r,pred))
        for margin in margins:
            realized=[]
            for items in by_key.values():
                specs=[type('S',(),{'name':r['action']})() for r,_ in items]
                p={r['action']:v for r,v in items}
                decision=select_action(specs,p,cost,epsilon,margin)
                selected=next(r for r,_ in items if r['action']==decision.name)
                realized.append(selected['delta'])
            if realized and statistics.mean(realized)<=epsilon:
                chosen=margin; break
        spec={'schema_version':SCHEMA,'manifest_hash':self.manifest_hash,'epsilon':epsilon,'margin':chosen,
              'cost_ms':cost,'action_order':ORDER,'checkpoint_sha256':sha256(self.output/'controller-best.pt'),
              'stress_innovation_threshold':float(torch.quantile(_tensor([r['features'][1] for r in available],self.device),.9).item()),
              'stress_turn_threshold':float(torch.quantile(_tensor([r['features'][3] for r in available],self.device),.9).item())}
        return self._write('frozen-evaluation-spec.json',spec)

    def _models_from_spec(self,spec):
        path=self.output/'controller-best.pt'
        if sha256(path)!=spec['checkpoint_sha256'] or spec['manifest_hash']!=self.manifest_hash:
            raise ValueError('Frozen controller mismatch')
        ckpt=torch.load(path,map_location=self.device,weights_only=False)
        model=LossController().to(self.device).eval(); model.load_state_dict(ckpt['loss_model'])
        classifier=Classifier().to(self.device).eval(); classifier.load_state_dict(ckpt['classifier'])
        scaler=FeatureScaler(); scaler.mean=ckpt['scaler_mean']; scaler.std=ckpt['scaler_std']
        return model,classifier,scaler

    def run_b3(self,cases,seeds,spec):
        if spec['manifest_hash']!=self.manifest_hash: raise ValueError('Frozen spec mismatch')
        model,classifier,scaler=self._models_from_spec(spec)
        rows=[]
        methods=('loss_controller','classifier',*ORDER)
        for case in cases:
            for checkpoint in self.config.checkpoints:
                for repeat,seed in enumerate(seeds):
                    try:
                        old_z,old_history,trace,pre_timing=self._initial(case,seed,checkpoint)
                        available=self.registry.available(trace,checkpoint)
                    except (RuntimeError,ValueError) as exc:
                        for method in methods:
                            row={'case_id':_case_id(case),'group':case.case_id.source_file,'split':'test',
                                 'seed':seed,'repeat':repeat,'checkpoint':checkpoint,'method':method,'status':'error',
                                 'reason':'initial: '+repr(exc)}
                            rows.append(row); self._log(row)
                        continue
                    for method in methods:
                        def full_call():
                            new_z,features,anchor=self._context(case,old_z,old_history,trace,checkpoint)
                            finite=bool(torch.isfinite(features).all())
                            x=scaler.transform(features) if finite else None
                            if method=='loss_controller':
                                try:
                                    if not finite: raise ValueError('Nonfinite features')
                                    with torch.inference_mode():
                                        preds={a.name:float(model(x,torch.tensor([ORDER.index(a.name)],device=self.device)).item()) for a in available}
                                    if not all(math.isfinite(v) for v in preds.values()): raise ValueError('Nonfinite controller prediction')
                                    action=select_action(available,preds,spec['cost_ms'],spec['epsilon'],spec['margin'])
                                except (RuntimeError,ValueError):
                                    action=next(a for a in available if a.name=='fresh_10')
                            elif method=='classifier':
                                try:
                                    if not finite: raise ValueError('Nonfinite features')
                                    with torch.inference_mode(): logits=classifier(x)[0]
                                    if not torch.isfinite(logits).all(): raise ValueError('Nonfinite classifier logits')
                                    ranked=sorted(available,key=lambda a:float(logits[ORDER.index(a.name)]),reverse=True)
                                    action=ranked[0]
                                except (RuntimeError,ValueError):
                                    action=next(a for a in available if a.name=='fresh_10')
                            else:
                                action=next((a for a in available if a.name==method),None)
                                if action is None: return None,features,None
                            gen=torch.Generator(device=self.device).manual_seed(_seed(_case_id(case),seed,'fresh'))
                            result=execute_action(action,trace,new_z,anchor,self.sampler,gen)
                            return result,features,action
                        try:
                            (result,features,action),timing=self.profiler.measure(full_call)
                            if result is None:
                                row={'status':'skip','reason':'action unavailable'}
                            else:
                                q=quality(result.positions,_tensor(case.truth[None],self.device))
                                row={'status':'ok','action':action.name,'quality':float(q.energy.item()),
                                     'min_ade':float(q.min_ade.item()),'min_fde':float(q.min_fde.item()),
                                     'latency_ms':timing.milliseconds,'pre_update_ms':pre_timing.milliseconds,
                                     'pre_update_nfe':checkpoint,'nfe':result.nfe,'source_level':result.source_level,
                                     'features':features[0].detach().cpu().tolist() if torch.isfinite(features).all() else None,
                                     'peak_vram_bytes':timing.peak_vram_bytes,
                                     'fallback':method=='loss_controller' and action.name=='fresh_10'}
                        except (RuntimeError,ValueError) as exc:
                            row={'status':'error','reason':repr(exc)}
                        row.update(case_id=_case_id(case),group=case.case_id.source_file,split='test',seed=seed,repeat=repeat,
                                   checkpoint=checkpoint,method=method)
                        rows.append(row); self._log(row)
        ok=[r for r in rows if r['status']=='ok']
        if ok:
            from adaptive_mid.experiment.plots import frontier
            frontier(ok,self.output/'B3-frontier.png')
        return self._write('B3-main.json',{'denominator':len(rows),'successes':len(ok),'rows':rows,
                                            'summary':summarize_by_method(ok)})

    def run_b4(self,b3_rows,spec):
        if spec['manifest_hash']!=self.manifest_hash: raise ValueError('Frozen spec mismatch')
        ok=[r for r in b3_rows if r['status']=='ok']
        groups={'high_innovation':[r for r in ok if r['features'] is not None and r['features'][1]>=spec['stress_innovation_threshold']],
                'high_turn':[r for r in ok if r['features'] is not None and r['features'][3]>=spec['stress_turn_threshold']]}
        report={name:summarize_by_method(rows) for name,rows in groups.items()}
        report['all']=summarize_by_method(ok)
        report['failures']=len([r for r in b3_rows if r['status']=='error'])
        report['skips']=len([r for r in b3_rows if r['status']=='skip'])
        report['failure_reasons']={reason:sum(r.get('reason')==reason for r in b3_rows)
                                   for reason in sorted({r.get('reason','') for r in b3_rows if r['status']=='error'})}
        report['fallbacks']=len([r for r in ok if r.get('fallback')])
        return self._write('B4-stress.json',{'denominator':len(b3_rows),'groups':report})

def summarize_by_method(rows):
    out={}
    for method in sorted({r.get('method',r.get('action')) for r in rows}):
        subset=[r for r in rows if r.get('method',r.get('action'))==method]
        latency=sorted(r['latency_ms'] for r in subset)
        def quantile(p):
            if not latency:return None
            i=(len(latency)-1)*p; lo=int(i); hi=min(lo+1,len(latency)-1)
            return latency[lo]+(latency[hi]-latency[lo])*(i-lo)
        out[method]={'n':len(subset),'quality':statistics.mean(r['quality'] for r in subset),
                     'min_ade':statistics.mean(r['min_ade'] for r in subset),
                     'min_fde':statistics.mean(r['min_fde'] for r in subset),
                     'latency_ms':statistics.mean(latency),'p90_ms':quantile(.9),'p95_ms':quantile(.95),'p99_ms':quantile(.99)}
        grouped={}
        for r in subset: grouped.setdefault(r['group'],[]).append(r)
        groups=sorted(grouped)
        if len(groups)>=2:
            rng=random.Random(41729)
            for field in ('quality','min_ade','min_fde','latency_ms'):
                draws=[]
                for _ in range(1000):
                    sampled=[rng.choice(groups) for _ in groups]
                    vals=[r[field] for group in sampled for r in grouped[group]]
                    draws.append(statistics.mean(vals))
                draws.sort()
                out[method][field+'_cluster_ci95']=[draws[24],draws[974]]
        else:
            out[method]['cluster_ci95_status']='insufficient source groups'
    return out
