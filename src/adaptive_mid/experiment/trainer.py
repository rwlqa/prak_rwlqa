"""Train-only feature scaling and restartable controller optimization."""
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from adaptive_mid.decision.controller import FeatureScaler, LossController, Classifier
from adaptive_mid.decision.actions import ORDER

class ControllerTrainer:
    def __init__(self, device='cpu', hidden=64, lr=1e-3):
        self.device=torch.device(device); self.hidden=hidden; self.lr=lr

    @staticmethod
    def labels(rows, epsilon, cost_table):
        by_case={}
        for r in rows:
            if r['status']=='ok': by_case.setdefault((r['case_id'],r['checkpoint']),{}).setdefault(r['action'],[]).append(r)
        targets={}
        for key,actions in by_case.items():
            if 'fresh_10' not in actions: continue
            acceptable=[a for a,rs in actions.items() if a in cost_table and
                        np.mean([r['delta'] for r in rs])<=epsilon]
            if acceptable:
                chosen=min(acceptable,key=lambda a:(cost_table[a],ORDER.index(a)))
                targets[key]=ORDER.index(chosen)
        return targets

    def fit(self, train_rows, val_rows, epsilon, path, manifest_hash, epochs=50, batch_size=256, resume=False, patience=10):
        train=[r for r in train_rows if r['status']=='ok' and r['action'] in ORDER and 'delta' in r]
        val=[r for r in val_rows if r['status']=='ok' and r['action'] in ORDER and 'delta' in r]
        if not train or not val: raise ValueError('Train and validation rows required')
        train_keys={(r['case_id'],r['seed'],r['checkpoint']) for r in train}
        val_keys={(r['case_id'],r['seed'],r['checkpoint']) for r in val}
        if train_keys & val_keys: raise ValueError('Train/validation leakage')
        scaler=FeatureScaler().fit(torch.tensor([r['features'] for r in train],dtype=torch.float32))
        loss_model=LossController(hidden=self.hidden).to(self.device)
        classifier=Classifier(hidden=self.hidden).to(self.device)
        optimizer=torch.optim.AdamW(list(loss_model.parameters())+list(classifier.parameters()),lr=self.lr)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',patience=5)
        cost_table={a:np.mean([r['latency_ms'] for r in val if r['action']==a]) for a in ORDER if any(r['action']==a for r in val)}
        train_labels=self.labels(train,epsilon,cost_table)
        train_means={}
        for r in train: train_means.setdefault((r['case_id'],r['checkpoint'],r['action']),[]).append(r['delta'])
        train_means={key:float(np.mean(values)) for key,values in train_means.items()}
        def tensors(rows):
            x=scaler.transform(torch.tensor([r['features'] for r in rows],dtype=torch.float32)).to(self.device)
            a=torch.tensor([ORDER.index(r['action']) for r in rows],dtype=torch.long,device=self.device)
            y=torch.tensor([train_means.get((r['case_id'],r['checkpoint'],r['action']),r['delta']) for r in rows],dtype=torch.float32,device=self.device)
            cls=torch.tensor([train_labels.get((r['case_id'],r['checkpoint']),-100) for r in rows],device=self.device)
            return x,a,y,cls
        tx,ta,ty,tc=tensors(train)
        vx,va,vy,_=tensors(val)
        path=Path(path); start=0; best=float('inf'); stale=0
        if resume and path.exists():
            ckpt=torch.load(path,map_location=self.device,weights_only=False)
            if ckpt['manifest_hash']!=manifest_hash or ckpt['epsilon']!=epsilon: raise ValueError('Incompatible controller checkpoint')
            loss_model.load_state_dict(ckpt['loss_model']); classifier.load_state_dict(ckpt['classifier'])
            optimizer.load_state_dict(ckpt['optimizer']); scheduler.load_state_dict(ckpt['scheduler'])
            random.setstate(ckpt['python_rng']); np.random.set_state(ckpt['numpy_rng']); torch.set_rng_state(ckpt['torch_rng'])
            if torch.cuda.is_available() and ckpt['cuda_rng'] is not None: torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
            start=ckpt['epoch']+1; best=ckpt['best']; stale=ckpt.get('stale',0)
        path.parent.mkdir(parents=True,exist_ok=True)
        for epoch in range(start,epochs):
            loss_model.train(); classifier.train()
            for indices in torch.randperm(len(tx),device=self.device).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                pred=loss_model(tx[indices],ta[indices]); logits=classifier(tx[indices])
                cls_mask=tc[indices]>=0
                loss=F.huber_loss(pred,ty[indices])
                if cls_mask.any(): loss=loss+F.cross_entropy(logits[cls_mask],tc[indices][cls_mask])
                loss.backward(); optimizer.step()
            loss_model.eval(); classifier.eval()
            with torch.inference_mode(): metric=F.huber_loss(loss_model(vx,va),vy).item()
            scheduler.step(metric)
            improved=metric<best-1e-8
            if improved: best=metric; stale=0
            else: stale+=1
            ckpt={'manifest_hash':manifest_hash,'epsilon':epsilon,'epoch':epoch,'best':best,'stale':stale,
                  'loss_model':loss_model.state_dict(),'classifier':classifier.state_dict(),
                  'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                  'scaler_mean':scaler.mean,'scaler_std':scaler.std,
                  'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                  'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            temp=path.with_suffix('.tmp')
            with temp.open('wb') as f:
                torch.save(ckpt,f); f.flush(); __import__('os').fsync(f.fileno())
            temp.replace(path)
            if improved:
                best_path=path.with_name('controller-best.pt')
                with best_path.with_suffix('.tmp').open('wb') as f:
                    torch.save(ckpt,f); f.flush(); __import__('os').fsync(f.fileno())
                best_path.with_suffix('.tmp').replace(best_path)
            if stale>=patience: break
        best_path=path.with_name('controller-best.pt')
        if best_path.exists():
            best_ckpt=torch.load(best_path,map_location=self.device,weights_only=False)
            if best_ckpt['manifest_hash']==manifest_hash:
                loss_model.load_state_dict(best_ckpt['loss_model']); classifier.load_state_dict(best_ckpt['classifier'])
        return loss_model,classifier,scaler
