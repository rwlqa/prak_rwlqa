"""Group split by underlying recording name; no overlapping windows cross splits."""
from pathlib import Path
import hashlib
from adaptive_mid.provenance import sha256

def recording_key(path):
    name=Path(path).stem
    for suffix in ('_train','_val','_test'):
        if name.endswith(suffix): name=name[:-len(suffix)]
    return name

def build_split_manifest(raw_root,fold):
    root=Path(raw_root)/fold
    files=sorted(root.glob('*/*.txt'))
    groups={}
    for path in files:
        key=recording_key(path)
        groups.setdefault(key,[]).append(path)
    heldout={'eth':'biwi_eth','hotel':'biwi_hotel','univ':'students001','zara1':'crowds_zara01','zara2':'crowds_zara02'}[fold]
    if heldout not in groups: raise ValueError('Held-out recording absent')
    remain=sorted(k for k in groups if k!=heldout)
    if len(remain)<2: raise ValueError('Need disjoint validation and training recordings')
    val=remain[-1]
    return {'fold':fold,'rule':'whole recording, before windows','groups':{
      key:{'split':'test' if key==heldout else 'validation' if key==val else 'train',
           'files':[{'path':str(p),'sha256':sha256(p)} for p in paths]} for key,paths in groups.items()}}
