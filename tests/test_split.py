from pathlib import Path
from adaptive_mid.data.splits import build_split_manifest, recording_key

def test_group_split_before_windows(tmp_path):
    root=tmp_path/'eth'
    for section,name in [('train','biwi_hotel_train.txt'),('val','biwi_hotel_val.txt'),('train','crowds_zara01_train.txt'),('val','crowds_zara01_val.txt'),('test','biwi_eth.txt')]:
        p=root/section/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('0\t1\t0\t0\n')
    manifest=build_split_manifest(tmp_path,'eth')
    groups=manifest['groups']
    assert groups['biwi_eth']['split']=='test'
    assert len(groups['biwi_hotel']['files'])==2
    assert {g['split'] for g in groups.values()}=={'train','validation','test'}
    assert recording_key('biwi_hotel_train.txt')==recording_key('biwi_hotel_val.txt')
