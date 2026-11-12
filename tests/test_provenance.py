import json
import pytest
from adaptive_mid.provenance import ArtifactStore, sha256

def test_resume_and_hash_rejection(tmp_path):
    store=ArtifactStore(tmp_path/'run',{'code':'a','checkpoint':'b'})
    expected=store.write_shard('case1',{'quality':[1,2]})
    assert store.completed('case1')
    assert store.read_shard('case1')=={'quality':[1,2]}
    assert expected==sha256(tmp_path/'run/shards/case1.json')
    store.append_attempt({'case':'case1','status':'ok'})
    assert len(store.attempts())==1
    resumed=ArtifactStore(tmp_path/'run',{'checkpoint':'b','code':'a'})
    assert resumed.read_shard('case1')=={'quality':[1,2]}
    with pytest.raises(ValueError): ArtifactStore(tmp_path/'run',{'code':'different'})
    (tmp_path/'run/shards/case1.json').write_text('{}')
    with pytest.raises(ValueError): store.read_shard('case1')
