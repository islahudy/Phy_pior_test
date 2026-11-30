import importlib
import json
import numpy as np
import pytest


def mod():
    try:return importlib.import_module('experiments.depth_scaling.data')
    except ModuleNotFoundError:pytest.fail('scaling data implementation missing')


def small_config(group='S0'):
    return {'group':group,'sizes':[8,16,32],'validation_count':8,'test_count':8,'shard_size':8,'namespace':20261201}


@pytest.mark.parametrize('group',['S0','S3','S4'])
def test_nested_balanced_prefixes_and_independent_splits(tmp_path,group):
    d=mod();root=tmp_path/group;m=d.collect_group(small_config(group),root)
    one=d.load_split(root,'train',8);two=d.load_split(root,'train',16);full=d.load_split(root,'train',32)
    np.testing.assert_array_equal(one['inputs'],full['inputs'][:8])
    np.testing.assert_array_equal(two['actions'],full['actions'][:16])
    for a in (one,two,full):
        assert (a['strata']==0).sum()==len(a['strata'])//2
        if group=='S3':assert (a['strata']==2).sum()==len(a['strata'])//4
    val=d.load_split(root,'validation');test=d.load_test(root)
    assert not set(full['episode_ids'])&set(val['episode_ids'])
    assert not set(full['episode_ids'])&set(test['episode_ids'])
    assert not set(val['episode_ids'])&set(test['episode_ids'])
    assert m['replay_max_error']<=1e-9
    norms=d.normalizers(root)
    np.testing.assert_allclose(norms['input_mean'],one['inputs'].mean(0),atol=1e-7)
    np.testing.assert_allclose(norms['action_scale'],one['actions'].std((0,1)),rtol=1e-6)
    with pytest.raises(ValueError,match='test'):d.load_split(root,'test')
    with pytest.raises(FileExistsError):d.collect_group(small_config(group),root)
    shard=root/m['splits']['train']['shards'][0]['path']
    with shard.open('ab') as f:f.write(b'bad')
    with pytest.raises(ValueError,match='hash'):d.load_split(root,'train',8)


def test_episode_namespace_is_disjoint_from_previous_and_between_scenes():
    d=mod()
    ids=[d.episode_id(20261201,g,s,12345) for g in range(5) for s in range(3)]
    assert len(set(ids))==15
    assert min(ids)>20261130*10000000+3000000
    assert max(ids)<np.iinfo(np.int64).max
    with pytest.raises(ValueError):d.episode_id(20261201,0,0,2**30)
