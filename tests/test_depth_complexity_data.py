import importlib

import numpy as np
import pytest


def module(name):
    try:
        return importlib.import_module('experiments.depth_complexity.' + name)
    except ModuleNotFoundError:
        pytest.fail('depth complexity implementation is missing')


@pytest.mark.parametrize('group,nu,sd,ed', [('S0',2,16,5),('S1',3,18,5),('S2',3,18,5),('S3',3,27,8),('S4',3,28,9)])
def test_environment_shapes_and_exact_replay(group,nu,sd,ed):
    env=module('environment').ComplexityEnv(group)
    env.reset(37,'contact')
    assert env.model.nu == nu
    assert env.observation().shape == (sd,)
    initial=env.save(); start=env.world()
    rng=np.random.default_rng(41)
    actions=rng.uniform(-.2,.2,(10,nu))
    first=np.stack([env.step(a)['state'] for a in actions])
    assert np.isfinite(first).all()
    assert env.effect(start,env.world()).shape == (ed,)
    env.restore(initial)
    second=np.stack([env.step(a)['state'] for a in actions])
    np.testing.assert_allclose(first,second,atol=1e-10,rtol=0)


def test_spatial_has_real_vertical_and_free_object_motion():
    env=module('environment').ComplexityEnv('S4'); env.reset(19,'free')
    before=env.world()['eef'].copy()
    for _ in range(5): env.step(np.array([0.,-.25,.2]))
    assert abs(env.world()['eef'][2]-before[2]) > 1e-3
    assert env.model.jnt_type[env.model.joint('object_free').id] == 0
    env.data.qvel[env.object_dofs[0][0]+2]=.1
    before=env.world()['positions'][0,2]
    env.step(np.zeros(3))
    assert abs(env.world()['positions'][0,2]-before) > 1e-5


def test_spatial_links_stay_above_table_during_collected_controls():
    env=module('environment').ComplexityEnv('S4')
    for seed in (19,37,123):
        env.reset(seed,'contact')
        for _ in range(10):
            for name in ('link1','link2','link3'):
                geom=env.model.geom(name).id
                axis=env.data.geom_xmat[geom].reshape(3,3)[:,2]
                lowest=env.data.geom_xpos[geom,2]-abs(axis[2])*env.model.geom_size[geom,1]-env.model.geom_size[geom,0]
                assert lowest>=-1e-3, (name,lowest)
            result=env.step(np.zeros(3))
            assert result['valid']


def test_reset_and_control_randomness_use_independent_streams():
    data=module('data')
    reset_seed,control=data.episode_streams(37)
    repeated,repeated_control=data.episode_streams(37)
    assert reset_seed==repeated
    values=control.random(128)
    np.testing.assert_array_equal(values,repeated_control.random(128))
    reset_values=np.random.default_rng(reset_seed).random(128)
    assert abs(np.corrcoef(reset_values,values)[0,1])<.2


@pytest.mark.parametrize('group',['S2','S3','S4'])
def test_collection_balances_independent_windows_and_replays(tmp_path,group):
    data=module('data'); root=tmp_path/group
    manifest=data.collect_dataset(group,root,counts={'train':8,'validation':4,'test':4},seed=123)
    arrays,loaded=data.load_dataset(root)
    assert loaded['replay_max_error'] <= 1e-9
    ids=[]
    for split,n in [('train',8),('validation',4),('test',4)]:
        a=arrays[split]; ids.extend(a['episode_ids'].tolist())
        assert len(a['actions'])==n
        assert sum(a['strata']==0)==n//2
        assert sum(a['strata']>0)==n//2
        assert (a['motion'][a['strata']>0].max(axis=1)>=.001).all()
        if group=='S3':
            assert sum(a['strata']==2)==n//4
            assert a['pair_contact'][a['strata']==2].all()
            assert (a['motion'][a['strata']==2]>=.001).all()
    assert len(ids)==len(set(ids))
    assert manifest['group']==group
    with pytest.raises(FileExistsError): data.collect_dataset(group,root)
    with (root/'train.npz').open('ab') as f: f.write(b'corrupt')
    with pytest.raises(ValueError,match='hash'): data.load_dataset(root)
