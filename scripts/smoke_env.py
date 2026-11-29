import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import yaml
from gymnasium.utils.env_checker import check_env
from physical_prior.env import PlanarPushEnv

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the configured 3R scene before collection')
    parser.add_argument('--config', type=Path, default=Path('configs/collection.yaml'))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    env = PlanarPushEnv(cfg['environment'])
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=cfg['seed'])
    assert obs.shape == (18,)
    snapshot = env.save_state()
    a = np.array([.2, -.1, .1], np.float32)
    first = env.step(a)[0]
    env.restore_state(snapshot)
    np.testing.assert_allclose(env.step(a)[0], first, atol=1e-6, rtol=0)
    print(json.dumps({'passed': True, 'action_dim': 3, 'observation_dim': 18,
                      'metadata': env.metadata_for_episode()}, indent=2))
