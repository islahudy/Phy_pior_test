"""Viewer reads recorded transitions without changing source data."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from physical_prior.collection import collect_dataset


@pytest.fixture(scope="module")
def viewer():
    spec = importlib.util.spec_from_file_location("view_dataset", Path(__file__).parents[1] / "tools/view_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("viewer") / "dataset"
    collect_dataset("configs/collection.yaml", root, 400, require_clean=False)
    return root


def test_payload_alignment_and_observation(viewer, dataset):
    store = viewer.DatasetView(dataset)
    index = store.index()
    assert index["dataset"]["transition_count"] == 400
    entry = next(e for e in index["episodes"] if not e["no_contact"])
    payload = store.episode(entry["episode_id"])
    a = payload["arrays"]
    t = entry["num_steps"]
    assert len(a["timestamp"]) == t + 1
    assert len(a["action/command"]) == t
    obs = np.asarray(payload["observations"])
    assert obs.shape == (t + 1, 18)
    np.testing.assert_allclose(obs[:, :3], a["robot/joint_pos"])
    np.testing.assert_allclose(obs[:, 12], np.sin(np.asarray(a["world/object_yaw"])[:, 0]), atol=1e-7)
    np.testing.assert_allclose(obs[:, 17], a["contact/flag"])
    offsets = a["contact/events/offsets"]
    assert len(offsets) == t + 1
    assert offsets[-1] > 0
    assert offsets[-1] == len(a["contact/events/time"])
    for k in range(t):
        times = a["contact/events/time"][offsets[k]:offsets[k+1]]
        assert all(a["timestamp"][k] - 1e-9 <= v < a["timestamp"][k+1] for v in times)


def test_branch_export_is_self_contained_and_read_only(viewer, dataset, tmp_path):
    store = viewer.DatasetView(dataset)
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in dataset.rglob("*") if p.is_file()}
    branch = next(e for e in store.index()["episodes"] if e["is_branch"])
    payload = store.episode(branch["episode_id"])
    assert len(payload["related"]) == 4
    document = store.export_html(branch["episode_id"])
    marker = '<script id="embedded-data" type="application/json">'
    embedded = json.loads(document.split(marker)[1].split('</script>')[0])
    assert len(embedded["episodes"]) == 4
    branch_meta = payload['metadata']['branch']
    source = embedded['episodes'][branch_meta['source_episode']]
    np.testing.assert_array_equal(
        payload['arrays']['simulator/integration_state'][0],
        source['arrays']['simulator/integration_state'][branch_meta['source_step']],
    )
    assert branch["episode_id"] == embedded["initial_episode"]
    assert len(embedded["index"]["episodes"]) == 4
    with pytest.raises(ValueError, match="dataset"):
        store.write_export(branch["episode_id"], dataset / "manifest.json")
    output = tmp_path / "share.html"
    store.write_export(branch["episode_id"], output)
    with pytest.raises(FileExistsError):
        store.write_export(branch["episode_id"], output)
    assert before == {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in before}


def test_unknown_id_and_nonfinite_json(viewer, dataset):
    store = viewer.DatasetView(dataset)
    with pytest.raises(KeyError):
        store.episode("../../manifest.json")
    assert json.loads(viewer.json_text({"bad": np.array([np.nan, np.inf]), "text": "</script>"})) == {"bad": [None, None], "text": "</script>"}
    assert '</script>' not in viewer.json_text({"text": "</script>"})


def test_manifest_cannot_escape_root(viewer, tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"episodes": [{"episode_id": "ep_0", "shard": "../secret.hdf5", "num_steps": 1}]}))
    with pytest.raises(ValueError, match="shard"):
        viewer.DatasetView(tmp_path).index()


def test_http_routes_read_only(viewer, dataset):
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from urllib.request import urlopen
    from urllib.error import HTTPError

    store = viewer.DatasetView(dataset)
    server = ThreadingHTTPServer(('127.0.0.1', 0), viewer.make_handler(store))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(base + '/api/index') as response:
            index = json.load(response)
        episode_id = index['episodes'][0]['episode_id']
        with urlopen(base + '/api/episode?id=' + episode_id) as response:
            payload = json.load(response)
            assert payload['metadata']['episode_id'] == episode_id
        for route in ('/api/episode?id=unknown', '/manifest.json', '/../../etc/passwd'):
            with pytest.raises(HTTPError) as error:
                urlopen(base + route)
            assert error.value.code == 404
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
