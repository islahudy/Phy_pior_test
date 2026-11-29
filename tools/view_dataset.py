"""Read-only recorded-dataset browser and portable HTML export.

No simulator, web framework, or external frontend assets are required.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import h5py
import numpy as np
import yaml


DEFAULT_DATASET = Path('/nas/users/xxxiang/data/physical_prior/datasets/physical_interaction_v1_20261129')
TEMPLATE = Path(__file__).with_name('dataset_viewer.html')
EMBED_MARKER = '<script id="embedded-data" type="application/json">null</script>'
OBSERVATION_NAMES = [
    'q_shoulder', 'q_elbow', 'q_wrist', 'dq_shoulder', 'dq_elbow', 'dq_wrist',
    'tip_x', 'tip_y', 'tip_vx', 'tip_vy', 'object_x', 'object_y',
    'object_sin_yaw', 'object_cos_yaw', 'object_vx', 'object_vy',
    'object_yaw_rate', 'finger_object_contact',
]


def json_text(value):
    """Strict JSON with nonfinite values marked missing; safe in script elements."""
    def clean(item):
        if isinstance(item, np.ndarray):
            return clean(item.tolist())
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        return item
    return json.dumps(clean(value), ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


def observations(arrays):
    """Derive policy features from the saved float32 state (no normalization)."""
    yaw = arrays['world/object_yaw'].astype(np.float64)
    return np.concatenate([
        arrays['robot/joint_pos'], arrays['robot/joint_vel'],
        arrays['robot/eef_pos'], arrays['robot/eef_vel'], arrays['world/object_pos'],
        np.sin(yaw), np.cos(yaw), arrays['world/object_linvel'],
        arrays['world/object_angvel'], arrays['contact/flag'][:, None],
    ], axis=1).astype(np.float32)


class DatasetView:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        config_path = self.root / 'environment/config.yaml'
        config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
        limits = config.get('validation', {})
        translation_threshold = limits.get('nontrivial_translation_m', .005)
        rotation_threshold = limits.get('nontrivial_rotation_rad', np.pi / 60)
        self.entries = {}
        self.lineages = defaultdict(list)
        shards = defaultdict(list)
        for entry in self.manifest['episodes']:
            episode_id = entry['episode_id']
            if episode_id in self.entries or '/' in episode_id or '\\' in episode_id:
                raise ValueError(f'Invalid or duplicate episode ID: {episode_id}')
            shard = (self.root / entry['shard']).resolve()
            if not shard.is_relative_to(self.root / 'shards') or shard.suffix != '.hdf5':
                raise ValueError(f'Invalid shard path: {entry["shard"]}')
            self.entries[episode_id] = dict(entry)
            shards[shard].append(episode_id)
        # Read only small state/interval arrays for the searchable index. Detailed
        # contacts and simulator snapshots are fetched lazily for the chosen episode.
        for shard, ids in shards.items():
            with h5py.File(shard, 'r') as handle:
                for episode_id in ids:
                    group = handle[f'episodes/{episode_id}']
                    meta = json.loads(group.attrs['metadata'])
                    flags = group['contact/interval_any'][:]
                    pos = group['world/object_pos'][[0, -1]].astype(np.float64)
                    yaw = group['world/object_yaw'][[0, -1], 0].astype(np.float64)
                    delta = pos[1] - pos[0]
                    angle = (yaw[1] - yaw[0] + np.pi) % (2 * np.pi) - np.pi
                    finite = bool(np.isfinite([*delta, angle]).all())
                    entry = self.entries[episode_id]
                    entry.update(
                        is_branch=bool(meta.get('branch')), branch=meta.get('branch'),
                        mass_kg=meta['object']['mass_kg'], friction=meta['object']['friction'][0],
                        no_contact=not bool(flags.any()),
                        contact_interval_fraction=float(flags.mean()) if len(flags) else 0,
                        near_zero_motion_total=bool(np.linalg.norm(delta) <= translation_threshold and abs(angle) <= rotation_threshold) if finite else None,
                        total_effect_dx_dy_dyaw=[*delta, angle],
                        invalid=bool(group['terminated'][:].any()) or not finite,
                    )
                    self.lineages[entry.get('lineage_id', episode_id)].append(entry)
        self._index = {
            'dataset': {
                'name': self.root.name, 'episode_count': len(self.entries),
                'transition_count': sum(e['num_steps'] for e in self.entries.values()),
                'schema_version': self.manifest.get('schema_version'),
                'code_commit': self.manifest.get('code_commit'),
                'config_hash': self.manifest.get('config_hash'),
                'near_zero_threshold': {'translation_m': translation_threshold, 'rotation_rad': float(rotation_threshold)},
                'invalid_scope': 'termination or nonfinite endpoint; use validation_report.json for full validation',
            },
            'episodes': list(self.entries.values()),
        }

    def index(self):
        return self._index

    @lru_cache(maxsize=8)
    def episode(self, episode_id):
        entry = self.entries[episode_id]
        with h5py.File(self.root / entry['shard'], 'r') as handle:
            group = handle[f'episodes/{episode_id}']
            meta = json.loads(group.attrs['metadata'])
            arrays = {}
            group.visititems(lambda name, item: arrays.update({name: item[:]}) if isinstance(item, h5py.Dataset) else None)
        nonfinite = {name: int((~np.isfinite(value)).sum()) for name, value in arrays.items()
                     if value.dtype.kind == 'f' and not np.isfinite(value).all()}
        payload = {
            'metadata': meta, 'arrays': arrays,
            'related': self.lineages[entry.get('lineage_id', episode_id)],
            'observation_names': OBSERVATION_NAMES, 'observations': observations(arrays),
            'warnings': {'nonfinite_values_by_field': nonfinite,
                         'observation': 'Reconstructed from saved float32 state; may differ by rounding from original online observation.'},
        }
        return json.loads(json_text(payload))

    def export_html(self, episode_id):
        payload = self.episode(episode_id)
        entries = payload['related']
        index = {'dataset': {**self._index['dataset'], 'export_episode_count': len(entries)}, 'episodes': entries}
        embedded = {'index': index, 'initial_episode': episode_id,
                    'episodes': {entry['episode_id']: self.episode(entry['episode_id']) for entry in entries}}
        template = TEMPLATE.read_text()
        if template.count(EMBED_MARKER) != 1:
            raise ValueError('Viewer template must contain exactly one embedded-data placeholder')
        return template.replace(EMBED_MARKER, '<script id="embedded-data" type="application/json">' + json_text(embedded) + '</script>')

    def write_export(self, episode_id, output):
        output = Path(output).resolve()
        if output.is_relative_to(self.root):
            raise ValueError('Export output must be outside the source dataset directory')
        document = self.export_html(episode_id)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as handle:
            handle.write(document)
        return output


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                headers = {}
                if url.path == '/':
                    body, content_type = TEMPLATE.read_text(), 'text/html; charset=utf-8'
                elif url.path == '/api/index':
                    body, content_type = json_text(store.index()), 'application/json; charset=utf-8'
                elif url.path in ('/api/episode', '/api/export'):
                    episode_id = query.get('id', [''])[0]
                    if url.path.endswith('episode'):
                        body, content_type = json_text(store.episode(episode_id)), 'application/json; charset=utf-8'
                    else:
                        body, content_type = store.export_html(episode_id), 'text/html; charset=utf-8'
                        headers['Content-Disposition'] = 'attachment; filename="episode.html"'
                else:
                    self.send_error(404)
                    return
                encoded = body.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(encoded)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(encoded)
            except KeyError:
                self.send_error(404, 'Episode not found')
            except (OSError, ValueError) as error:
                self.log_error('%s', error)
                self.send_error(500, 'Cannot read dataset; see server log')

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('serve', 'export'):
        child = sub.add_parser(command)
        child.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
        if command == 'serve':
            child.add_argument('--host', default='127.0.0.1')
            child.add_argument('--port', type=int, default=8765)
        else:
            child.add_argument('--episode', required=True)
            child.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    store = DatasetView(args.dataset)
    if args.command == 'export':
        print(store.write_export(args.episode, args.output))
    else:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
        print(f'Read-only dataset viewer: http://{args.host}:{server.server_port} ({len(store.entries)} episodes)', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == '__main__':
    main()
