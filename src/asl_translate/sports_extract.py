"""Build a separate sports dataset from audited candidates using a bounded video cache."""

import argparse
import contextlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from queue import Full, Queue

import numpy as np
import pandas as pd

from asl_translate.config import load_config
from asl_translate.data import build_vocab, sha256, signer_id, tokenize
from asl_translate.features import reduce
from asl_translate.pose import RTMEstimator, folder, get_pose_estimator, prepare
from asl_translate.video import (
    cache_usage,
    copy_video_to_cache,
    open_shard,
    read_source_frames,
    source_fps,
)

CACHE_LIMIT = 10_000_000_000
SOURCES = ("mediapipe", "vitpose", "rtmw", "dwpose")


def atomic_json(path: Path, value: dict) -> None:
    """Replace a small JSON record atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    try:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def feature_path(root: Path, source: str, split: str, sentence: str) -> Path:
    """Return a processed feature path under the separate output root."""
    return root / folder(source) / split / f'{sentence}.npz'


def complete_status(root: Path, split: str, name: str, sources: tuple[str, ...]) -> bool:
    """Check that a saved result and its feature checksums still agree."""
    path = root / 'status' / split / f'{name}.json'
    if not path.is_file():
        return False
    status = json.loads(path.read_text())
    if status.get('status') == 'excluded':
        return True
    if status.get('status') != 'complete':
        return False
    for source in sources:
        feature = feature_path(root, source, split, name)
        expected = status.get('features', {}).get(source, {}).get('sha256')
        if not feature.is_file() or not expected or sha256(feature) != expected:
            return False
    return True


def save_features(path: Path, values: dict) -> None:
    """Write a compressed feature file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial')
    try:
        with partial.open('wb') as stream:
            np.savez_compressed(stream, **values)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def extract_shared(frames, sources):
    """Stream each decoded frame to the selected estimators with bounded buffering."""
    end = object()
    groups = [(source,) for source in sources if source not in ('rtmw', 'dwpose')]
    groups.extend([tuple(source for source in sources if source in ('rtmw', 'dwpose'))]
                  if any(source in ('rtmw', 'dwpose') for source in sources) else [])
    queues = {group: Queue(maxsize=2) for group in groups}

    def consume(group):
        def items():
            while True:
                item = queues[group].get()
                if item is end:
                    return
                yield item
        if len(group) > 1:
            return RTMEstimator.extract_together(items(), group)
        return {group[0]: get_pose_estimator(group[0]).extract(items())}, {}

    # ponytail: one worker per estimator; smaller queues bound full-resolution frame memory.
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = {group: pool.submit(consume, group) for group in groups}
        try:
            for frame in frames:
                for source, queue in queues.items():
                    while not futures[source].done():
                        try:
                            queue.put(frame, timeout=0.1)
                            break
                        except Full:
                            continue
        finally:
            for source, queue in queues.items():
                while not futures[source].done():
                    try:
                        queue.put(end, timeout=0.1)
                        break
                    except Full:
                        continue
        results, errors = {}, {}
        for group, future in futures.items():
            try:
                outputs, failures = future.result()
                results.update(outputs)
                errors.update(failures)
            except Exception as exc:  # noqa: BLE001 - record independent failures for retry
                errors.update({source: f'{type(exc).__name__}: {exc}' for source in group})
    return results, errors


def process_sentence(video: Path, row: dict, split: str, output: Path, data: dict,
                     sources: tuple[str, ...]) -> dict:
    """Validate source frames and save missing half-rate features independently."""
    name = row['SENTENCE_NAME']
    status_path = output / 'status' / split / f'{name}.json'
    if complete_status(output, split, name, sources):
        return json.loads(status_path.read_text())
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    start, end = float(row['START_REALIGNED']), float(row['END_REALIGNED'])
    fps = source_fps(video)
    frames = iter(read_source_frames(video, start, end, stride=1))
    prefix = list(islice(frames, 50))
    count = len(prefix)
    result = {'sentence_id': name, 'video_name': row['VIDEO_NAME'], 'split': split,
              'signer_id': signer_id(name), 'source_fps': fps, 'source_frames': count,
              'sampling': 'every_other_source_frame', 'feature_fps': fps / 2,
              'start': start, 'end': end}
    if count < 50:
        result.update(status='excluded', reason='fewer_than_50_source_frames')
        atomic_json(status_path, result)
        return result
    outcomes, pending = {}, []
    for source in sources:
        path = feature_path(output, source, split, name)
        saved = previous.get('features', {}).get(source, {})
        if (previous.get('source_fps') == fps and path.is_file()
                and saved.get('sha256') == sha256(path)):
            outcomes[source] = saved
        else:
            pending.append(source)

    def sampled():
        nonlocal count
        yield from prefix[::2]
        for index, frame in enumerate(frames, start=50):
            count += 1
            if index % 2 == 0:
                yield frame

    if pending:
        raw_results, errors = extract_shared(sampled(), pending)
    else:
        for _ in sampled():
            pass
        raw_results, errors = {}, {}
    result['source_frames'] = count
    if outcomes and previous.get('source_frames') != count:
        raise ValueError('Source frame count changed since the earlier extraction')
    for source, raw in raw_results.items():
        path = feature_path(output, source, split, name)
        try:
            if len(raw) != (count + 1) // 2:
                raise ValueError('source frames changed during extraction')
            values = reduce(raw, data['features']) if source == 'mediapipe' else prepare(raw)
            values.update(source_fps=np.float32(fps), fps=np.float32(fps / 2),
                          source_frames=np.int32(count))
            save_features(path, values)
            outcomes[source] = {'method': 'extracted', 'sha256': sha256(path)}
        except Exception as exc:  # noqa: BLE001 - record failures independently for retry
            errors[source] = f'{type(exc).__name__}: {exc}'
    result.update(status='failed' if errors else 'complete', features=outcomes, errors=errors)
    atomic_json(status_path, result)
    return result


def finalize(candidates: dict[str, pd.DataFrame], root: Path, sources: tuple[str, ...]) -> dict:
    """Build split lists and training vocabulary only after every candidate is audited."""
    chosen, metadata = {}, []
    for split, frame in candidates.items():
        keep = []
        for row in frame.to_dict('records'):
            status = root / 'status' / split / f"{row['SENTENCE_NAME']}.json"
            if not status.is_file():
                raise ValueError(f'Candidate has not been checked: {row["SENTENCE_NAME"]}')
            result = json.loads(status.read_text())
            if result['status'] == 'failed':
                raise ValueError(f'Candidate failed: {row["SENTENCE_NAME"]}')
            if result['status'] == 'complete':
                for source in sources:
                    p = feature_path(root, source, split, row['SENTENCE_NAME'])
                    if not p.is_file() or sha256(p) != result['features'][source]['sha256']:
                        raise ValueError(f'Missing or changed feature: {p}')
                keep.append(row)
                metadata.append({'sentence_id': row['SENTENCE_NAME'], 'split': split,
                                 'video_name': result['video_name'], 'signer_id': result['signer_id'],
                                 'source_fps': result['source_fps'], 'fps': result['feature_fps'],
                                 'source_frames': result['source_frames'],
                                 'start': result['start'], 'end': result['end'], 'text': row['SENTENCE']})
        chosen[split] = pd.DataFrame(keep, columns=frame.columns)
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if set(chosen[a]['VIDEO_ID']) & set(chosen[b]['VIDEO_ID']):
            raise ValueError(f'Source videos overlap between {a} and {b}')
    train = chosen['train'].copy()
    train['TOKENS'] = train['SENTENCE'].map(tokenize)
    vocab = build_vocab(train, sum(map(len, train['TOKENS'])))
    out = root / 'splits'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'vocab.txt').write_text('\n'.join(vocab) + '\n')
    for split, frame in chosen.items():
        (out / f'{split}.txt').write_text('\n'.join(sorted(frame['SENTENCE_NAME'])) + '\n')
    pd.DataFrame(metadata, columns=['sentence_id', 'split', 'video_name', 'signer_id',
                                    'source_fps', 'fps', 'source_frames', 'start', 'end', 'text']).to_csv(
                                        root / 'metadata.csv', index=False)
    summary = {'sampling': 'every_other_source_frame', 'minimum_source_frames': 50,
               'minimum_words': 10, 'sources': list(sources),
               'counts': {s: len(df) for s, df in chosen.items()}, 'vocabulary_size': len(vocab)}
    paths = [root / 'metadata.csv', out / 'vocab.txt'] + [out / f'{s}.txt' for s in chosen]
    summary['artifacts'] = {p.relative_to(root).as_posix(): sha256(p) for p in paths}
    atomic_json(root / 'summary.json', summary)
    return summary


def export_parquet(candidates: dict[str, pd.DataFrame], root: Path,
                   sources: tuple[str, ...]) -> dict:
    """Export checked pose arrays and per-sentence sampling metadata to Parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    summary = json.loads((root / 'summary.json').read_text())
    if summary['sources'] != list(sources):
        raise ValueError('Selected sources differ from the finalized run')
    counts = {}
    for source in sources:
        for split, frame in candidates.items():
            ids = (root / 'splits' / f'{split}.txt').read_text().splitlines()
            rows = frame.set_index('SENTENCE_NAME')
            if not rows.index.is_unique:
                raise ValueError(f'Duplicate candidate sentence IDs in {split}')
            fields = [pa.field('sentence_id', pa.string()), pa.field('video_name', pa.string()),
                      pa.field('signer_id', pa.string()), pa.field('text', pa.string()),
                      pa.field('source_fps', pa.float64()), pa.field('fps', pa.float64()),
                      pa.field('source_frames', pa.int32()),
                      pa.field('start', pa.float64()), pa.field('end', pa.float64()),
                      pa.field('points', pa.list_(pa.list_(pa.list_(pa.float16())))),
                      pa.field('detected', pa.list_(pa.list_(pa.bool_())))]
            keys = ['points', 'detected']
            if source != 'mediapipe':
                fields.append(pa.field('confidence', pa.list_(pa.list_(pa.float16()))))
                keys.append('confidence')
            schema = pa.schema(fields)
            out = root / 'parquet' / source / f'{split}-00000.parquet'
            out.parent.mkdir(parents=True, exist_ok=True)
            partial = out.with_suffix('.partial')
            try:
                with pq.ParquetWriter(partial, schema, compression='zstd') as writer:
                    for start in range(0, len(ids), 32):
                        values = []
                        for name in ids[start:start + 32]:
                            status = json.loads((root / 'status' / split / f'{name}.json').read_text())
                            path = feature_path(root, source, split, name)
                            if sha256(path) != status['features'][source]['sha256']:
                                raise ValueError(f'Feature checksum changed: {path}')
                            with np.load(path, allow_pickle=False) as arrays:
                                if len(arrays['points']) != (status['source_frames'] + 1) // 2:
                                    raise ValueError(f'Feature frame count mismatch: {path}')
                                values.append({'sentence_id': name, 'video_name': status['video_name'],
                                               'signer_id': status['signer_id'],
                                               'text': rows.loc[name, 'SENTENCE'],
                                               'source_fps': status['source_fps'],
                                               'fps': status['feature_fps'],
                                               'source_frames': status['source_frames'],
                                               'start': status['start'], 'end': status['end'],
                                               **{key: arrays[key].tolist() for key in keys}})
                        writer.write_table(pa.Table.from_pylist(values, schema=schema))
                os.replace(partial, out)
            finally:
                partial.unlink(missing_ok=True)
            counts[f'{source}/{split}'] = len(ids)
    return counts


def stage_release(root: Path, card: Path, destination: Path, sources: tuple[str, ...]) -> dict:
    """Prepare a reviewable Hugging Face release without modifying the live dataset."""
    if destination.exists():
        raise ValueError('Release destination must not exist')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.release-', dir=destination.parent) as temporary:
        staged = Path(temporary) / 'release'
        release = _stage_release(root, card, staged, sources)
        os.replace(staged, destination)
    return release


def _stage_release(root: Path, card: Path, destination: Path, sources: tuple[str, ...]) -> dict:
    """Build the release in a temporary directory before making it available."""
    import pyarrow.parquet as pq
    import yaml

    summary = json.loads((root / 'summary.json').read_text())
    if summary['sources'] != list(sources):
        raise ValueError('Selected sources differ from the finalized run')
    required = {'metadata.csv', 'splits/vocab.txt', *(f'splits/{s}.txt' for s in ('train', 'val', 'test'))}
    if not required.issubset(summary['artifacts']):
        raise ValueError('Finalized dataset is missing artifact checksums')
    for name, expected in summary['artifacts'].items():
        if not (root / name).is_file() or sha256(root / name) != expected:
            raise ValueError(f'Finalized dataset artifact changed: {name}')
    text = card.read_text()
    if not text.startswith('---\n') or '\n---\n' not in text[4:]:
        raise ValueError('Dataset card has no YAML metadata')
    header, body = text[4:].split('\n---\n', 1)
    metadata = yaml.safe_load(header)
    configs = metadata.get('configs', [])
    if any(item.get('config_name') in {f'sports_{s}' for s in sources} for item in configs):
        raise ValueError('Dataset card already contains a sports configuration')
    inputs = [root / 'metadata.csv', root / 'summary.json', root / 'extraction_metadata.json',
              root / 'candidate_audit.json']
    inputs.extend((root / 'splits' / f'{s}.txt') for s in ('train', 'val', 'test'))
    inputs.append(root / 'splits' / 'vocab.txt')
    for source in sources:
        for split in ('train', 'val', 'test'):
            path = root / 'parquet' / source / f'{split}-00000.parquet'
            pf = pq.ParquetFile(path)
            if pf.metadata.num_rows != summary['counts'][split]:
                raise ValueError(f'Parquet row count does not match finalized split: {path}')
            inputs.append(path)
        configs.append({'config_name': f'sports_{source}', 'data_files': [
            {'split': 'validation' if s == 'val' else s,
             'path': f'sports/parquet/{source}/{s}-*.parquet'}
            for s in ('train', 'val', 'test')]})
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Release destination must be empty')
    destination.mkdir(parents=True, exist_ok=True)
    for source in inputs:
        target = destination / 'sports' / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    status_archive = destination / 'sports' / 'status.zip'
    with zipfile.ZipFile(status_archive, 'w', compression=zipfile.ZIP_DEFLATED) as writer:
        for split in ('train', 'val', 'test'):
            for name in (root / 'splits' / f'{split}.txt').read_text().splitlines():
                path = root / 'status' / split / f'{name}.json'
                writer.write(path, path.relative_to(root).as_posix())
    for source in sources:
        for split in ('train', 'val', 'test'):
            names = (root / 'splits' / f'{split}.txt').read_text().splitlines()
            archive_path = destination / 'sports' / 'features' / source / f'{split}.zip'
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_STORED) as writer:
                for name in names:
                    status = json.loads((root / 'status' / split / f'{name}.json').read_text())
                    path = feature_path(root, source, split, name)
                    if status.get('status') != 'complete' or sha256(path) != status['features'][source]['sha256']:
                        raise ValueError(f'Missing or changed feature: {path}')
                    writer.write(path, path.relative_to(root).as_posix())
    metadata['configs'] = configs
    note = ('\n\n## Sports and Fitness features\n\n'
            'The `sports_*` configurations use at least 50 decoded source frames and 10 words; '
            'every other source frame was processed. `source_fps` and `fps` are per-sentence rates. '
            'Labels come from the How2Sign research topic tables; conflicting and unknown labels '
            'were excluded. Signer IDs are inferred from source filenames. '
            '`sports/metadata.csv` contains sentence and signer metadata; '
            '`sports/features/` contains source-specific NPZ archives.\n')
    (destination / 'README.md').write_text('---\n' + yaml.safe_dump(metadata, sort_keys=False,
                                                                     allow_unicode=True) +
                                           '---\n' + body + note)
    files = sorted(p for p in destination.rglob('*') if p.is_file())
    release = {'base_card_sha256': sha256(card),
               'files': {p.relative_to(destination).as_posix(): sha256(p) for p in files}}
    atomic_json(destination / 'release-manifest.json', release)
    return release


def publish_release(stage: Path, repo: str, parent: str) -> str:
    """Publish a staged release atomically against an explicitly pinned dataset revision."""
    import hashlib

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    release = json.loads((stage / 'release-manifest.json').read_text())
    api = HfApi()
    if api.dataset_info(repo, revision=parent).sha != parent:
        raise ValueError('Expected revision must be a full immutable commit hash')
    old_card = Path(hf_hub_download(repo, 'README.md', repo_type='dataset', revision=parent))
    if hashlib.sha256(old_card.read_bytes()).hexdigest() != release['base_card_sha256']:
        raise ValueError('Staged dataset card is based on a different revision')
    operations = []
    for name, expected in sorted(release['files'].items()):
        path = stage / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Staged release file changed: {name}')
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)))
    info = api.create_commit(repo_id=repo, repo_type='dataset', operations=operations,
                             commit_message='Add Sports and Fitness pose dataset',
                             parent_commit=parent)
    return info.oid


def download_release(repo: str, revision: str, destination: Path,
                     sources: tuple[str, ...], splits: tuple[str, ...]) -> None:
    """Download selected sports NPZ partitions and their shared metadata."""
    from huggingface_hub import snapshot_download

    if destination.exists():
        raise ValueError('Download destination must not already exist')
    destination.parent.mkdir(parents=True, exist_ok=True)
    patterns = ['sports/metadata.csv', 'sports/summary.json', 'sports/extraction_metadata.json',
                'sports/candidate_audit.json', 'sports/splits/*', 'sports/status.zip']
    patterns += [f'sports/features/{source}/{split}.zip' for source in sources for split in splits]
    with tempfile.TemporaryDirectory(prefix='sports-download-', dir=destination.parent) as tmp:
        base = Path(tmp)
        snapshot_download(repo, repo_type='dataset', revision=revision,
                          allow_patterns=patterns, local_dir=base / 'download')
        downloaded = base / 'download' / 'sports'
        result = base / 'processed'
        result.mkdir()
        for name in ('metadata.csv', 'summary.json', 'extraction_metadata.json', 'candidate_audit.json'):
            shutil.copyfile(downloaded / name, result / name)
        shutil.copytree(downloaded / 'splits', result / 'splits')
        archives = [downloaded / 'status.zip'] + [downloaded / 'features' / source / f'{split}.zip'
                                                for source in sources for split in splits]
        for path in archives:
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    parts = Path(info.filename).parts
                    if (not parts or Path(info.filename).is_absolute() or '..' in parts
                            or parts[0] not in ('status', 'landmarks') or info.is_dir()):
                        raise ValueError(f'Unexpected archive member: {info.filename}')
                    target = result.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as src, target.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
        summary = json.loads((result / 'summary.json').read_text())
        for name, expected in summary['artifacts'].items():
            if sha256(result / name) != expected:
                raise ValueError(f'Downloaded artifact checksum mismatch: {name}')
        for source in sources:
            for split in splits:
                names = (result / 'splits' / f'{split}.txt').read_text().splitlines()
                actual = {p.stem for p in (result / folder(source) / split).glob('*.npz')}
                if actual != set(names):
                    raise ValueError(f'Downloaded feature IDs do not match {source}/{split}')
                for name in names:
                    status = json.loads((result / 'status' / split / f'{name}.json').read_text())
                    if sha256(feature_path(result, source, split, name)) != status['features'][source]['sha256']:
                        raise ValueError(f'Downloaded feature checksum mismatch: {name}')
        os.replace(result, destination)


def initialize(root: Path, data: dict, sources: tuple[str, ...], candidates_dir: Path,
               video_index: Path) -> None:
    """Bind a run to candidate inputs, model weights, and extraction code for safe resumes."""
    from importlib.metadata import version

    from asl_translate.pose import MODEL_PATH, MODEL_URL, extraction_metadata

    if not MODEL_PATH.is_file() and 'mediapipe' in sources:
        raise FileNotFoundError(f'MediaPipe weights not found: {MODEL_PATH}')
    models = {}
    for source in sources:
        if source == 'mediapipe':
            models[source] = {'model_url': MODEL_URL, 'sha256': sha256(MODEL_PATH),
                              'mediapipe': version('mediapipe')}
        else:
            info = extraction_metadata(data, source)
            info['sampling'] = 'every_other_source_frame'
            models[source] = info
    manifest = {'sampling': 'every_other_source_frame', 'minimum_source_frames': 50,
                'sources': list(sources), 'source_revision': data['source_hub']['revision'],
                'features': data['features'], 'models': models,
                'video_index_sha256': sha256(video_index),
                'candidate_audit_sha256': sha256(candidates_dir / 'audit.json'),
                'code_sha256': {p.name: sha256(p) for p in
                                (Path(__file__), Path(__file__).with_name('video.py'),
                                 Path(__file__).with_name('features.py'),
                                 Path(__file__).with_name('pose.py'))},
                'candidate_sha256': {s: sha256(candidates_dir / f'{s}.csv')
                                     for s in ('train', 'val', 'test')}}
    path = root / 'extraction_metadata.json'
    if path.exists():
        existing = json.loads(path.read_text())
        history = existing.pop('previous_code_sha256', [])
        if existing != manifest:
            old_code = existing.get('code_sha256', {})
            updated = json.loads(json.dumps(existing))
            updated['code_sha256'] = manifest['code_sha256']
            for model in updated['models'].values():
                if 'code_sha256' in model:
                    for name in ('pose', 'features'):
                        if model['code_sha256'].get(name) != old_code.get(f'{name}.py'):
                            raise ValueError('Model code fingerprint does not match the earlier run')
                        model['code_sha256'][name] = manifest['code_sha256'][f'{name}.py']
            compatible_code = {
                ('328c96abf9a3933d4fc693b2378db350d1649ae0d65f69507d2fa1ca82c6cbe0',
                 '284032c5150ff455c41285555d57db3bbfa435ad68262fdc2f076150a4cb4752'),
                ('0ddd66540a653c34d3c1257939791561a1ab713ab5cedd49a7fc44273585881f',
                 '284032c5150ff455c41285555d57db3bbfa435ad68262fdc2f076150a4cb4752'),
                ('cd9085150735cb1c09f72d0b63a8bd7c472a6b6947fb5d55121e6b7a96adb097',
                 'f492d82f54b45dd15320aa2bcbf2b57ac1dadff620dd6cfa2d9091ef203559be'),
                ('bb20a92e2e6c751b013dafc8b3140bd760e11281effdc1b094eff858c631ed70',
                 'f492d82f54b45dd15320aa2bcbf2b57ac1dadff620dd6cfa2d9091ef203559be'),
            }
            version = old_code.get('sports_extract.py'), old_code.get('pose.py')
            same_models = old_code.get('video.py') == manifest['code_sha256']['video.py']
            same_features = (old_code.get('features.py') == manifest['code_sha256']['features.py'] or
                             (old_code.get('features.py') ==
                              '111c14cc6acb0f11a17524015fa64da33e3b54a5a12d908f4c7c895545c8e8ae' and
                              manifest['code_sha256']['features.py'] ==
                              '4df01475c69286f5aa47e6cf197ab1915abf7a95139e313ba35dbc8e02f379b6'))
            known_pose = manifest['code_sha256']['pose.py'] == (
                '4ba3db7376e9862c970798a13abda48a4be3562ddb7622b95c32ba77a1f4a75b')
            if (updated != manifest or version not in compatible_code or not same_models
                    or not same_features or not known_pose):
                raise ValueError('Extraction settings or code changed; use a new output directory')
            for status_path in (root / 'status').rglob('*.json'):
                status = json.loads(status_path.read_text())
                for source, saved in status.get('features', {}).items():
                    feature = feature_path(root, source, status['split'], status['sentence_id'])
                    if not feature.is_file() or sha256(feature) != saved['sha256']:
                        raise ValueError(f'Existing feature checksum mismatch: {feature}')
            manifest['previous_code_sha256'] = [*history, old_code]
            atomic_json(path, manifest)
    else:
        if root.exists() and any(root.rglob('*.npz')):
            raise ValueError('Existing output features have no extraction metadata')
        atomic_json(path, manifest)
    audit_copy = root / 'candidate_audit.json'
    if audit_copy.exists() and sha256(audit_copy) != manifest['candidate_audit_sha256']:
        raise ValueError('Candidate audit differs from the extraction run')
    if not audit_copy.exists():
        partial = audit_copy.with_suffix('.partial')
        try:
            shutil.copyfile(candidates_dir / 'audit.json', partial)
            os.replace(partial, audit_copy)
        finally:
            partial.unlink(missing_ok=True)


def run(candidates: dict[str, pd.DataFrame], data: dict, index: dict, root: Path,
        cache: Path, sources: tuple[str, ...],
        max_videos: int | None = None, cache_limit: int = CACHE_LIMIT) -> dict:
    """Stream selected videos, prefetching one within the bounded cache."""

    if cache_limit <= 0:
        raise ValueError('Cache limit must be positive')
    cache.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    if cache.resolve() == root.resolve() or root.resolve().is_relative_to(cache.resolve()):
        raise ValueError('Output directory must not be inside the bounded cache')
    if cache_usage(cache) > cache_limit:
        raise ValueError('Existing cache contents exceed the limit')
    jobs = defaultdict(list)
    for split, frame in candidates.items():
        for video_name, group in frame.groupby('VIDEO_NAME', sort=True):
            pending = []
            for row in group.to_dict('records'):
                if complete_status(root, split, row['SENTENCE_NAME'], sources):
                    continue
                pending.append(row)
            if pending:
                shard, member = index[split][video_name]
                jobs[shard].append((split, video_name, member, pending))
    done, failures, started = 0, [], time.monotonic()
    peak_cache_bytes = cache_usage(cache)
    for shard, batch in sorted(jobs.items()):
        if max_videos is not None:
            batch = batch[:max(0, max_videos - done)]
        if not batch:
            break
        print(f'Streaming selected videos from {shard}', flush=True)
        # The pinned revision and ZIP member CRC protect partial reads; the full archive SHA
        # cannot be checked without downloading the complete archive.
        with open_shard(data, shard) as stream, zipfile.ZipFile(stream) as archive:  # noqa: SIM117
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = None
                try:
                    for number, (split, video_name, member, rows) in enumerate(batch):
                        video = None
                        try:
                            if pending is None:
                                video = copy_video_to_cache(archive, member, cache, cache_limit)
                            else:
                                try:
                                    video = pending.result()
                                except Exception:
                                    pending = None
                                    raise
                                pending = None
                            peak_cache_bytes = max(peak_cache_bytes, cache_usage(cache))
                            if number + 1 < len(batch):
                                next_member = batch[number + 1][2]
                                try:
                                    next_size = archive.getinfo(next_member).file_size
                                except KeyError:
                                    next_size = cache_limit + 1
                                if cache_usage(cache) + next_size <= cache_limit:
                                    peak_cache_bytes = max(peak_cache_bytes, cache_usage(cache) + next_size)
                                    pending = pool.submit(copy_video_to_cache, archive, next_member,
                                                          cache, cache_limit)
                            for row in rows:
                                result = process_sentence(video, row, split, root, data, sources)
                                if result['status'] == 'failed':
                                    failures.append(f"{row['SENTENCE_NAME']}: {result['errors']}")
                        except Exception as exc:  # noqa: BLE001 - keep later videos resumable
                            failures.append(f'{video_name}: {type(exc).__name__}: {exc}')
                        finally:
                            if video:
                                video.unlink(missing_ok=True)
                        done += 1
                        print(f'Processed {done} videos: {video_name}', flush=True)
                finally:
                    if pending is not None:
                        with contextlib.suppress(Exception):
                            pending.result().unlink(missing_ok=True)
        if max_videos is not None and done >= max_videos:
            break
    result = {'processed_videos': done, 'failures': failures,
              'seconds': round(time.monotonic() - started, 2), 'cache_bytes': cache_usage(cache),
              'peak_cache_bytes': peak_cache_bytes, 'cache_limit_bytes': cache_limit}
    atomic_json(root / 'last_run.json', result)
    return result


@contextlib.contextmanager
def cache_lock(cache: Path):
    """Prevent two extractors from exceeding the shared cache budget."""
    from filelock import FileLock, Timeout

    cache.mkdir(parents=True, exist_ok=True)
    path = cache / '.extract.lock'
    lock = FileLock(path, timeout=0)
    try:
        try:
            lock.acquire()
        except Timeout as exc:
            raise RuntimeError(f'Cache is in use; check the lock at {path}') from exc
        yield
    finally:
        lock.release()


def main() -> None:
    """Run or finalize the isolated sports extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('extract', 'finalize', 'export-parquet',
                                            'stage-release', 'publish', 'download'))
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--video-index', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/sports_fitness/cache'))
    parser.add_argument('--max-videos', type=int)
    parser.add_argument('--dataset-card', type=Path)
    parser.add_argument('--release', type=Path)
    parser.add_argument('--repo-id')
    parser.add_argument('--parent-revision')
    parser.add_argument('--revision')
    parser.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'),
                        default=['train', 'val'])
    parser.add_argument('--pose-estimator', nargs='+', choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    sources = tuple(dict.fromkeys(args.pose_estimator))
    if args.max_videos is not None and args.max_videos <= 0:
        parser.error('--max-videos must be positive')
    if args.command == 'download':
        if not args.repo_id or not args.revision:
            parser.error('download requires --repo-id and --revision')
        download_release(args.repo_id, args.revision, args.output, sources,
                         tuple(dict.fromkeys(args.splits)))
        print(f'Downloaded sports features to {args.output}')
        return
    if not args.candidates or not args.video_index:
        parser.error(f'{args.command} requires --candidates and --video-index')
    data = load_config()['data']
    candidates = {s: pd.read_csv(args.candidates / f'{s}.csv') for s in ('train', 'val', 'test')}
    audit = json.loads((args.candidates / 'audit.json').read_text())
    candidate_hashes = {s: sha256(args.candidates / f'{s}.csv') for s in candidates}
    if (audit['video_index_sha256'] != sha256(args.video_index)
            or audit['source_revision'] != data['source_hub']['revision']
            or audit['candidate_sha256'] != candidate_hashes):
        raise ValueError('Video index, source revision, or candidates differ from the audit')
    if args.command in ('finalize', 'export-parquet', 'stage-release', 'publish'):
        metadata = json.loads((args.output / 'extraction_metadata.json').read_text())
        if metadata['sources'] != list(sources) or metadata['candidate_sha256'] != candidate_hashes:
            raise ValueError('Sources or candidates do not match the extraction run')
    if args.command == 'finalize':
        print(json.dumps(finalize(candidates, args.output, sources), indent=2))
        return
    if args.command == 'export-parquet':
        print(json.dumps(export_parquet(candidates, args.output, sources), indent=2))
        return
    if args.command == 'stage-release':
        if not args.dataset_card or not args.release:
            parser.error('stage-release requires --dataset-card and --release')
        print(json.dumps(stage_release(args.output, args.dataset_card, args.release, sources), indent=2))
        return
    if args.command == 'publish':
        if not args.release or not args.repo_id or not args.parent_revision:
            parser.error('publish requires --release, --repo-id, and --parent-revision')
        print(f"Published revision: {publish_release(args.release, args.repo_id, args.parent_revision)}")
        return
    initialize(args.output, data, sources, args.candidates, args.video_index)
    index = json.loads(args.video_index.read_text())
    with cache_lock(args.cache):
        result = run(candidates, data, index, args.output, args.cache, sources,
                     args.max_videos)
    print(json.dumps(result, indent=2))
    if result['failures']:
        raise SystemExit('Some videos failed; fix the errors and rerun')


if __name__ == '__main__':
    main()
