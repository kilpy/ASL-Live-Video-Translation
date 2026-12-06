import pandas as pd
import pytest

from asl_translate.sports import audit_candidates


def test_audit_excludes_conflicts_missing_labels_short_text_and_unavailable():
    base = {"START_REALIGNED": 0., "END_REALIGNED": 3., "DURATION": 3.,
            "SENTENCE": "words", "TOKENS": ["word"] * 10}
    rows = [dict(base, SENTENCE_NAME=name, VIDEO_ID=video, VIDEO_NAME=video)
            for name, video in [("good", "a"), ("conflict1", "b"), ("conflict2", "b"),
                                ("missing", "c"), ("short", "d"), ("unavailable", "e")]]
    rows[4]["TOKENS"] = ["word"] * 9
    labels = pd.DataFrame({"id": ["good", "conflict1", "conflict2", "short", "unavailable"],
                           "topic": [1, 1, 8, 1, 1]})
    result, report = audit_candidates({"train": pd.DataFrame(rows)}, {"train": labels},
                                      {"train": {"a": [], "b": [], "c": [], "d": []}})
    assert result["train"]["SENTENCE_NAME"].tolist() == ["good"]
    assert report["train"]["conflicting_video_ids"] == ["b"]
    assert report["train"]["missing_topic_rows"] == 1
    assert report["train"]["unavailable_video_rows"] == 1


def test_audit_rejects_duplicate_topic_ids():
    frame = pd.DataFrame([{"SENTENCE_NAME": "a"}])
    labels = pd.DataFrame({"id": ["a", "a"], "topic": [1, 2]})
    with pytest.raises(ValueError, match="Duplicate topic IDs"):
        audit_candidates({"train": frame}, {"train": labels}, {"train": {}})


def test_bounded_video_cache_rejects_oversize_and_cleans_up(tmp_path):
    import zipfile

    from asl_translate.video import cache_usage, copy_video_to_cache

    archive_path = tmp_path / "source.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("video.mp4", b"video data")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "existing").write_bytes(b"x")
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="bounded cache"):
            copy_video_to_cache(archive, "video.mp4", cache, 10)
        assert cache_usage(cache) == 1
        output = copy_video_to_cache(archive, "video.mp4", cache, 11)
    assert output.read_bytes() == b"video data"
    assert cache_usage(cache) == 11


def test_bounded_archive_cache_verifies_checksum_and_cleans_failure(tmp_path):
    import hashlib
    from io import BytesIO

    from asl_translate.video import copy_stream_to_cache

    payload = b"archive contents"
    digest = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="bounded cache"):
        copy_stream_to_cache(BytesIO(payload), tmp_path, len(payload), digest, len(payload) - 1)
    with pytest.raises(ValueError, match="checksum"):
        copy_stream_to_cache(BytesIO(payload), tmp_path, len(payload), "0" * 64, 100)
    assert list(tmp_path.iterdir()) == []
    path = copy_stream_to_cache(BytesIO(payload), tmp_path, len(payload), digest, 100)
    assert path.read_bytes() == payload


def test_source_frames_skip_exactly_every_other_frame(tmp_path):
    import cv2
    import numpy as np

    from asl_translate.video import read_source_frames

    path = tmp_path / 'sample.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24, (32, 32))
    assert writer.isOpened()
    for i in range(72):
        writer.write(np.full((32, 32, 3), i, dtype=np.uint8))
    writer.release()
    full = list(read_source_frames(path, 0.5, 2.5, stride=1))
    half = list(read_source_frames(path, 0.5, 2.5, stride=2))
    assert len(full) == 49
    assert [t for t, _ in half] == [t for t, _ in full[::2]]


def test_shared_extraction_reads_each_frame_once_and_isolates_errors(monkeypatch):
    import numpy as np

    from asl_translate import sports_extract as se

    seen = []

    class Estimator:
        def __init__(self, name):
            self.name = name

        def extract(self, frames):
            if self.name == 'bad':
                raise ValueError('failed')
            return np.array(list(frames))

    def frames():
        for i in range(10):
            seen.append(i)
            yield i

    monkeypatch.setattr(se, 'get_pose_estimator', Estimator)
    result, errors = se.extract_shared(frames(), ('first', 'bad', 'second'))
    assert seen == list(range(10))
    assert result['first'].tolist() == result['second'].tolist() == seen
    assert 'failed' in errors['bad']


def test_sports_process_and_finalize_use_source_frames_and_train_vocabulary(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from asl_translate import sports_extract as se

    path = tmp_path / 'sample.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24, (32, 32))
    assert writer.isOpened()
    for i in range(72):
        writer.write(np.full((32, 32, 3), i, dtype=np.uint8))
    writer.release()

    class FakeEstimator:
        def extract(self, frames):
            n = len(list(frames))
            return np.full((n, 65, 3), 0.8, dtype=np.float32)

    monkeypatch.setattr(se, 'get_pose_estimator', lambda _: FakeEstimator())
    data = {'features': {}}
    root = tmp_path / 'output'
    rows = {}
    for split in ('train', 'val', 'test'):
        row = {'SENTENCE_NAME': f'{split}_1-1-rgb_front', 'VIDEO_NAME': f'{split}-1-rgb_front',
               'VIDEO_ID': split, 'START_REALIGNED': 0.0, 'END_REALIGNED': 2.5,
               'SENTENCE': ('train words ' * 5).strip() if split == 'train' else ('unseen words ' * 5).strip()}
        result = se.process_sentence(path, row, split, root, data, ('rtmw',))
        assert result['status'] == 'complete'
        assert result['source_fps'] == 24
        assert result['source_frames'] == 61
        assert result['feature_fps'] == 12
        with np.load(se.feature_path(root, 'rtmw', split, row['SENTENCE_NAME'])) as out:
            assert len(out['points']) == 31
        rows[split] = pd.DataFrame([row])
    result = se.finalize(rows, root, ('rtmw',))
    assert result['counts'] == {'train': 1, 'val': 1, 'test': 1}
    assert set((root / 'splits/vocab.txt').read_text().split()) == {'train', 'words'}
    from asl_translate.models.train import ensure_sports_data

    (root / 'extraction_metadata.json').write_text('{}')
    paths, texts = ensure_sports_data(root, 'rtmw')
    assert paths and texts['val_1-1-rgb_front'].startswith('unseen')
    (root / 'splits/vocab.txt').write_text('corrupted\n')
    with pytest.raises(ValueError, match='artifact changed'):
        ensure_sports_data(root, 'rtmw')


def test_sports_rejects_less_than_50_source_frames(tmp_path, monkeypatch):
    from asl_translate import sports_extract as se

    monkeypatch.setattr(se, 'source_fps', lambda *_: 24.)
    monkeypatch.setattr(se, 'read_source_frames', lambda *a, **k: iter([(0, None)] * 49))
    row = {'SENTENCE_NAME': 'x_0-1-rgb_front', 'VIDEO_NAME': 'x-1-rgb_front',
           'START_REALIGNED': 0., 'END_REALIGNED': 2.}
    result = se.process_sentence(tmp_path / 'unused.mp4', row, 'train', tmp_path, {},
                                 ('rtmw',))
    assert result['status'] == 'excluded'
    assert result['source_frames'] == 49


def test_shard_runner_respects_limit_and_resumes(tmp_path, monkeypatch):
    import hashlib
    import zipfile
    from types import SimpleNamespace

    import cv2
    import huggingface_hub
    import numpy as np

    from asl_translate import sports_extract as se

    video = tmp_path / 'source.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 24, (32, 32))
    assert writer.isOpened()
    for i in range(72):
        writer.write(np.full((32, 32, 3), i, dtype=np.uint8))
    writer.release()
    raw = tmp_path / 'raw'
    raw.mkdir()
    shard = raw / 'shard.zip'
    with zipfile.ZipFile(shard, 'w') as archive:
        archive.write(video, 'video.mp4')
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()

    class Api:
        def get_paths_info(self, *args, **kwargs):
            return [SimpleNamespace(size=shard.stat().st_size,
                                    lfs=SimpleNamespace(sha256=digest))]

    class Estimator:
        def extract(self, frames):
            return np.full((len(list(frames)), 65, 3), .8, dtype=np.float32)

    monkeypatch.setattr(huggingface_hub, 'HfApi', Api)
    monkeypatch.setattr(se, 'get_pose_estimator', lambda _: Estimator())
    row = {'SENTENCE_NAME': 'clip_0-1-rgb_front', 'VIDEO_NAME': 'video-1-rgb_front',
           'VIDEO_ID': 'video', 'START_REALIGNED': 0., 'END_REALIGNED': 2.5,
           'SENTENCE': 'one two three four five six seven eight nine ten'}
    candidates = {'train': pd.DataFrame([row])}
    data = {'raw': raw, 'source_hub': {'repo': 'example/data', 'revision': 'pinned'},
            'features': {}}
    index = {'train': {'video-1-rgb_front': ['shard.zip', 'video.mp4']}}
    cache = tmp_path / 'cache'
    root = tmp_path / 'output'
    limit = shard.stat().st_size + video.stat().st_size + 100
    result = se.run(candidates, data, index, root, cache, ('rtmw',), cache_limit=limit)
    assert result['processed_videos'] == 1 and result['failures'] == []
    assert 0 < result['peak_cache_bytes'] <= limit
    assert result['cache_bytes'] == 0
    result = se.run(candidates, data, index, root, cache, ('rtmw',), cache_limit=limit)
    assert result['processed_videos'] == 0


def test_runner_prefetches_selected_video_during_processing(tmp_path, monkeypatch):
    import threading
    import zipfile

    from asl_translate import sports_extract as se

    raw = tmp_path / 'raw'
    raw.mkdir()
    with zipfile.ZipFile(raw / 'shard.zip', 'w') as archive:
        archive.writestr('one.mp4', b'a' * 10)
        archive.writestr('two.mp4', b'b' * 10)
    prefetched = threading.Event()
    copy = se.copy_video_to_cache

    def observed_copy(archive, member, cache, limit):
        path = copy(archive, member, cache, limit)
        if member == 'two.mp4':
            prefetched.set()
        return path

    def process(video, row, split, root, data, sources):
        if row['VIDEO_NAME'] == 'one':
            assert prefetched.wait(5)
        return {'status': 'complete'}

    monkeypatch.setattr(se, 'copy_video_to_cache', observed_copy)
    monkeypatch.setattr(se, 'process_sentence', process)
    rows = pd.DataFrame([{'VIDEO_NAME': 'one', 'SENTENCE_NAME': 'one'},
                         {'VIDEO_NAME': 'two', 'SENTENCE_NAME': 'two'}])
    result = se.run({'train': rows}, {'raw': raw},
                    {'train': {'one': ['shard.zip', 'one.mp4'],
                               'two': ['shard.zip', 'two.mp4']}},
                    tmp_path / 'output', tmp_path / 'cache', ('rtmw',), cache_limit=20)
    assert result['processed_videos'] == 2 and not result['failures']
    assert result['peak_cache_bytes'] == 20 and result['cache_bytes'] == 0
    monkeypatch.setattr(se, 'process_sentence', lambda *args: {'status': 'complete'})
    result = se.run({'train': rows}, {'raw': raw},
                    {'train': {'one': ['shard.zip', 'one.mp4'],
                               'two': ['shard.zip', 'two.mp4']}},
                    tmp_path / 'output2', tmp_path / 'cache2', ('rtmw',), cache_limit=10)
    assert result['processed_videos'] == 2 and not result['failures']
    assert result['peak_cache_bytes'] == 10 and result['cache_bytes'] == 0


def test_cache_lock_prevents_concurrent_extractors(tmp_path):
    from asl_translate.sports_extract import cache_lock

    with cache_lock(tmp_path), pytest.raises(RuntimeError, match='in use'), cache_lock(tmp_path):
        pass
    with cache_lock(tmp_path):
        assert (tmp_path / '.extract.lock').exists()


def test_failed_estimator_retries_without_recomputing_successful_source(tmp_path, monkeypatch):
    import numpy as np

    from asl_translate import sports_extract as se

    calls = []
    failing = {'dwpose'}

    class Estimator:
        def __init__(self, source):
            self.source = source

        def extract(self, frames):
            calls.append(self.source)
            if self.source in failing:
                raise RuntimeError('temporary failure')
            return np.ones((25, 65, 3), dtype=np.float32)

    monkeypatch.setattr(se, 'source_fps', lambda *_: 24.)
    monkeypatch.setattr(se, 'read_source_frames', lambda *args, **kwargs: iter([(0, None)] * 50))
    monkeypatch.setattr(se, 'get_pose_estimator', Estimator)
    def together(frames, sources):
        frames = list(frames)
        results, errors = {}, {}
        for source in sources:
            try:
                results[source] = Estimator(source).extract(iter(frames))
            except RuntimeError as exc:
                errors[source] = str(exc)
        return results, errors
    monkeypatch.setattr(se.RTMEstimator, 'extract_together', together)
    row = {'SENTENCE_NAME': 'x_0-1-rgb_front', 'VIDEO_NAME': 'x-1-rgb_front',
           'START_REALIGNED': 0., 'END_REALIGNED': 2.1}
    args = (tmp_path / 'video.mp4', row, 'train', tmp_path, {}, ('rtmw', 'dwpose'))
    result = se.process_sentence(*args)
    assert result['status'] == 'failed' and set(result['features']) == {'rtmw'}
    failing.clear()
    result = se.process_sentence(*args)
    assert result['status'] == 'complete'
    assert calls.count('rtmw') == 1 and calls.count('dwpose') == 2


def test_topic_download_verifies_and_does_not_replace_existing(tmp_path, monkeypatch):
    import hashlib

    from asl_translate import sports

    contents = b'id\ttopic\nexample\t1\n'
    monkeypatch.setattr(sports, 'TOPIC_FILES', {'train': 123})
    monkeypatch.setattr(sports, 'TOPIC_SHA256', {'train': hashlib.sha256(contents).hexdigest()})
    monkeypatch.setattr(sports.urllib.request, 'urlretrieve', lambda _, p: p.write_bytes(contents))
    sports.download_topics(tmp_path)
    assert (tmp_path / 'train.tsv').read_bytes() == contents
    (tmp_path / 'train.tsv').write_bytes(b'other')
    with pytest.raises(ValueError, match='differs'):
        sports.download_topics(tmp_path)
    assert (tmp_path / 'train.tsv').read_bytes() == b'other'
