import numpy as np
import pytest

pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from asl_translate.data import convert_partition


@pytest.mark.parametrize("source,count,detected_count", [("mediapipe", 49, 3), ("rtmw", 65, 65)])
def test_parquet_preserves_arrays_and_source_specific_shapes(tmp_path, source, count, detected_count):
    directory = tmp_path / "npz"
    directory.mkdir()
    points = np.arange(2 * count * 2, dtype=np.float16).reshape(2, count, 2) / 17
    detected = np.ones((2, detected_count), dtype=bool)
    values = {"points": points, "detected": detected}
    if source != "mediapipe":
        values["confidence"] = np.full((2, count), 0.5, dtype=np.float16)
    np.savez_compressed(directory / "example_12-10-rgb_front.npz", **values)
    output = tmp_path / "data.parquet"

    assert convert_partition(source, directory, output) == 1
    row = pq.read_table(output).to_pylist()[0]
    assert row["sentence_id"] == "example_12-10-rgb_front"
    assert row["signer_id"] == "10"
    assert set(row) == {"sentence_id", "signer_id", "source_fps", "fps", *values}
    assert row["source_fps"] is None and row["fps"] is None
    for key, expected in values.items():
        np.testing.assert_array_equal(np.asarray(row[key], dtype=expected.dtype), expected)


def test_sports_parquet_preserves_frame_rates_and_text(tmp_path):
    import json

    import pandas as pd

    from asl_translate.data import sha256
    from asl_translate.sports_extract import export_parquet, feature_path

    name = 'example_1-1-rgb_front'
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'status/train').mkdir(parents=True)
    (tmp_path / 'splits/train.txt').write_text(name + '\n')
    (tmp_path / 'summary.json').write_text(json.dumps({'sources': ['rtmw']}))
    path = feature_path(tmp_path, 'rtmw', 'train', name)
    path.parent.mkdir(parents=True)
    points = np.ones((25, 65, 2), dtype=np.float16)
    np.savez_compressed(path, points=points, detected=np.ones((25, 65), dtype=bool),
                        confidence=np.ones((25, 65), dtype=np.float16))
    status = {'video_name': 'example-1-rgb_front', 'signer_id': '1', 'source_fps': 24.,
              'feature_fps': 12., 'source_frames': 50, 'start': 0., 'end': 2.1,
              'features': {'rtmw': {'sha256': sha256(path)}}}
    (tmp_path / 'status/train' / f'{name}.json').write_text(json.dumps(status))
    candidates = {'train': pd.DataFrame([{'SENTENCE_NAME': name, 'SENTENCE': 'hello world'}])}
    assert export_parquet(candidates, tmp_path, ('rtmw',)) == {'rtmw/train': 1}
    row = pq.read_table(tmp_path / 'parquet/rtmw/train-00000.parquet').to_pylist()[0]
    assert (row['source_fps'], row['fps'], row['source_frames']) == (24., 12., 50)
    assert row['signer_id'] == '1' and row['text'] == 'hello world'
    np.testing.assert_array_equal(np.asarray(row['points'], dtype=np.float16), points)


def test_export_keeps_source_and_effective_frame_rates(tmp_path):
    directory = tmp_path / 'npz'
    directory.mkdir()
    np.savez_compressed(directory / 'example_1-1-rgb_front.npz',
                        points=np.zeros((2, 49, 2), dtype=np.float16),
                        detected=np.ones((2, 3), dtype=bool),
                        source_fps=np.float32(24), fps=np.float32(12))
    output = tmp_path / 'data.parquet'
    convert_partition('mediapipe', directory, output)
    row = pq.read_table(output).to_pylist()[0]
    assert row['source_fps'] == 24 and row['fps'] == 12


def test_stage_release_keeps_existing_configuration_and_adds_sports(tmp_path, monkeypatch):
    import json

    import pyarrow as pa
    import yaml

    from asl_translate.data import sha256
    from asl_translate.sports_extract import download_release, stage_release

    root, stage = tmp_path / 'results', tmp_path / 'release'
    (root / 'splits').mkdir(parents=True)
    (root / 'parquet/rtmw').mkdir(parents=True)
    for name in ('metadata.csv', 'extraction_metadata.json', 'candidate_audit.json'):
        (root / name).write_text('{}')
    for split in ('train', 'val', 'test'):
        (root / 'splits' / f'{split}.txt').write_text('example\n')
        path = root / 'landmarks/rtmw' / split / 'example.npz'
        path.parent.mkdir(parents=True)
        np.savez_compressed(path, points=np.zeros((1, 65, 2), dtype=np.float16))
        status = root / 'status' / split / 'example.json'
        status.parent.mkdir(parents=True)
        status.write_text(json.dumps({'status': 'complete',
                                      'features': {'rtmw': {'sha256': sha256(path)}}}))
        pq.write_table(pa.table({'sentence_id': ['example']}),
                       root / 'parquet/rtmw' / f'{split}-00000.parquet')
    (root / 'splits/vocab.txt').write_text('hello\n')
    artifacts = ['metadata.csv', 'splits/vocab.txt'] + [f'splits/{s}.txt' for s in ('train', 'val', 'test')]
    summary = {'sources': ['rtmw'], 'counts': {'train': 1, 'val': 1, 'test': 1},
               'artifacts': {p: sha256(root / p) for p in artifacts}}
    (root / 'summary.json').write_text(json.dumps(summary))
    card = tmp_path / 'README.md'
    card.write_text('---\nconfigs:\n- config_name: old\n---\n# Dataset\n')
    result = stage_release(root, card, stage, ('rtmw',))
    text = (stage / 'README.md').read_text()
    metadata = yaml.safe_load(text.split('---\n')[1])
    assert [c['config_name'] for c in metadata['configs']] == ['old', 'sports_rtmw']
    assert (stage / 'sports/metadata.csv').is_file()
    assert 'sports/parquet/rtmw/train-00000.parquet' in result['files']
    assert (stage / 'release-manifest.json').is_file()

    import shutil

    import huggingface_hub

    def download(_repo, **kwargs):
        shutil.copytree(stage / 'sports', kwargs['local_dir'] / 'sports')

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', download)
    target = tmp_path / 'downloaded'
    download_release('example/data', 'pinned', target, ('rtmw',), ('train', 'test'))
    assert (target / 'landmarks/rtmw/train/example.npz').exists()
    assert (target / 'landmarks/rtmw/test/example.npz').exists()
    assert not (target / 'landmarks/rtmw/val').exists()
