"""Checks for the desktop demo's input timing and model dispatch."""
import numpy as np
import pytest

from asl_translate import demo_inference


def test_sampling_preserves_duration_when_camera_is_slow():
    frames = [(0.0, "first"), (0.11, "second"), (0.20, "third")]
    sampled = demo_inference.sample_frames(frames, 15)
    assert [timestamp for timestamp, _ in sampled] == [0, 67, 133, 200]
    assert [frame for _, frame in sampled] == ["first", "second", "second", "third"]
    assert demo_inference.sample_frames([], 15) == []


def test_baseline_rejects_recording_without_hands(monkeypatch):
    class Model:
        source = "mediapipe"
        fps = 15
        features = None

    class Estimator:
        def extract(self, frames):
            return np.zeros((len(frames), 553, 3))

    monkeypatch.setattr(demo_inference, "load_baseline", lambda *args: Model())
    monkeypatch.setattr(demo_inference, "MediaPipeEstimator", Estimator)
    monkeypatch.setattr(demo_inference, "reduce", lambda *args: {
        "points": np.zeros((2, 49, 2)), "detected": np.zeros((2, 3), dtype=bool)})
    with pytest.raises(ValueError, match="No hands detected"):
        demo_inference.translate_baseline([(0, None), (0.1, None)])


def test_deep_reports_missing_preprocessing_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("ASL_SHUBERT_ROOT", raising=False)
    monkeypatch.setattr(demo_inference, "REPO_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="ASL_SHUBERT_ROOT"):
        demo_inference.translate_deep([(0, None)], "DEEP (general)")


def test_decord_shim_returns_rgb(monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "cluster/shubert/decord_shim/decord/__init__.py"
    spec = importlib.util.spec_from_file_location("decord_test", path)
    decord = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decord)

    class Capture:
        def isOpened(self):
            return True

        def get(self, prop):
            return 1

        def set(self, prop, value):
            pass

        def read(self):
            return True, np.array([[[10, 20, 30]]], dtype=np.uint8)

    monkeypatch.setattr(decord.cv2, "VideoCapture", lambda path: Capture())
    assert decord.VideoReader("clip.mp4")[0].asnumpy().tolist() == [[[30, 20, 10]]]


def test_closing_demo_cancels_preprocessing():
    import os
    import sys
    import threading
    import time

    cancel = threading.Event()
    timer = threading.Timer(0.2, cancel.set)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="cancelled"):
            demo_inference.run_preprocessing([sys.executable, "-c", "import time; time.sleep(30)"],
                                             os.environ.copy(), cancel)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 5


def test_deep_respects_untied_byt5_output_head(tmp_path):
    import json

    from asl_translate.models.deep import build_model

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "t5", "vocab_size": 32, "d_model": 16, "d_kv": 4, "d_ff": 32,
        "num_layers": 1, "num_decoder_layers": 1, "num_heads": 2,
        "tie_word_embeddings": False,
    }))
    enc = {"layers": 2, "dim": 8, "dropout": 0.0}
    model = build_model(enc, {"checkpoint": str(tmp_path)}, {"lora": None}, pretrained=False)
    assert model.t5.shared.weight.data_ptr() != model.t5.lm_head.weight.data_ptr()


def test_model_selection_dispatches_to_selected_checkpoint(monkeypatch):
    import queue
    import threading

    from asl_translate import desktop

    app = desktop.Demo.__new__(desktop.Demo)
    app.events = queue.Queue()
    app.closed = threading.Event()
    app.device = "cpu"
    monkeypatch.setattr(desktop, "translate_baseline", lambda frames, device, progress: ("baseline", {}))
    monkeypatch.setattr(desktop, "translate_deep", lambda frames, name, device, cancel, progress: (name, {}))
    for name, expected in [("Baseline", "baseline"), ("DEEP (general)", "DEEP (general)"),
                           ("DEEP (sports)", "DEEP (sports)")]:
        app.translate([], name)
        assert app.events.get_nowait() == ("result", (expected, {}))
