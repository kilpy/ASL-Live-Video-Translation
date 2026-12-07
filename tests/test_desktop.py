"""Checks for the desktop demo's input timing and model dispatch."""
import numpy as np
import pytest

from asl_translate import demo_inference


def test_video_input_samples_and_rejects_long_clips(monkeypatch):
    import threading

    from asl_translate import desktop

    class Capture:
        def __init__(self, count):
            self.count, self.released = count, False
        def isOpened(self):
            return True
        def get(self, prop):
            return 30
        def read(self):
            self.count -= 1
            return (True, np.zeros((10, 10, 3), dtype=np.uint8)) if self.count >= 0 else (False, None)
        def release(self):
            self.released = True

    capture = Capture(61)
    monkeypatch.setattr(desktop.cv2, "VideoCapture", lambda path: capture)
    frames = desktop.read_video("video.mp4", threading.Event())
    assert len(frames) == 31
    assert frames[-1][0] == 2
    assert capture.released
    capture = Capture(902)
    with pytest.raises(ValueError, match="30-second limit"):
        desktop.read_video("video.mp4", threading.Event())
    assert capture.released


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
    monkeypatch.setattr(desktop, "translate_baseline",
                        lambda frames, device, progress, details, features: ("baseline", {}))
    monkeypatch.setattr(desktop, "translate_deep",
                        lambda frames, name, device, cancel, progress, features: (name, {}))
    for name, expected in [("Baseline", "baseline"), ("DEEP (general)", "DEEP (general)"),
                           ("DEEP (sports)", "DEEP (sports)")]:
        app.translate([], name)
        assert app.events.get_nowait() == ("result", (expected, {}))


def test_landmark_overlay_draws_only_valid_points():
    from asl_translate.desktop import draw_landmarks

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = np.full((553, 3), np.nan, dtype=np.float32)
    landmarks[11, :2] = [0.2, 0.3]
    landmarks[12, :2] = [0.7, 0.3]
    landmarks[33, :2] = [0.5, 0.2]
    landmarks[511, :2] = [0.4, 0.6]
    rendered = draw_landmarks(frame, landmarks)
    assert np.any(rendered[30, 20])
    assert np.any(rendered[20, 50])
    assert np.any(rendered[60, 40])
    assert not frame.any()


def test_deep_review_uses_cropped_video_and_original_detections(tmp_path, monkeypatch):
    import json

    (tmp_path / "pose").mkdir()
    (tmp_path / "crops").mkdir()
    (tmp_path / "crops/recording.mp4").touch()
    (tmp_path / "pose/recording_pose.json").write_text(json.dumps({
        "0": {"pose_landmarks": [[[0.1, 0.2, 0.3]]],
              "face_landmarks": [[[0.4, 0.5, 0.6]]],
              "hand_landmarks": [[[0.7, 0.8, 0.9]]]},
    }))

    class Capture:
        def __init__(self):
            self.reads = 0
        def read(self):
            self.reads += 1
            return (True, np.zeros((10, 10, 3), dtype=np.uint8)) if self.reads == 1 else (False, None)
        def release(self):
            pass

    monkeypatch.setattr(demo_inference.cv2, "VideoCapture", lambda path: Capture())
    review = demo_inference.deep_review(tmp_path, 15)
    assert len(review) == 1
    _, _, points, crops = review[0]
    np.testing.assert_allclose(points[0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(points[33], [0.4, 0.5, 0.6])
    np.testing.assert_allclose(points[511], [0.7, 0.8, 0.9])
    assert np.isnan(points[532]).all()
    assert crops == (None, None, None)


def test_deep_review_only_shows_synchronized_crop_streams(tmp_path, monkeypatch):
    import json

    for folder in ("pose", "crops", "face", "hands"):
        (tmp_path / folder).mkdir()
    (tmp_path / "pose/recording_pose.json").write_text(json.dumps({"0": {}, "1": {}}))
    for name in ("crops/recording.mp4", "face/recording_face.mp4", "hands/recording_hand1.mp4"):
        (tmp_path / name).touch()

    class Capture:
        def __init__(self, path):
            self.remaining = 1 if "hand1" in path else 2
        def get(self, prop):
            return 15
        def read(self):
            if self.remaining:
                self.remaining -= 1
                return True, np.full((10, 10, 3), self.remaining + 1, dtype=np.uint8)
            return False, None
        def release(self):
            pass

    monkeypatch.setattr(demo_inference.cv2, "VideoCapture", Capture)
    review = demo_inference.deep_review(tmp_path, 15)
    assert len(review) == 2
    assert review[0][3][0].shape == (160, 160, 3)
    assert review[0][3][0][0, 0, 0] == 2
    assert review[1][3][0][0, 0, 0] == 1
    assert review[0][3][1:] == (None, None)


def test_attention_reports_peak_as_approximate_time():
    from types import SimpleNamespace

    from asl_translate.desktop import Demo

    app = Demo.__new__(Demo)
    app.attention = (SimpleNamespace(words=["hello"], attention=np.array([[0.1, 0.8, 0.1]])),
                     [0.0, 0.5, 1.0])
    app.word_selector = SimpleNamespace(current=lambda: 0)
    output = []
    app.attention_label = SimpleNamespace(set=output.append)
    app.show_attention()
    assert "0.50s" in output[0]
    assert "not a sign-to-word alignment" in output[0]


def test_camera_retries_transient_failures(monkeypatch):
    import queue
    import threading

    from asl_translate import desktop

    app = desktop.Demo.__new__(desktop.Demo)
    app.closed = threading.Event()
    app.camera_changed = threading.Event()
    app.camera = 0
    app.events = queue.Queue()
    app.lock = threading.Lock()
    app.overlay_enabled = False
    app.recording = False
    app.latest = None

    class Capture:
        def __init__(self):
            self.reads, self.released = 0, False
        def isOpened(self):
            return True
        def read(self):
            self.reads += 1
            if self.reads < 3:
                return False, None
            app.closed.set()
            return True, np.zeros((10, 10, 3), dtype=np.uint8)
        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(desktop.cv2, "VideoCapture", lambda index: capture)
    app.camera_loop()
    assert app.events.get_nowait() == ("camera", 0)
    assert app.latest is not None
    assert capture.released


def test_camera_retry_switches_device_after_failure(monkeypatch):
    import queue
    import threading

    from asl_translate import desktop

    app = desktop.Demo.__new__(desktop.Demo)
    app.closed = threading.Event()
    app.camera_changed = threading.Event()
    app.camera = 0
    app.events = queue.Queue()
    app.lock = threading.Lock()
    app.overlay_enabled = False
    app.recording = False
    released = []

    class Capture:
        def __init__(self, index):
            self.index = index
        def isOpened(self):
            return True
        def read(self):
            if self.index == 0:
                return False, None
            app.closed.set()
            return True, np.zeros((10, 10, 3), dtype=np.uint8)
        def release(self):
            released.append(self.index)

    monkeypatch.setattr(desktop, "CAMERA_READ_RETRIES", 2)
    monkeypatch.setattr(desktop.cv2, "VideoCapture", Capture)
    worker = threading.Thread(target=app.camera_loop)
    worker.start()
    kind, (index, _) = app.events.get(timeout=5)
    assert (kind, index) == ("error", 0)
    app.camera = 1
    app.camera_changed.set()
    assert app.events.get(timeout=5) == ("camera", 1)
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert released == [0, 1]


def test_camera_failure_preserves_in_progress_recording():
    import queue
    import threading
    from types import SimpleNamespace

    from asl_translate.desktop import Demo

    app = Demo.__new__(Demo)
    app.closed = threading.Event()
    app.events = queue.Queue()
    app.events.put(("error", (0, "Camera stopped")))
    app.camera = 0
    app.camera_ready = True
    app.recording = True
    app.frames = [(0.0, "captured frame")]
    app.lock = threading.Lock()
    app.latest = app.latest_overlay = None
    app.overlay_enabled = False
    app.preview = SimpleNamespace(configure=lambda **kwargs: None)
    messages = []
    app.status = SimpleNamespace(set=messages.append)
    app.root = SimpleNamespace(after=lambda *args: None)
    app.update()
    assert app.recording
    assert app.frames == [(0.0, "captured frame")]
    assert not app.camera_ready
    assert "Stop recording" in messages[0]


def test_camera_names_follow_stable_device_ids(monkeypatch):
    from asl_translate import cameras

    monkeypatch.setattr(cameras, "camera_devices", lambda: [("usb", "Webcam"), ("built-in", "FaceTime")])
    assert cameras.camera_index("built-in") == 1
    monkeypatch.setattr(cameras, "camera_devices", lambda: [("built-in", "FaceTime"), ("usb", "Webcam")])
    assert cameras.camera_index("built-in") == 0
    with pytest.raises(RuntimeError, match="no longer available"):
        cameras.camera_index("disconnected")


def test_camera_menu_uses_names_and_distinguishes_duplicates(monkeypatch):
    from types import SimpleNamespace

    from asl_translate import desktop

    app = desktop.Demo.__new__(desktop.Demo)
    app.camera = 0
    app.camera_choices = {}
    class Choice:
        value = ""
        def get(self): return self.value
        def set(self, value): self.value = value
    app.camera_choice = Choice()
    options = []
    app.camera_selector = SimpleNamespace(configure=lambda **kw: options.extend(kw["values"]))
    monkeypatch.setattr(desktop, "camera_devices", lambda: [("first", "Webcam"), ("second", "Webcam")])
    app.refresh_cameras(initial=True)
    assert options == ["Webcam", "Webcam (2)"]
    assert app.camera == "first"
    app.camera_choice.set("Webcam (2)")
    app.refresh_cameras()
    assert app.camera_choice.get() == "Webcam (2)"
    assert app.camera_choices[app.camera_choice.get()] == "second"


def test_camera_names_match_opencv_unique_id_order(monkeypatch):
    from asl_translate import cameras

    unsorted = [("z-facetime", "FaceTime HD Camera"), ("a-obs", "OBS Virtual Camera")]
    ordered = cameras.opencv_camera_order(unsorted)
    assert [name for _, name in ordered] == ["OBS Virtual Camera", "FaceTime HD Camera"]
    monkeypatch.setattr(cameras, "camera_devices", lambda: ordered)
    assert cameras.camera_index("z-facetime") == 1


def test_camera_menu_prefers_system_default_not_first_sorted_device(monkeypatch):
    from types import SimpleNamespace

    from asl_translate import desktop

    app = desktop.Demo.__new__(desktop.Demo)
    app.camera = None
    app.camera_choices = {}
    class Choice:
        value = ""
        def get(self): return self.value
        def set(self, value): self.value = value
    app.camera_choice = Choice()
    app.camera_selector = SimpleNamespace(configure=lambda **kwargs: None)
    monkeypatch.setattr(desktop, "camera_inventory", lambda: (
        [("phone", "iPhone Camera"), ("builtin", "FaceTime HD Camera")], "builtin"))
    app.refresh_cameras(initial=True)
    assert app.camera == "builtin"
    assert app.camera_choice.get() == "FaceTime HD Camera"
