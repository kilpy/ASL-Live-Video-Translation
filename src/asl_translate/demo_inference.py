"""Inference for recorded webcam sentences, using each model's training pipeline."""
import json
import os
import signal
import subprocess
import tempfile
import time
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from asl_translate.config import REPO_ROOT, get_device, load_config
from asl_translate.features import reduce
from asl_translate.models.infer import Translator
from asl_translate.models.shubert import SHuBERT
from asl_translate.pose import MediaPipeEstimator

MODELS = {
    "Baseline": REPO_ROOT / "models/BASELINE/full/seed_0/model.pt",
    "DEEP (general)": REPO_ROOT / "models/DEEP/full/seed_0/model.pt",
    "DEEP (sports)": REPO_ROOT / "models/DEEP/sports_ft_full/seed_0/model.pt",
}


def sample_frames(frames, fps):
    """Resample by timestamp, preserving clip duration even when camera frames are late."""
    if not frames:
        return []
    origin = frames[0][0]
    times = [timestamp - origin for timestamp, _ in frames]
    selected = []
    for index in range(int(times[-1] * fps) + 1):
        target = index / fps
        after = bisect_left(times, target)
        if after == len(times):
            after -= 1
        if after and abs(times[after - 1] - target) <= abs(times[after] - target):
            after -= 1
        selected.append((round(target * 1000), frames[after][1]))
    return selected


@lru_cache(maxsize=1)
def load_baseline(device):
    """Keep the baseline in memory between recordings."""
    model = Translator.load(MODELS["Baseline"], device)
    if model.source != "mediapipe":
        raise ValueError(f"Baseline checkpoint requires {model.source}, not MediaPipe")
    return model


def translate_baseline(frames, device="auto", progress=None, details=None, features=None):
    """Extract holistic landmarks and run the trained pose baseline."""
    start = time.monotonic()
    if progress:
        progress("Loading baseline model…")
    model = load_baseline(device)
    loaded = time.monotonic()
    if progress:
        progress("Extracting pose landmarks…")
    selected = sample_frames(frames, model.fps)
    landmarks = MediaPipeEstimator().extract(selected)
    if features:
        features([(timestamp / 1000, small_frame(frame), row)
                  for (timestamp, frame), row in zip(selected, landmarks)],
                 "Baseline: actual MediaPipe detections; face is not used by the model.")
    reduced = reduce(landmarks, model.features)
    if not reduced["detected"][:, 1:].any():
        raise ValueError("No hands detected. Keep your hands visible and try recording again.")
    extracted = time.monotonic()
    if progress:
        progress("Translating…")
    explanation = model.explain(reduced["points"], reduced["detected"])
    text = model.separator.join(explanation.words)
    if details:
        details(explanation, [timestamp / 1000 for timestamp, _ in selected])
    finished = time.monotonic()
    return text, {"load": loaded - start, "features": extracted - loaded,
                  "translate": finished - extracted}


def small_frame(frame):
    """Bound memory used to review a recording's actual preprocessing."""
    height, width = frame.shape[:2]
    return cv2.resize(frame, (640, round(height * 640 / width))) if width > 640 else frame.copy()


def deep_review(work, fps):
    """Read the signer, landmarks and face/hand crops before temporary files are removed."""
    path = work / "pose/recording_pose.json"
    video = work / "crops/recording.mp4"
    if not path.is_file() or not video.is_file():
        return []
    poses = json.loads(path.read_text())
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            row = poses.get(str(index)) or {}
            landmarks = np.full((553, 3), np.nan, dtype=np.float32)
            for key, parts in (("pose_landmarks", [slice(0, 33)]),
                               ("face_landmarks", [slice(33, 511)]),
                               ("hand_landmarks", [slice(511, 532), slice(532, 553)])):
                for points, part in zip(row.get(key) or [], parts):
                    points = np.asarray(points, dtype=np.float32)
                    count = min(len(points), part.stop - part.start)
                    if points.ndim == 2 and points.shape[1] >= 3:
                        landmarks[part.start:part.start + count] = points[:count, :3]
            frames.append((index / fps, small_frame(frame), landmarks))
            index += 1
    finally:
        capture.release()
    # A preprocessing script can skip initial frames. Only show streams that have one crop
    # per signer frame: otherwise their indices are not guaranteed to represent the same time.
    streams = []
    for crop in (work / "face/recording_face.mp4", work / "hands/recording_hand1.mp4",
                 work / "hands/recording_hand2.mp4"):
        images = []
        if crop.is_file():
            cap = cv2.VideoCapture(str(crop))
            try:
                crop_fps = cap.get(cv2.CAP_PROP_FPS)
                if np.isfinite(crop_fps) and abs(crop_fps - fps) < 0.01:
                    while True:
                        ok, image = cap.read()
                        if not ok:
                            break
                        images.append(cv2.resize(image, (160, 160)))
            finally:
                cap.release()
        streams.append(images if len(images) == len(frames) and images else None)
    return [(timestamp, frame, landmarks,
             tuple(stream[index] if stream is not None else None for stream in streams))
            for index, (timestamp, frame, landmarks) in enumerate(frames)]


def deep_assets():
    """Resolve the original SHuBERT checkout and its exact preprocessing assets."""
    local_checkout = REPO_ROOT / ".venv/shubert-source"
    root_setting = os.environ.get("ASL_SHUBERT_ROOT") or (str(local_checkout)
                                                            if local_checkout.is_dir() else None)
    if not root_setting:
        raise RuntimeError("DEEP requires the original SHuBERT preprocessing checkout. "
                           "Set ASL_SHUBERT_ROOT; see the README.")
    root = Path(root_setting).expanduser().resolve()
    python = Path(os.environ.get("ASL_SHUBERT_PYTHON", root / ".venv/bin/python")).expanduser()
    paths = {"SHuBERT Python": python, "signer crop script": root / "dataset/clips_bbox.py",
             "landmark script": root / "dataset/kpe_mediapipe.py",
             "face crop script": root / "dataset/crop_face.py",
             "hand crop script": root / "dataset/crop_hands.py",
             "body feature script": root / "features/body_features.py",
             "DINO feature script": root / "features/dinov2_features.py",
             "face DINO weights": root / "weights/face_dinov2_checkpoint.pth",
             "hand DINO weights": root / "weights/hands_dinov2_checkpoint.pth",
             "face landmarker": root / "weights/face_landmarker.task",
             "hand landmarker": root / "weights/hand_landmarker.task",
             "SHuBERT weights": REPO_ROOT / "models/shubert/shubert_state_dict.pt",
             "YOLO weights": REPO_ROOT / "models/yolov8n.pt"}
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing DEEP preprocessing assets:\n" + "\n".join(missing))
    return root, python, paths


@lru_cache(maxsize=1)
def load_deep(name, device):
    """Load one DEEP checkpoint and the shared SHuBERT model."""
    from transformers import ByT5Tokenizer

    from asl_translate.models.deep import build_model

    cfg = load_config("DEEP")
    enc, dec = cfg["encoder"], cfg["decoder"]
    run_dir = MODELS[name].parent
    settings = json.loads((run_dir / "build.json").read_text())
    dec = {**dec, "checkpoint": settings.pop("checkpoint", dec["checkpoint"])}
    local_config = REPO_ROOT / "models/byt5-small"
    if (local_config / "config.json").is_file():
        dec["checkpoint"] = str(local_config)
    target = get_device(device)
    model = build_model(enc, dec, settings, pretrained=False)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    model.to(target).eval()
    tokenizer = ByT5Tokenizer()
    shubert = SHuBERT.from_checkpoint(str(REPO_ROOT / "models/shubert/shubert_state_dict.pt"))
    shubert = shubert.eval().to(target)
    return cfg, dec, target, model, tokenizer, shubert


def run_preprocessing(cmd, env, cancel=None):
    """Run the external pipeline, cancelling its process group when the window closes."""
    with tempfile.TemporaryFile(mode="w+") as log:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        while process.poll() is None:
            if cancel is not None and cancel.wait(0.2):
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise RuntimeError("Processing cancelled")
            if cancel is None:
                time.sleep(0.2)
        log.seek(0)
        output = log.read()
    if process.returncode:
        raise RuntimeError("SHuBERT preprocessing failed:\n" + output[-3000:])
    return output


def translate_deep(frames, name, device="auto", cancel=None, progress=None, features=None):
    """Run original preprocessing, SHuBERT, and the selected trained DEEP decoder."""
    from asl_translate.models.deep import beam_translate

    start = time.monotonic()
    root, python, paths = deep_assets()
    if progress:
        progress(f"Loading {name} and SHuBERT…")
    cfg, dec, target, model, tokenizer, shubert = load_deep(name, device)
    if cancel is not None and cancel.is_set():
        raise RuntimeError("Processing cancelled")
    loaded = time.monotonic()
    if progress:
        progress("Extracting signer, face, hand, and body features…")
    fps = cfg["data"]["shubert_clip_fps"]
    selected = sample_frames(frames, fps)
    with tempfile.TemporaryDirectory(prefix="asl-demo-") as tmp:
        tmp = Path(tmp)
        clips = tmp / "clips"
        clips.mkdir()
        h, w = selected[0][1].shape[:2]
        writer = cv2.VideoWriter(str(clips / "recording.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("Could not create temporary video for DEEP preprocessing")
        try:
            for _, frame in selected:
                writer.write(frame)
        finally:
            writer.release()
        work = tmp / "work"
        pipeline = REPO_ROOT / "cluster/shubert/run_shubert_pipeline.py"
        cmd = [str(python), str(pipeline), "--clips", str(clips), "--work", str(work),
               "--steps", "1-6", "--shubert", str(paths["SHuBERT weights"]),
               "--dino_face", str(paths["face DINO weights"]),
               "--dino_hand", str(paths["hand DINO weights"]),
               "--face_task", str(paths["face landmarker"]),
               "--hand_task", str(paths["hand landmarker"]), "--yolo", str(paths["YOLO weights"])]
        env = {**os.environ, "ASL_SHUBERT_ROOT": str(root), "ASL_SHUBERT_LOCAL": "1",
               "ASL_SHUBERT_DEVICE": str(target), "YOLO_VERBOSE": "False"}
        if (root / "dinov2/hubconf.py").is_file():
            env["ASL_DINOV2_ROOT"] = str(root / "dinov2")
        shim = root / "decord_shim"
        if not shim.is_dir():
            shim = REPO_ROOT / "cluster/shubert/decord_shim"
        env["PYTHONPATH"] = str(shim) + os.pathsep + env.get("PYTHONPATH", "")
        output = run_preprocessing(cmd, env, cancel)
        if features:
            review = deep_review(work, fps)
            if review:
                features(review, "DEEP: detections on the actual signer crop (first face and two hands "
                         "shown). The pipeline selects detections to make face and hand image crops.")
        parts = [("dino_face", "_face"), ("dino_lhand", "_hand1"),
                 ("dino_rhand", "_hand2"), ("body", "_pose")]
        inputs = []
        for folder, suffix in parts:
            path = work / folder / f"recording{suffix}.npy"
            if not path.is_file():
                raise RuntimeError(f"SHuBERT preprocessing did not produce {path.name}. "
                                   f"Check signer visibility.\n{output[-1000:]}")
            inputs.append(torch.from_numpy(np.load(path)).float()[None].to(target))
        with torch.no_grad():
            layers = torch.stack(shubert(*inputs)["layer_results"]).squeeze(1)
        max_frames = cfg["training"]["max_frames"]
        if layers.shape[1] > max_frames:
            keep = np.linspace(0, layers.shape[1] - 1, max_frames).astype(int)
            layers = layers[:, keep]
        extracted = time.monotonic()
        if progress:
            progress("Translating…")
        padding = torch.zeros((1, layers.shape[1]), dtype=torch.bool, device=target)
        with torch.no_grad():
            ids, _ = beam_translate(model, layers[None], padding,
                                    dec["training"]["max_bytes"], 4, 10)[0]
        text = tokenizer.decode(ids, skip_special_tokens=True)
    finished = time.monotonic()
    return text, {"load": loaded - start, "features": extracted - loaded,
                  "translate": finished - extracted}
