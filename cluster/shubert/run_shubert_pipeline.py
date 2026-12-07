"""Run SHuBERT's preprocessing and inference on a folder of sentence clips, without SLURM.

Chains SHuBERT's own scripts, unchanged apart from the device patches, so features match
what the model was trained on:

  1. dataset/clips_bbox.py     crop the signer with YOLOv8         -> crops/<name>.mp4
  2. dataset/kpe_mediapipe.py  MediaPipe landmarks                 -> pose/<name>_pose.json
  3. dataset/crop_face.py      blurred face crop                   -> face/<name>_face.mp4
  4. dataset/crop_hands.py     hand crops                          -> hands/<name>_hand{1,2}.mp4
  5. features/body_features.py 7 upper-body points, normalized     -> body/<name>_pose.npy
  6. features/dinov2_features.py  DINOv2 face / hand features      -> dino_*/<name>_*.npy
  7. features/shubert_inference.py  SHuBERT layer outputs (L, T, 768) -> shubert/<name>.npy

Run from the SHuBERT repository root, in the SHuBERT environment (PYTHONPATH set as in step 2):

    python run_shubert_pipeline.py --clips ~/asl/data/interim/clips/val \
        --work ~/asl/data/interim/shubert_work/val --limit 1 \
        --shubert weights/checkpoint_836_400000.pt \
        --dino_face weights/<face dino>.pth --dino_hand weights/<hand dino>.pth \
        --face_task weights/face_landmarker.task --hand_task weights/hand_landmarker.task

Each step skips outputs that already exist, so the command can be rerun to resume.

--steps runs a subset, e.g. --steps 1-5 (CPU-heavy: crops and landmarks) on a CPU job array,
then --steps 6 (DINOv2) on GPUs. Step 7 needs fairseq; with the PyTorch port, skip it and run
asl_translate.shubert_features in the project environment instead.

To use more CPU cores, run several copies at once, each on its own shard of the clips:
    python run_shubert_pipeline.py ... --shard 0 --num_shards 4   (and 1, 2, 3 in other terminals)
Each shard processes every num_shards-th clip and writes its own list and problem files.
"""
import argparse
import gzip
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(os.environ.get("ASL_SHUBERT_ROOT", Path(__file__).resolve().parent)).resolve()
BIG = 10**9  # one batch containing every file, and no time limit


def write_list(paths: list[Path], out: Path) -> Path:
    """Write the gzipped pickle list format SHuBERT's scripts read."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(out, "wb") as f:
        f.write(pickle.dumps([str(p) for p in paths], protocol=0))
    return out


def run(step: str, script: str, *args) -> None:
    """Run one SHuBERT script with the current interpreter and stop on failure."""
    start = time.time()
    print(f"\n=== {step}", flush=True)
    source = REPO / script
    if script == "features/dinov2_features.py" and os.environ.get("ASL_SHUBERT_LOCAL"):
        # Upstream hard-codes CUDA for DINO; keep its transforms and weights but use MPS/CPU.
        code = source.read_text()
        code = code.replace('torch.device("cuda" if torch.cuda.is_available() else "cpu")',
                            'torch.device(os.environ.get("ASL_SHUBERT_DEVICE", "cpu"))')
        code = code.replace('.cuda()', '.to(device)').replace(".to('cuda')", ".to(device)")
        if os.environ.get("ASL_DINOV2_ROOT"):
            code = code.replace("torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_reg',",
                                "torch.hub.load(os.environ['ASL_DINOV2_ROOT'], 'dinov2_vits14_reg', "
                                "source='local',")
        with tempfile.TemporaryDirectory(prefix="asl-dino-") as tmp:
            patched = Path(tmp) / source.name
            patched.write_text(code)
            subprocess.run([sys.executable, str(patched), *map(str, args)], check=True,
                           cwd=source.parent)
    else:
        cmd = [sys.executable, str(source), *map(str, args)]
        subprocess.run(cmd, check=True, cwd=source.parent)
    print(f"--- {step}: {time.time() - start:.1f} s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", type=Path, required=True, help="folder of <SENTENCE_NAME>.mp4")
    p.add_argument("--work", type=Path, required=True, help="folder for all intermediate outputs")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shubert", type=Path, required=True)
    p.add_argument("--dino_face", type=Path, required=True)
    p.add_argument("--dino_hand", type=Path, required=True)
    p.add_argument("--face_task", type=Path, required=True)
    p.add_argument("--hand_task", type=Path, required=True)
    p.add_argument("--yolo", default="yolov8n.pt", help="downloaded automatically if missing")
    p.add_argument("--shard", type=int, default=0, help="which shard to run (0-based)")
    p.add_argument("--num_shards", type=int, default=1, help="total number of parallel shards")
    p.add_argument("--steps", default="1-7", help="steps to run, e.g. 1-5, 6, or 1-7")
    a = p.parse_args()
    lo, _, hi = a.steps.partition("-")
    steps = set(range(int(lo), int(hi or lo) + 1))

    clips = sorted(a.clips.expanduser().resolve().glob("*.mp4"))[a.shard :: a.num_shards][: a.limit]
    if not clips:
        raise SystemExit(f"No .mp4 clips in {a.clips}")
    w = a.work.expanduser().resolve()
    d = {k: w / k for k in ("lists", "crops", "pose", "stats", "face", "hands", "body",
                            "dino_face", "dino_lhand", "dino_rhand", "shubert")}
    for path in d.values():
        path.mkdir(parents=True, exist_ok=True)
    tag = f"_shard{a.shard}" if a.num_shards > 1 else ""  # keeps parallel shards' files apart
    problems = w / f"problems{tag}.txt"
    problems.touch()
    names = [c.stem for c in clips]
    print(f"shard {a.shard + 1} of {a.num_shards}: {len(clips)} clips -> {w}")

    # SHuBERT's scripts build output paths as f"{dir}{name}", so directories end with "/".
    def slash(path: Path) -> str:
        return f"{path}/"

    if 1 in steps:
      run("1 signer crop (YOLOv8)", "dataset/clips_bbox.py", "--index", 0, "--batch_size", BIG,
        "--files_list", write_list(clips, d["lists"] / f"clips{tag}.list"),
        "--output_clips_directory", d["crops"], "--problem_file_path", problems,
        "--yolo_model_path", a.yolo)

    crops = [d["crops"] / f"{n}.mp4" for n in names if (d["crops"] / f"{n}.mp4").exists()]
    crop_list = write_list(crops, d["lists"] / f"crops{tag}.list")
    if 2 in steps:
      run("2 MediaPipe landmarks", "dataset/kpe_mediapipe.py", "--index", 0, "--batch_size", BIG,
        "--pose_path", slash(d["pose"]), "--stats_path", slash(d["stats"]), "--time_limit", BIG,
        "--files_list", crop_list, "--problem_file_path", problems,
        "--face_model_path", a.face_task.resolve(), "--hand_model_path", a.hand_task.resolve())

    if 3 in steps:
      run("3 face crops", "dataset/crop_face.py", "--index", 0, "--batch_size", BIG,
        "--time_limit", BIG, "--files_list", crop_list, "--problem_file_path", problems,
        "--pose_path", slash(d["pose"]), "--face_path", slash(d["face"]))
    if 4 in steps:
      run("4 hand crops", "dataset/crop_hands.py", "--index", 0, "--batch_size", BIG,
        "--time_limit", BIG, "--files_list", crop_list, "--problem_file_path", problems,
        "--pose_path", slash(d["pose"]), "--hand_path", slash(d["hands"]))

    poses = [d["pose"] / f"{n}_pose.json" for n in names if (d["pose"] / f"{n}_pose.json").exists()]
    if 5 in steps:
      run("5 body features", "features/body_features.py", "--index", 0, "--batch_size", BIG,
        "--time_limit", BIG, "--files_list", write_list(poses, d["lists"] / f"pose{tag}.list"),
        "--pose_features_path", slash(d["body"]))

    streams = [("face", "_face", d["face"], a.dino_face, d["dino_face"]),
               ("left hand", "_hand1", d["hands"], a.dino_hand, d["dino_lhand"]),
               ("right hand", "_hand2", d["hands"], a.dino_hand, d["dino_rhand"])]
    for label, suffix, folder, ckpt, out in (streams if 6 in steps else []):
        videos = [folder / f"{n}{suffix}.mp4" for n in names
                  if (folder / f"{n}{suffix}.mp4").exists()]
        run(f"6 DINOv2 {label}", "features/dinov2_features.py", "--index", 0,
            "--batch_size", BIG, "--time_limit", BIG,
            "--files_list", write_list(videos, d["lists"] / f"dino{suffix}{tag}.list"),
            "--output_folder", out, "--dino_path", ckpt.resolve())

    # One row per clip: face, left hand, right hand, body. crop_hands.py writes the left
    # hand as _hand1 and the right as _hand2 (the order select_hands returns them).
    rows, missing = [], []
    for n in names:
        parts = [d["dino_face"] / f"{n}_face.npy", d["dino_lhand"] / f"{n}_hand1.npy",
                 d["dino_rhand"] / f"{n}_hand2.npy", d["body"] / f"{n}_pose.npy"]
        if all(x.exists() for x in parts):
            rows.append("\t".join(map(str, parts)))
        else:
            missing.append(n)
    if missing:
        print(f"\n{len(missing)} clips missing an input stream (see {problems}): {missing[:5]}")
    csv_path = d["lists"] / f"shubert{tag}.csv"
    csv_path.write_text("\n".join(rows) + "\n")
    if 7 not in steps:
        print("\nStep 7 skipped; run asl_translate.shubert_features for SHuBERT features")
        return
    run("7 SHuBERT", "features/shubert_inference.py", "--index", 0, "--batch_size", BIG,
        "--csv_path", csv_path, "--checkpoint_path", a.shubert.resolve(),
        "--output_dir", d["shubert"])

    done = [n for n in names if (d["shubert"] / f"{n}.npy").exists()]
    print(f"\nDone: {len(done)} of {len(clips)} clips in this shard have SHuBERT features "
          f"in {d['shubert']}")


if __name__ == "__main__":
    main()
