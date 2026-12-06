import argparse

import numpy as np

from asl_translate.models.export import demo_state_dict
from asl_translate.models.research import OP_POSE, as_mediapipe, build


def test_openpose_maps_to_mediapipe_layout_and_rate():
    t = 30
    points = np.arange(t * 67 * 2, dtype=np.float32).reshape(t, 67, 2)
    detected = np.zeros((t, 67), dtype=bool)
    detected[:, 46:67] = True  # only the right hand is seen
    mapped, flags = as_mediapipe(points, detected, fps_in=15, fps_out=12)
    assert mapped.shape == (24, 49, 2) and flags.shape == (24, 3)
    assert flags[:, 2].all() and not flags[:, :2].any()  # pose, left hand, right hand
    np.testing.assert_array_equal(mapped[0, :7], points[0, OP_POSE])
    np.testing.assert_array_equal(mapped[0, 7], points[0, 25])   # left hand wrist
    np.testing.assert_array_equal(mapped[0, 28], points[0, 46])  # right hand wrist


def test_export_renames_to_demo_names_and_drops_training_heads():
    args = argparse.Namespace(encoder="gru", decoder="scratch", d_model=32, gru_hidden=16,
                              enc_layers=2, dropout=0.0, dec_layers=1, heads=2, ff=64,
                              max_tokens=8, label_smoothing=0.0, source="mediapipe",
                              rec=1.0, nce=1.0, ae=0.0, ce=1.0)
    model = build(args, 101, ["<pad>", "<bos>", "<eos>", "<unk>", "hi"])
    state = demo_state_dict(model.state_dict())
    assert "encoder.proj.0.weight" in state and "encoder.gru.weight_ih_l0" in state
    assert {"decoder.embed.weight", "decoder.position.weight", "decoder.head.weight"} <= set(state)
    assert any(k.startswith("decoder.stack.layers.0.") for k in state)
    assert not any(k.startswith(("text_encoder", "pose_", "query", "to_latent")) for k in state)
