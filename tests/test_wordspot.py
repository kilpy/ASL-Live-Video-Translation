import numpy as np
import torch

from asl_translate.models.wordspot import Spotter, auroc, bag, build_lemmas, per_word


def test_auroc_perfect_random_and_ties():
    pos = np.array([True, True, False, False])
    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), pos) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), pos) == 0.0
    assert auroc(np.ones(4), pos) == 0.5
    assert np.isnan(auroc(np.ones(4), np.zeros(4, dtype=bool)))


def test_bag_folds_plurals_and_drops_stopwords():
    lemma = build_lemmas(["the hook", "two hooks", "kicking a kick", "you want to swim"])
    assert bag("You want the hooks and kicking", lemma) == {"hook", "kick"}


def test_spotter_pooling_ignores_padding_and_fires_on_short_clips():
    torch.manual_seed(0)
    model = Spotter(in_dim=6, n_words=4, d=16).eval()
    x = torch.randn(1, 20, 6)
    padded = torch.cat([x, torch.randn(1, 30, 6) * 100], 1)
    pad = torch.zeros(1, 50, dtype=torch.bool)
    pad[:, 20:] = True
    with torch.no_grad():
        a = model(x, torch.zeros(1, 20, dtype=torch.bool))
        b = model(padded, pad)
    assert torch.allclose(a, b, atol=1e-4)


def test_per_word_recall_at_5():
    scores = np.tile(np.arange(6, dtype=float), (2, 1))  # word 5 always top, word 0 never
    labels = np.array([[1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]], dtype=bool)
    df = per_word(scores, labels, list("abcdef")).set_index("word")
    assert df.loc["f", "recall@5"] == 1.0 and df.loc["a", "recall@5"] == 0.0
    assert df.loc["f", "false@5"] == 1.0
