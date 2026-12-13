"""Tests: shapes, gradient checks, and that training actually learns."""
import numpy as np
import pytest

from nn import Adam, SGD, Dense, SequenceModel, build_mlp, fit_classifier, softmax
from nn.datasets import make_dataset
from nn.gradcheck import run_all
from nn.recurrent import gradient_flow
from nn.tasks import load_corpus, sample_text, train_char


def test_dense_and_mlp_shapes():
    rng = np.random.default_rng(0)
    layer = Dense(4, 3, rng=rng)
    x = rng.normal(size=(8, 4))
    assert layer.forward(x).shape == (8, 3)
    assert layer.backward(np.ones((8, 3))).shape == (8, 4)
    assert layer.grads["W"].shape == (4, 3) and layer.grads["b"].shape == (3,)
    mlp = build_mlp(2, [16, 16], 3)
    assert mlp.forward(rng.normal(size=(5, 2))).shape == (5, 3)
    assert mlp.backward(np.ones((5, 3))).shape == (5, 2)


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_recurrent_shapes(cell):
    model = SequenceModel(cell, input_dim=3, hidden_dim=7, output_dim=2)
    x = np.random.default_rng(0).normal(size=(10, 4, 3))  # (T, B, D)
    out = model.forward(x)
    assert out.shape == (10, 4, 2)
    assert model.backward(np.ones_like(out)).shape == x.shape
    for p, g in model.parameters():
        assert p.shape == g.shape


def test_softmax_is_stable_for_large_logits():
    p = softmax(np.array([[1000.0, 1001.0, 1002.0]]))
    assert np.all(np.isfinite(p)) and np.isclose(p.sum(), 1.0)


@pytest.mark.parametrize("case", run_all(), ids=lambda c: c["name"])
def test_gradient_check(case):
    assert case["max_rel_error"] < 1e-5, case["per_param"]


@pytest.mark.parametrize("opt", [SGD(lr=0.1, momentum=0.9), Adam(lr=0.1)])
def test_optimizers_minimise_quadratic(opt):
    p = np.zeros(3)
    for _ in range(300):
        opt.step([(p, 2 * (p - 3.0))])  # gradient of ||p - 3||^2
    assert np.allclose(p, 3.0, atol=1e-2)


@pytest.mark.parametrize("dataset,noise", [("spirals", 0.2), ("moons", 0.1)])
def test_mlp_reaches_95_percent(dataset, noise):
    X, y, Xv, yv = make_dataset(dataset, 600, noise, seed=0)
    model = build_mlp(2, [32, 32], int(y.max()) + 1, "relu", seed=0)
    *_, last = fit_classifier(model, X, y, Adam(0.01), 150, 32, Xv, yv)
    assert last["train_acc"] > 0.95 and last["val_acc"] > 0.95, last


def test_lstm_char_loss_decreases():
    text, vocab = load_corpus()
    model = SequenceModel("lstm", len(vocab), 32, len(vocab), seed=0)
    hist = [m["loss"] for m in train_char(model, Adam(0.01), vocab.encode(text), vocab, epochs=4, iters=20)]
    assert hist[-1] < 0.8 * hist[0], hist
    assert sample_text(model, vocab, "The ", 20, 0.8, seed=0).startswith("The ")


def test_gradient_flow_vanishes_for_small_recurrent_weights():
    small = gradient_flow("rnn", seq_len=30, rnn_scale=0.5)
    assert small[0] < 1e-6 * small[-1]
