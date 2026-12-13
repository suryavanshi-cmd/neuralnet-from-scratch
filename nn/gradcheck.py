"""Gradient checking: compare backprop gradients with centred finite differences.

    numerical dL/dw ~= (L(w + eps) - L(w - eps)) / (2 eps)       error O(eps^2)
    relative error  = ||analytic - numerical|| / (||analytic|| + ||numerical||)

In float64 a correct backward pass typically gives ~1e-8 or smaller; a bug gives ~1e-2+.
"""
import numpy as np

from .layers import Dense, ReLU, Sigmoid, Tanh
from .losses import MSE, SoftmaxCrossEntropy
from .model import Sequential
from .recurrent import SequenceModel


def rel_error(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-20))


def numerical_gradient(loss, w, eps=1e-5):
    """Nudge every element of w in place, re-evaluate the loss, then restore it."""
    grad = np.zeros_like(w)
    for idx in np.ndindex(w.shape):
        old = w[idx]
        w[idx] = old + eps
        plus = loss()
        w[idx] = old - eps
        minus = loss()
        w[idx] = old
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


def check_model(model, x, loss_fn, target):
    """Check every parameter of `model` and the input gradient dL/dx."""
    def loss():
        out = model.forward(x)
        return loss_fn.forward(out.reshape(-1, out.shape[-1]) if target.ndim == 1 else out, target)

    out = model.forward(x)
    loss()
    grad_out = loss_fn.backward().reshape(out.shape)
    analytic = {"input": model.backward(grad_out)}
    analytic.update({name: g.copy() for name, _, g in model.named_parameters()})
    arrays = {"input": x, **{name: p for name, p, _ in model.named_parameters()}}
    errors = {name: rel_error(analytic[name], numerical_gradient(loss, arrays[name]))
              for name in arrays}
    return {"max_rel_error": max(errors.values()), "per_param": errors}


def run_all(seed=0):
    """Small models so the O(#params) numerical loop finishes in well under a second."""
    rng = np.random.default_rng(seed)
    cases = {
        "Dense + MSE": (Sequential([Dense(4, 3, "xavier", rng)]),
                        rng.normal(size=(5, 4)), MSE(), rng.normal(size=(5, 3))),
        "MLP (ReLU, tanh, sigmoid) + softmax CE": (
            Sequential([Dense(3, 6, "he", rng), ReLU(), Dense(6, 5, "xavier", rng), Tanh(),
                        Dense(5, 4, "xavier", rng), Sigmoid(), Dense(4, 3, "xavier", rng)]),
            rng.normal(size=(6, 3)), SoftmaxCrossEntropy(), rng.integers(0, 3, 6)),
        "RNN (BPTT) + MSE": (SequenceModel("rnn", 3, 5, 2, seed=seed),
                             rng.normal(size=(6, 2, 3)), MSE(), rng.normal(size=(6, 2, 2))),
        "LSTM (BPTT) + softmax CE": (SequenceModel("lstm", 3, 5, 4, seed=seed),
                                     rng.normal(size=(6, 2, 3)), SoftmaxCrossEntropy(),
                                     rng.integers(0, 4, 12)),
    }
    results = []
    for name, (model, x, loss_fn, target) in cases.items():
        r = check_model(model, x, loss_fn, target)
        results.append({"name": name, "passed": r["max_rel_error"] < 1e-5, **r})
    return results
