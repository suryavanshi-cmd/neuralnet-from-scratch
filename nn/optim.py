"""Optimizers. step() takes a list of (param, grad) pairs and updates params in place.

State (velocity, moments) is keyed by position in that list, so the model must always
return its parameters in the same order (ours do).
"""
import numpy as np


class SGD:
    """SGD with classical momentum: v = mu*v - lr*g ; p = p + v."""

    def __init__(self, lr=0.1, momentum=0.9):
        self.lr, self.momentum = lr, momentum
        self.velocity = {}

    def step(self, params):
        for i, (p, g) in enumerate(params):
            v = self.velocity.setdefault(i, np.zeros_like(p))
            v *= self.momentum
            v -= self.lr * g
            p += v


class Adam:
    """Adam: per-parameter step sizes from running averages of g (m) and g^2 (v)."""

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params):
        self.t += 1
        for i, (p, g) in enumerate(params):
            m = self.m.setdefault(i, np.zeros_like(p))
            v = self.v.setdefault(i, np.zeros_like(p))
            m[...] = self.beta1 * m + (1 - self.beta1) * g
            v[...] = self.beta2 * v + (1 - self.beta2) * g * g
            # Bias correction: m and v start at 0, so early averages are too small.
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def make_optimizer(name, lr):
    return {"sgd": SGD, "adam": Adam}[name](lr=lr)


def clip_grad_norm(params, max_norm):
    """Scale all grads together so their global L2 norm is at most max_norm.

    Recurrent nets can produce exploding gradients; clipping caps the step size
    without changing its direction. Returns the norm before clipping.
    """
    total = float(np.sqrt(sum(np.sum(g * g) for _, g in params)))
    if total > max_norm:
        for _, g in params:
            g *= max_norm / (total + 1e-12)
    return total
