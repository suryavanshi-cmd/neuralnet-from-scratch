"""Loss functions. forward() returns a scalar loss, backward() returns dL/d(prediction)."""
import numpy as np

from .layers import softmax


class MSE:
    """Mean squared error over every element: L = mean((pred - target)^2)."""

    def forward(self, pred, target):
        self.diff = pred - target
        return float(np.mean(self.diff ** 2))

    def backward(self):
        return 2.0 * self.diff / self.diff.size


class SoftmaxCrossEntropy:
    """Softmax + negative log-likelihood, fused.

    logits: (N, C), labels: (N,) integer class ids.
    Fusing them gives the famously simple gradient dL/dz = (softmax(z) - onehot(y)) / N
    and avoids dividing by tiny probabilities.
    """

    def forward(self, logits, labels):
        self.probs = softmax(logits)
        self.labels = labels
        picked = self.probs[np.arange(len(labels)), labels]
        return float(-np.mean(np.log(picked + 1e-12)))

    def backward(self):
        n = len(self.labels)
        grad = self.probs.copy()
        grad[np.arange(n), self.labels] -= 1.0
        return grad / n
