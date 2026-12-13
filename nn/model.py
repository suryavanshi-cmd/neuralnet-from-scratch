"""Sequential model (an MLP is a stack of Dense + activation layers) and its training loop."""
import numpy as np

from .layers import ACTIVATIONS, Dense
from .losses import SoftmaxCrossEntropy


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        # Backprop is the chain rule applied layer by layer in reverse order.
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def named_parameters(self):
        return [(f"layer{i}.{k}", layer.params[k], layer.grads[k])
                for i, layer in enumerate(self.layers) for k in layer.params]

    def parameters(self):
        return [(p, g) for _, p, g in self.named_parameters()]

    def num_params(self):
        return int(sum(p.size for p, _ in self.parameters()))


def build_mlp(in_dim, hidden, out_dim, activation="relu", seed=0):
    """Dense -> act -> ... -> Dense(logits). He init for ReLU, Xavier for tanh/sigmoid."""
    rng = np.random.default_rng(seed)
    init = "he" if activation == "relu" else "xavier"
    layers, d = [], in_dim
    for h in hidden:
        layers += [Dense(d, h, init, rng), ACTIVATIONS[activation]()]
        d = h
    layers.append(Dense(d, out_dim, "xavier", rng))
    return Sequential(layers)


def minibatches(n, batch_size, rng):
    """Yield shuffled index arrays covering 0..n-1 once (one epoch)."""
    idx = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]


def accuracy(model, X, y):
    return float(np.mean(model.forward(X).argmax(axis=1) == y))


def fit_classifier(model, X, y, optimizer, epochs, batch_size=32, X_val=None, y_val=None, seed=0):
    """Train with mini-batch gradient descent. A generator: yields metrics after every
    epoch, which lets the API stream progress without callbacks or threads."""
    loss_fn, rng = SoftmaxCrossEntropy(), np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        total = 0.0
        for idx in minibatches(len(X), batch_size, rng):
            logits = model.forward(X[idx])                     # 1. forward pass
            total += loss_fn.forward(logits, y[idx]) * len(idx)  # 2. loss
            model.backward(loss_fn.backward())                 # 3. backprop fills grads
            optimizer.step(model.parameters())                 # 4. update weights
        metrics = {"epoch": epoch, "loss": total / len(X), "train_acc": accuracy(model, X, y)}
        if X_val is not None:
            metrics["val_acc"] = accuracy(model, X_val, y_val)
        yield metrics
