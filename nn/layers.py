"""Feed-forward building blocks: weight initialisation, Dense layer and activations.

Every layer follows one small contract:
    forward(x)  -> output   (caches whatever backward will need)
    backward(g) -> dL/dx    (g is dL/d(output); fills self.grads)
Parameters live in self.params and their gradients in self.grads under the same key,
so an optimizer can update any layer without knowing what kind of layer it is.
"""
import numpy as np


def xavier_init(fan_in, fan_out, rng):
    """Glorot/Xavier: Var(W) = 2/(fan_in+fan_out) keeps signal variance stable for tanh/sigmoid."""
    return rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), size=(fan_in, fan_out))


def he_init(fan_in, fan_out, rng):
    """He/Kaiming: Var(W) = 2/fan_in makes up for ReLU zeroing roughly half the units."""
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))


INITS = {"xavier": xavier_init, "he": he_init}


def sigmoid(x):
    """Numerically stable logistic function: exp(-|x|) can never overflow."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def softmax(z, axis=-1):
    """Subtracting the row max leaves softmax unchanged but prevents exp() overflow."""
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class Layer:
    def __init__(self):
        self.params, self.grads = {}, {}

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad_out):
        raise NotImplementedError


class Dense(Layer):
    """Fully connected layer: y = x @ W + b with x: (batch, in_dim) -> y: (batch, out_dim)."""

    def __init__(self, in_dim, out_dim, init="he", rng=None):
        super().__init__()
        rng = rng if rng is not None else np.random.default_rng()
        self.params = {"W": INITS[init](in_dim, out_dim, rng), "b": np.zeros(out_dim)}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out):
        # Chain rule for y = xW + b. Writing with [...] keeps the same grad arrays alive.
        self.grads["W"][...] = self.x.T @ grad_out  # (in, batch) @ (batch, out): sums over batch
        self.grads["b"][...] = grad_out.sum(axis=0)
        return grad_out @ self.params["W"].T  # dL/dx, passed to the previous layer


class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_out):
        return grad_out * self.mask  # gradient is 1 where the unit was active, else 0


class Tanh(Layer):
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad_out):
        return grad_out * (1.0 - self.out ** 2)  # d tanh(x)/dx = 1 - tanh(x)^2


class Sigmoid(Layer):
    def forward(self, x):
        self.out = sigmoid(x)
        return self.out

    def backward(self, grad_out):
        return grad_out * self.out * (1.0 - self.out)  # s'(x) = s(x)(1 - s(x))


ACTIVATIONS = {"relu": ReLU, "tanh": Tanh, "sigmoid": Sigmoid}
