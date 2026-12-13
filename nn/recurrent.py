"""Recurrent layers (vanilla RNN, LSTM) with backpropagation through time (BPTT).

Shapes: x is (T, B, D) = (time steps, batch, features); hidden states are (T, B, H).
forward() unrolls the cell over T steps and caches every step; backward() walks the
same steps in reverse, summing weight gradients over time because the weights are shared.
The initial state is treated as a constant (truncated BPTT), so no gradient flows into it.
"""
import numpy as np

from .layers import Dense, Layer, sigmoid, xavier_init


class RNN(Layer):
    """h_t = tanh(x_t Wx + h_{t-1} Wh + b)."""

    def __init__(self, input_dim, hidden_dim, rng=None):
        super().__init__()
        rng = rng if rng is not None else np.random.default_rng()
        self.hidden_dim = hidden_dim
        self.params = {"Wx": xavier_init(input_dim, hidden_dim, rng),
                       "Wh": xavier_init(hidden_dim, hidden_dim, rng),
                       "b": np.zeros(hidden_dim)}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

    def initial_state(self, batch):
        return np.zeros((batch, self.hidden_dim))

    def forward(self, x, state=None):
        Wx, Wh, b = self.params["Wx"], self.params["Wh"], self.params["b"]
        h = self.initial_state(x.shape[1]) if state is None else state
        self.x, self.hs = x, [h]  # hs[t] is h_{t-1}, hs[t+1] is h_t
        for t in range(x.shape[0]):
            h = np.tanh(x[t] @ Wx + h @ Wh + b)
            self.hs.append(h)
        self.state = h  # lets callers continue the sequence (used for text sampling)
        return np.stack(self.hs[1:])

    def backward(self, dhs):
        Wx, Wh = self.params["Wx"], self.params["Wh"]
        for g in self.grads.values():
            g[...] = 0.0  # gradients accumulate over time steps
        dx, dh_next = np.zeros_like(self.x), np.zeros_like(self.hs[0])
        self.dh_norms = np.zeros(len(dhs))  # ||dL/dh_t||, used to visualise vanishing gradients
        for t in reversed(range(len(dhs))):
            dh = dhs[t] + dh_next               # from the output at t + from the future
            self.dh_norms[t] = np.linalg.norm(dh)
            h, h_prev = self.hs[t + 1], self.hs[t]
            da = dh * (1.0 - h ** 2)            # back through tanh
            self.grads["Wx"] += self.x[t].T @ da
            self.grads["Wh"] += h_prev.T @ da
            self.grads["b"] += da.sum(axis=0)
            dx[t] = da @ Wx.T
            dh_next = da @ Wh.T                 # repeated multiplication by Wh: vanishing/exploding
        return dx


class LSTM(Layer):
    """LSTM with the four gates computed in one matmul, columns ordered [i, f, o, g].

    i, f, o = sigmoid(...)   input, forget, output gates
    g       = tanh(...)      candidate cell values
    c_t = f * c_{t-1} + i * g      (additive memory path -> gradients survive longer)
    h_t = o * tanh(c_t)
    """

    def __init__(self, input_dim, hidden_dim, rng=None):
        super().__init__()
        rng = rng if rng is not None else np.random.default_rng()
        H = self.hidden_dim = hidden_dim
        b = np.zeros(4 * H)
        b[H:2 * H] = 1.0  # forget-gate bias 1: remember by default early in training
        self.params = {"Wx": xavier_init(input_dim, 4 * H, rng),
                       "Wh": xavier_init(H, 4 * H, rng), "b": b}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

    def initial_state(self, batch):
        return np.zeros((batch, self.hidden_dim)), np.zeros((batch, self.hidden_dim))

    def forward(self, x, state=None):
        Wx, Wh, b, H = self.params["Wx"], self.params["Wh"], self.params["b"], self.hidden_dim
        h, c = self.initial_state(x.shape[1]) if state is None else state
        self.x, self.cache, hs = x, [], []
        for t in range(x.shape[0]):
            a = x[t] @ Wx + h @ Wh + b
            i, f, o = sigmoid(a[:, :H]), sigmoid(a[:, H:2 * H]), sigmoid(a[:, 2 * H:3 * H])
            g = np.tanh(a[:, 3 * H:])
            h_prev, c_prev = h, c
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            self.cache.append((h_prev, c_prev, i, f, o, g, tc))
            hs.append(h)
        self.state = (h, c)
        return np.stack(hs)

    def backward(self, dhs):
        Wx, Wh = self.params["Wx"], self.params["Wh"]
        for grad in self.grads.values():
            grad[...] = 0.0
        dx = np.zeros_like(self.x)
        dh_next, dc_next = np.zeros_like(dhs[0]), np.zeros_like(dhs[0])
        self.dh_norms = np.zeros(len(dhs))
        for t in reversed(range(len(dhs))):
            h_prev, c_prev, i, f, o, g, tc = self.cache[t]
            dh = dhs[t] + dh_next
            self.dh_norms[t] = np.linalg.norm(dh)
            do = dh * tc
            dc = dc_next + dh * o * (1.0 - tc ** 2)  # cell gets grad from h_t and from c_{t+1}
            di, df, dg = dc * g, dc * c_prev, dc * i
            dc_next = dc * f                         # the "constant error carousel"
            # Back through each gate's nonlinearity to the pre-activations a = [ai, af, ao, ag].
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            self.grads["Wx"] += self.x[t].T @ da
            self.grads["Wh"] += h_prev.T @ da
            self.grads["b"] += da.sum(axis=0)
            dx[t] = da @ Wx.T
            dh_next = da @ Wh.T
        return dx


CELLS = {"rnn": RNN, "lstm": LSTM}


class SequenceModel:
    """A recurrent cell followed by a Dense read-out applied at every time step."""

    def __init__(self, cell, input_dim, hidden_dim, output_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.cell = CELLS[cell](input_dim, hidden_dim, rng)
        self.head = Dense(hidden_dim, output_dim, "xavier", rng)

    def forward(self, x, state=None):
        hs = self.cell.forward(x, state)
        T, B, H = hs.shape
        return self.head.forward(hs.reshape(T * B, H)).reshape(T, B, -1)  # head sees T*B rows

    def backward(self, dout):
        T, B, O = dout.shape
        dhs = self.head.backward(dout.reshape(T * B, O)).reshape(T, B, -1)
        return self.cell.backward(dhs)

    def named_parameters(self):
        return ([(f"cell.{k}", self.cell.params[k], self.cell.grads[k]) for k in self.cell.params]
                + [(f"head.{k}", self.head.params[k], self.head.grads[k]) for k in self.head.params])

    def parameters(self):
        return [(p, g) for _, p, g in self.named_parameters()]

    def num_params(self):
        return int(sum(p.size for p, _ in self.parameters()))


def gradient_flow(cell, seq_len=50, hidden=32, batch=16, rnn_scale=1.0, forget_bias=1.0, seed=0):
    """Put a loss gradient only on the LAST step and measure ||dL/dh_t|| for every earlier t.

    The curve (normalised to 1 at the last step) shows how far back a learning signal reaches.
    RNN: scaling Wh below/above ~1 makes gradients vanish/explode geometrically.
    LSTM: a forget-gate bias near 1+ keeps f ~ 1, so dc_next = dc * f barely shrinks.
    """
    rng = np.random.default_rng(seed)
    layer = CELLS[cell](1, hidden, rng)
    if cell == "rnn":
        layer.params["Wh"] *= rnn_scale
    else:
        layer.params["b"][hidden:2 * hidden] = forget_bias
    layer.forward(rng.normal(size=(seq_len, batch, 1)))
    dhs = np.zeros((seq_len, batch, hidden))
    dhs[-1] = rng.normal(size=(batch, hidden))
    layer.backward(dhs)
    return (layer.dh_norms / layer.dh_norms[-1]).tolist()
