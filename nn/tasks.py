"""Sequence tasks for the recurrent models: sine-wave forecasting and a character-level LM.

Training loops are generators that yield metrics once per epoch (an epoch here is a fixed
number of randomly sampled mini-batches), so the API can stream them as Server-Sent Events.
"""
from pathlib import Path

import numpy as np

from .layers import softmax
from .losses import MSE, SoftmaxCrossEntropy
from .optim import clip_grad_norm

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
DT = 0.2  # time between sine samples, in radians of a unit-frequency wave


# ---------- (a) next-value sine prediction ----------

def sine_batch(batch, seq_len, rng):
    """Random frequency/phase sine windows. x: (T, B, 1), target y = x shifted by one step.
    The frequency varies per window, so the model must infer it from recent history."""
    freq = rng.uniform(0.6, 1.4, (1, batch))
    phase = rng.uniform(0, 2 * np.pi, (1, batch))
    t = np.arange(seq_len + 1)[:, None] * DT
    s = np.sin(freq * t + phase)
    return s[:-1, :, None], s[1:, :, None]


def train_sine(model, optimizer, epochs, iters=40, batch=32, seq_len=40, clip=5.0, seed=0):
    rng, loss_fn = np.random.default_rng(seed), MSE()
    for epoch in range(1, epochs + 1):
        losses, norms = [], []
        for _ in range(iters):
            x, y = sine_batch(batch, seq_len, rng)
            losses.append(loss_fn.forward(model.forward(x), y))
            model.backward(loss_fn.backward())
            norms.append(clip_grad_norm(model.parameters(), clip))
            optimizer.step(model.parameters())
        yield {"epoch": epoch, "loss": float(np.mean(losses)), "grad_norm": float(np.mean(norms))}


def predict_sine(model, n=120, warmup=90, freq=1.0, phase=0.3):
    """One-step-ahead predictions on a fixed wave, plus a free-running forecast that,
    after `warmup` real values, feeds the model its own previous output."""
    s = np.sin(freq * np.arange(n + 1) * DT + phase)
    one_step = model.forward(s[:-1, None, None])[:, 0, 0]
    model.forward(s[:warmup, None, None])  # warm up the hidden state on real data
    state, value, generated = model.cell.state, s[warmup], []
    for _ in range(n - warmup):
        value = float(model.forward(np.array([[[value]]]), state)[0, 0, 0])
        state = model.cell.state
        generated.append(value)
    actual = s[1:]
    return {"actual": actual.tolist(), "one_step": one_step.tolist(), "warmup": warmup,
            "generated": [None] * warmup + generated,
            "one_step_mse": float(np.mean((one_step - actual) ** 2)),
            "free_run_mse": float(np.mean((np.array(generated) - actual[warmup:]) ** 2))}


# ---------- (b) character-level language model ----------

class CharVocab:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.index = {ch: i for i, ch in enumerate(self.chars)}

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return np.array([self.index[ch] for ch in text if ch in self.index], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def load_corpus():
    text = CORPUS_PATH.read_text(encoding="utf-8")
    return text, CharVocab(text)


def one_hot(ids, size):
    return np.eye(size)[ids]  # (T, B) int -> (T, B, V) float


def char_batch(data, batch, seq_len, rng):
    """Random windows of the corpus; target is the input shifted by one character."""
    starts = rng.integers(0, len(data) - seq_len - 1, batch)
    window = np.stack([data[s:s + seq_len + 1] for s in starts], axis=1)  # (T+1, B)
    return window[:-1], window[1:]


def sample_text(model, vocab, prime="The ", length=200, temperature=1.0, seed=None):
    """Generate text one character at a time. Temperature divides the logits:
    < 1 sharpens the distribution (safer, repetitive), > 1 flattens it (more random)."""
    rng = np.random.default_rng(seed)
    ids = list(vocab.encode(prime)) or [0]
    state = None
    for i in ids[:-1]:  # feed the prime to build up the hidden state
        model.forward(one_hot([[i]], len(vocab)), state)
        state = model.cell.state
    out, current = [], ids[-1]
    for _ in range(length):
        logits = model.forward(one_hot([[current]], len(vocab)), state)[0, 0]
        state = model.cell.state
        p = softmax(logits / max(temperature, 0.05))
        current = int(rng.choice(len(vocab), p=p))
        out.append(current)
    return vocab.decode(ids) + vocab.decode(out)


def train_char(model, optimizer, data, vocab, epochs, iters=40, batch=32, seq_len=32,
               clip=5.0, seed=0):
    rng, loss_fn, V = np.random.default_rng(seed), SoftmaxCrossEntropy(), len(vocab)
    for epoch in range(1, epochs + 1):
        losses = []
        for _ in range(iters):
            x, y = char_batch(data, batch, seq_len, rng)
            logits = model.forward(one_hot(x, V))
            losses.append(loss_fn.forward(logits.reshape(-1, V), y.reshape(-1)))
            model.backward(loss_fn.backward().reshape(logits.shape))
            clip_grad_norm(model.parameters(), clip)
            optimizer.step(model.parameters())
        loss = float(np.mean(losses))
        yield {"epoch": epoch, "loss": loss, "perplexity": float(np.exp(loss)),
               "sample": sample_text(model, vocab, "The ", 80, 0.7, seed=epoch)}
