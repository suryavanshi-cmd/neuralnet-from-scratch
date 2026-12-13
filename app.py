"""FastAPI server: trains the NumPy models and streams progress to the browser via SSE.

Run:  python -m uvicorn app:app --host 0.0.0.0 --port 8000
State is kept in memory (one demo user); restarting the server forgets trained models.
"""
import json
import time
from pathlib import Path
from typing import Literal

import nn  # imported first: it pins BLAS to one thread before NumPy loads
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from nn.datasets import make_dataset
from nn.gradcheck import run_all
from nn.layers import softmax
from nn.model import build_mlp, fit_classifier
from nn.optim import make_optimizer
from nn.recurrent import SequenceModel, gradient_flow
from nn.tasks import load_corpus, predict_sine, sample_text, train_char, train_sine

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="NeuralNet From Scratch")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
STATE = {}  # latest trained models: "fnn", "sine", "char"
CORPUS, VOCAB = load_corpus()
CORPUS_IDS = VOCAB.encode(CORPUS)


def sse(data, event="message"):
    """One Server-Sent Event: 'event:' line, 'data:' line, blank line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream(gen):
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def boundary_grid(model, X, resolution=40):
    """Evaluate the classifier on a grid covering the data: class + confidence per cell."""
    lo, hi = X.min(axis=0) - 0.3, X.max(axis=0) + 0.3
    xs, ys = np.linspace(lo[0], hi[0], resolution), np.linspace(lo[1], hi[1], resolution)
    grid = np.array([[x, y] for y in ys for x in xs])  # row-major, y outer
    probs = softmax(model.forward(grid))
    return {"res": resolution, "xmin": lo[0], "xmax": hi[0], "ymin": lo[1], "ymax": hi[1],
            "cls": probs.argmax(1).tolist(), "conf": np.round(probs.max(1), 3).tolist()}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/fnn/train")
def train_fnn(dataset: Literal["spirals", "moons", "circles"] = "spirals",
              hidden: str = Query("32,32", pattern=r"^[1-9]\d{0,2}(,[1-9]\d{0,2}){0,3}$"),
              activation: Literal["relu", "tanh", "sigmoid"] = "relu",
              optimizer: Literal["adam", "sgd"] = "adam",
              lr: float = Query(0.01, gt=0, le=1), epochs: int = Query(150, ge=1, le=1000),
              batch_size: int = Query(32, ge=1, le=512), noise: float = Query(0.2, ge=0, le=1),
              samples: int = Query(600, ge=60, le=3000), seed: int = 0):
    X, y, Xv, yv = make_dataset(dataset, samples, noise, seed)
    model = build_mlp(2, [int(h) for h in hidden.split(",")], int(y.max()) + 1, activation, seed)
    opt = make_optimizer(optimizer, lr)
    every = max(1, epochs // 30)  # ~30 decision-boundary snapshots per run

    def events():
        points = [[*xy, int(label)] for xy, label in zip(X.tolist(), y)]
        yield sse({"points": points, "params": model.num_params()}, "start")
        t0 = time.perf_counter()
        for m in fit_classifier(model, X, y, opt, epochs, batch_size, Xv, yv, seed):
            if m["epoch"] % every == 0 or m["epoch"] == epochs:
                m["grid"] = boundary_grid(model, X)
            yield sse(m)
        STATE["fnn"] = (model, X)
        yield sse({**m, "seconds": round(time.perf_counter() - t0, 3)}, "done")

    return stream(events())


@app.get("/api/fnn/boundary")
def fnn_boundary(resolution: int = Query(60, ge=10, le=200)):
    if "fnn" not in STATE:
        raise HTTPException(404, "Train a feed-forward model first")
    model, X = STATE["fnn"]
    return boundary_grid(model, X, resolution)


@app.get("/api/seq/train")
def train_sequence(task: Literal["sine", "char"] = "sine", cell: Literal["rnn", "lstm"] = "lstm",
                   hidden: int = Query(32, ge=4, le=256), lr: float = Query(0.01, gt=0, le=1),
                   epochs: int = Query(20, ge=1, le=200), seq_len: int = Query(32, ge=4, le=128),
                   clip: float = Query(5.0, gt=0), seed: int = 0):
    opt = make_optimizer("adam", lr)
    if task == "sine":
        model = SequenceModel(cell, 1, hidden, 1, seed)
        gen = train_sine(model, opt, epochs, seq_len=seq_len, clip=clip, seed=seed)
    else:
        model = SequenceModel(cell, len(VOCAB), hidden, len(VOCAB), seed)
        gen = train_char(model, opt, CORPUS_IDS, VOCAB, epochs, seq_len=seq_len, clip=clip, seed=seed)

    def events():
        yield sse({"task": task, "params": model.num_params()}, "start")
        t0 = time.perf_counter()
        for m in gen:
            yield sse(m)
        STATE[task] = model
        yield sse({**m, "seconds": round(time.perf_counter() - t0, 3)}, "done")

    return stream(events())


@app.get("/api/seq/sine")
def sine_predictions():
    if "sine" not in STATE:
        raise HTTPException(404, "Train a sine model first")
    return predict_sine(STATE["sine"])


@app.get("/api/seq/sample")
def sample(temperature: float = Query(0.8, gt=0, le=3), length: int = Query(300, ge=1, le=2000),
           prime: str = Query("The ", max_length=100), seed: int | None = None):
    if "char" not in STATE:
        raise HTTPException(404, "Train a character model first")
    return {"text": sample_text(STATE["char"], VOCAB, prime, length, temperature, seed)}


@app.get("/api/gradcheck")
def gradcheck():
    t0 = time.perf_counter()
    results = run_all()
    return {"results": results, "seconds": round(time.perf_counter() - t0, 3)}


@app.get("/api/gradient-flow")
def flow(seq_len: int = Query(50, ge=5, le=200)):
    """||dL/dh_t|| curves for a few settings, to show vanishing/exploding gradients."""
    configs = {"RNN, Wh x0.5": ("rnn", {"rnn_scale": 0.5}), "RNN, Wh x1": ("rnn", {}),
               "RNN, Wh x2": ("rnn", {"rnn_scale": 2.0}),
               "LSTM, forget bias 0": ("lstm", {"forget_bias": 0.0}),
               "LSTM, forget bias 1": ("lstm", {}), "LSTM, forget bias 3": ("lstm", {"forget_bias": 3.0})}
    return {name: gradient_flow(cell, seq_len, **kw) for name, (cell, kw) in configs.items()}
