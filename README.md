# NeuralNet From Scratch

Feed-forward nets, vanilla RNNs and LSTMs written in **NumPy only**: no PyTorch, no TensorFlow, no autograd.
Every forward pass, every backward pass (including backpropagation through time) and every optimizer
step is written out by hand. A FastAPI server trains the models and streams progress to a small
vanilla-JS dashboard that draws its charts on `<canvas>`.

## What it does

| Tab | What you can do |
|---|---|
| **FNN Playground** | Train an MLP on spirals / moons / circles. Watch loss and accuracy per epoch, and see the decision-boundary heatmap change as the model trains. |
| **Sequence Lab** | (a) Train an RNN or LSTM to predict the next value of a sine wave, then compare its predictions with the real wave. (b) Train a character-level language model on a built-in 6 KB story corpus and sample text at any temperature. |
| **Gradient Check** | Compare backprop gradients with numerical (finite-difference) gradients for Dense, an MLP, the RNN and the LSTM. Plot gradient flow through time to see vanishing and exploding gradients. |
| **How it works** | Forward pass, backprop, BPTT, vanishing gradients and LSTM gates, with the key equations. |

## Architecture

```
 Browser (static/index.html + app.js)
   │  EventSource (SSE)            fetch (JSON)
   ▼                                ▼
 app.py (FastAPI) ── /api/fnn/train ─────► SSE: one event per epoch (+ boundary snapshots)
   │                /api/fnn/boundary     grid of class + confidence
   │                /api/seq/train  ─────► SSE: loss per epoch (+ text sample for char LM)
   │                /api/seq/sine         actual vs one-step vs free-running
   │                /api/seq/sample       temperature sampling
   │                /api/gradcheck        analytic vs numerical gradients
   │                /api/gradient-flow    ||dL/dh_t|| curves
   ▼
 nn/ (NumPy only)
   layers.py     Dense, ReLU, Tanh, Sigmoid, softmax, He/Xavier init
   losses.py     MSE, SoftmaxCrossEntropy
   optim.py      SGD+momentum, Adam, global-norm gradient clipping
   model.py      Sequential / build_mlp, mini-batches, fit_classifier (a generator)
   recurrent.py  RNN, LSTM (BPTT), SequenceModel, gradient_flow
   tasks.py      sine task, char-LM task, temperature sampling
   datasets.py   spirals, moons, circles + train/val split
   gradcheck.py  numerical gradient, relative error, run_all
```

Design choices:
- **One layer contract.** `forward(x)` caches what it needs and `backward(dL/dout)` returns `dL/dx` and fills
  `self.grads`. Params and grads share keys, so the optimizers can update any layer.
- **Training loops are generators.** Each loop `yield`s metrics after every epoch. The API wraps the generator in an
  SSE `StreamingResponse`. No callbacks, threads or job queue are needed.
- **Time-major sequences** `(T, B, D)`. The read-out Dense layer runs on all `T*B` rows at once.

## Key concepts (each one is in the code)

- **Backprop:** the chain rule applied layer by layer in reverse (`Sequential.backward`).
- **Softmax + cross-entropy fused:** the gradient is `(p - onehot(y)) / N` (`losses.py`).
- **Initialisation:** He for ReLU, Xavier for tanh/sigmoid (`layers.py`). The LSTM forget-gate bias starts at 1.
- **Optimizers:** momentum `v = μv − ηg`. Adam uses bias-corrected first and second moments (`optim.py`).
- **BPTT:** walk time backwards and add up weight gradients over time, because the weights are shared. `dh_next` carries the gradient from the future (`recurrent.py`).
- **Vanishing/exploding gradients:** repeated multiplication by `Wh`. These are measured by `gradient_flow`. The fix for exploding gradients is global-norm clipping.
- **LSTM gates:** the additive cell update `c_t = f⊙c_{t−1} + i⊙g` gives a gradient path scaled only by the forget gate.
- **Gradient checking:** centred differences, relative error `‖a−n‖/(‖a‖+‖n‖)`, run in float64.
- **Temperature sampling:** `softmax(logits / T)`.

## How to run

```bash
pip install -r requirements.txt          # numpy, fastapi, uvicorn, pytest
python -m uvicorn app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
python -m pytest -q                      # 14 tests
```

On Replit, the included `.replit` runs the same command.

Quick API tour with curl:
```bash
curl -N "localhost:8000/api/fnn/train?dataset=spirals&hidden=32,32&epochs=150"   # SSE stream
curl "localhost:8000/api/fnn/boundary?resolution=60"
curl -N "localhost:8000/api/seq/train?task=sine&cell=lstm&hidden=32&epochs=20"
curl "localhost:8000/api/seq/sine"
curl -N "localhost:8000/api/seq/train?task=char&cell=lstm&hidden=64&epochs=15"
curl "localhost:8000/api/seq/sample?temperature=0.8&length=300&prime=The%20"
curl "localhost:8000/api/gradcheck"
curl "localhost:8000/api/gradient-flow"
```
Bad parameters, such as `dataset=xor` or `hidden=0,5`, get a 422 from FastAPI validation.

## Streamlit demo (locked)

`demo/streamlit_app.py` runs this project as one Streamlit app, without FastAPI. It opens only with an
access code of 32 or more characters. The code lives in Streamlit's Secrets and never in this repository.

```bash
pip install -r demo/requirements.txt
mkdir -p .streamlit
python -c "import secrets; print(f'ACCESS_CODE = \"{secrets.token_urlsafe(32)}\"')" > .streamlit/secrets.toml   # git ignores this file
streamlit run demo/streamlit_app.py
```

On Streamlit Community Cloud: main file `demo/streamlit_app.py`, Python 3.12, and the same
`ACCESS_CODE = "..."` line under **Advanced settings > Secrets**. Changing the code locks every open page.

## File-by-file guide

| File | Lines | Purpose |
|---|---|---|
| `nn/layers.py` | 96 | Init schemes, stable sigmoid/softmax, `Dense`, `ReLU`, `Tanh`, `Sigmoid` |
| `nn/losses.py` | 36 | `MSE`, fused `SoftmaxCrossEntropy` |
| `nn/optim.py` | 58 | `SGD` (momentum), `Adam`, `clip_grad_norm` |
| `nn/model.py` | 71 | `Sequential`, `build_mlp`, `minibatches`, `fit_classifier` generator |
| `nn/recurrent.py` | 171 | `RNN` and `LSTM` with BPTT, `SequenceModel` (cell + per-step Dense head), `gradient_flow` |
| `nn/tasks.py` | 127 | Sine data/training/prediction, char vocab, char-LM training, temperature sampling |
| `nn/datasets.py` | 54 | Spirals, moons, circles, shuffled train/val split |
| `nn/gradcheck.py` | 71 | `numerical_gradient`, `rel_error`, `check_model`, `run_all` (4 models) |
| `nn/__init__.py` | 17 | Public API. Pins OpenBLAS to one thread (see Results) |
| `app.py` | 146 | FastAPI endpoints, SSE helper, decision-boundary grid, in-memory model store |
| `static/index.html` | 132 | Four tabs, the "How it works" write-up |
| `static/app.js` | 196 | Hand-drawn line charts and heatmap, EventSource handling |
| `static/style.css` | 42 | Dark theme |
| `tests/test_nn.py` | 71 | Shapes, gradient checks, optimizers, >95% accuracy, LSTM learning |
| `data/corpus.txt` | 6 KB | Three short original stories used by the char LM |

Total: about 1,300 lines, frontend included.

## Results (measured)

Measured on a 4-vCPU Linux cloud container with Python 3.13 and NumPy 2.5.3, float64, seed 0, through the
running server (times are the `seconds` field of the SSE `done` event).

**Feed-forward (MLP 2→32→32→classes, ReLU, Adam lr 0.01, batch 32, 150 epochs, 600 points, 480 train / 120 val)**

| Dataset (noise) | Params | Final train loss | Train acc | Val acc | Time |
|---|---|---|---|---|---|
| spirals, 3 classes (0.2) | 1,251 | 1.06e-4 | 100% | 100% | 0.52 s |
| moons (0.1) | 1,218 | 1.00e-4 | 100% | 99.2% | 0.47 s |
| circles (0.1) | 1,218 | 9.48e-3 | 100% | 99.2% | 0.51 s |

**Sine next-value prediction (hidden 32, Adam lr 0.01, clip 5, 20 epochs × 40 batches of 32 windows, seq len 32)**

| Cell | Params | Final train MSE | One-step MSE (120 steps) | Free-running MSE (30 steps) | Time |
|---|---|---|---|---|---|
| RNN | 1,121 | 1.97e-3 | 6.2e-4 | 2.9e-3 | 0.94 s |
| LSTM | 4,385 | 8.1e-4 | 3.1e-4 | 1.6e-2 | 3.67 s |

The LSTM has the lower one-step error. In this run the RNN's free-running forecast drifted less.
Free-running error depends strongly on the seed: in other runs (seeds 0–2, seq len 40) it ranged from 1.5e-3 to 9.9e-2.

**Character language model (6,172-char corpus, 48-symbol vocab, hidden 64, Adam lr 0.01, 15 epochs × 40 batches of 32 × 32 chars)**

| Cell | Params | Loss epoch 1 → 15 (nats/char) | Perplexity at end | Time |
|---|---|---|---|---|
| LSTM | 32,048 | 2.91 → 1.04 | 2.83 | 7.86 s |
| RNN | 10,352 | → 0.92 | 2.51 | 2.30 s |

These are training losses. The corpus is tiny and has no held-out split, so low loss partly means memorisation.
With hidden 96, the LSTM reached 0.64 in 14 s. Sample after 15 epochs (LSTM-64, T = 0.8):
`The rockmaker was hight theush and cheat is torem and the lattsed the roow oo the village...`
At T = 0.3 the text gets repetitive (`...a light turned the sea was a light turned the sea...`).
At T = 1.5 it falls apart into misspellings.

**Gradient check (float64, ε = 1e-5, every parameter + input; whole suite 0.11 s)**

| Model | Max relative error |
|---|---|
| Dense + MSE | 1.96e-11 |
| MLP (ReLU, tanh, sigmoid) + softmax CE | 1.33e-09 |
| RNN (BPTT) + MSE | 1.25e-10 |
| LSTM (BPTT) + softmax CE | 1.24e-09 |

**Gradient flow** (‖dL/dh_t‖ at step 1, relative to step 50, at initialisation)

- RNN, Wh ×0.5: 1.9e-16 (vanishing)
- RNN, Wh ×1: 1.6e-3
- RNN, Wh ×2: 9.6e+2 (exploding)
- LSTM, forget bias 0: 8.3e-12
- LSTM, forget bias 1: 2.8e-5
- LSTM, forget bias 3: 0.57

**Tests:** `python -m pytest -q` gives 14 passed in 1.71 s.

**Performance note:** with OpenBLAS's default multithreading, the LSTM-64 char model took **95.2 s** for
600 iterations. Pinning BLAS to one thread (`OPENBLAS_NUM_THREADS=1`, set in `nn/__init__.py`) cut that to
**9.2 s**. The matrices here are small, so thread synchronisation costs more than the compute it saves.

## Limitations

- Training is CPU-only and single-process. Trained models live in server memory, keyed only by task, so it is a
  single-user demo, and two people training at once overwrite each other's model.
- The RNN/LSTM use truncated BPTT over one window with a zero initial state; no state is carried between batches.
- The char LM uses one-hot inputs (no embedding layer) and reports training loss only.
- The frontend was checked with a scripted run of `app.js` (mocked DOM, replaying a recorded SSE stream). It has
  not been checked in a real browser.
