"""NeuralNet From Scratch as a Streamlit app. Run from the repository root:

    streamlit run demo/streamlit_app.py
"""
import sys
import threading
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "demo")) if p not in sys.path]

from access_gate import lock_button, require_access  # noqa: E402

st.set_page_config(page_title="NeuralNet From Scratch", page_icon="🧠")
require_access("NeuralNet From Scratch")

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from nn.datasets import make_dataset  # noqa: E402
from nn.gradcheck import run_all  # noqa: E402
from nn.model import build_mlp, fit_classifier  # noqa: E402
from nn.optim import make_optimizer  # noqa: E402
from nn.recurrent import SequenceModel  # noqa: E402
from nn.tasks import load_corpus, sample_text, train_char  # noqa: E402

COLORS = np.array([[37, 99, 235], [220, 80, 40], [22, 140, 80]], dtype=float)
SIZE = 420


@st.cache_resource
def shared():
    """Streamlit loads NumPy before nn can set one thread per run, so set it here."""
    threadpool_limits(1)
    text, vocab = load_corpus()
    return vocab, vocab.encode(text), threading.BoundedSemaphore(2)


def picture(model, X, y, cells=70):
    """The network's decision for every spot (soft colour) with the data on top."""
    low, high = X.min(axis=0) - 0.3, X.max(axis=0) + 0.3
    xs, ys = np.linspace(low[0], high[0], cells), np.linspace(high[1], low[1], cells)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    logits = model.forward(grid)
    soft = 255 - (255 - COLORS[logits.argmax(axis=1)]) * 0.3
    scale = SIZE // cells
    image = soft.reshape(cells, cells, 3).repeat(scale, axis=0).repeat(scale, axis=1)
    px = ((X - low) / (high - low) * (SIZE - 1)).astype(int)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx * dx + dy * dy <= 5:
                image[np.clip(SIZE - 1 - px[:, 1] + dy, 0, SIZE - 1),
                      np.clip(px[:, 0] + dx, 0, SIZE - 1)] = COLORS[y]
    return image.astype(np.uint8)


vocab, corpus_ids, slots = shared()

st.title("NeuralNet From Scratch")
st.write("Neural networks written with only NumPy. The learning maths is worked out by hand, with no ML framework.")
shapes_tab, text_tab, check_tab = st.tabs(["Learn shapes", "Learn to write", "Check the maths"])

with shapes_tab:
    with st.form("shapes"):
        a, b, c = st.columns(3)
        dataset = a.selectbox("Shape", ["spirals", "moons", "circles"])
        width = b.select_slider("Network size", [8, 16, 32, 64], 32)
        epochs = c.slider("Training rounds", 20, 300, 150, 10)
        go = st.form_submit_button("Train", type="primary")
    if go:
        if not slots.acquire(blocking=False):
            st.warning("The demo is busy. Try again in a few seconds.")
        else:
            try:
                X, y, X_val, y_val = make_dataset(dataset, 600, 0.2 if dataset == "spirals" else 0.1, 0)
                net = build_mlp(2, [width, width], int(y.max()) + 1, "relu", 0)
                left, right = st.columns([3, 2])
                view, score, curve = left.empty(), right.empty(), right.empty()
                losses, spent, shown = [], 0.0, 0.0
                start = time.perf_counter()
                for m in fit_classifier(net, X, y, make_optimizer("adam", 0.01), epochs, 32, X_val, y_val, 0):
                    now = time.perf_counter()
                    spent += now - start
                    losses.append(m["loss"])
                    if now - shown > 0.15 or m["epoch"] == epochs:      # draw a few times a second, not every round
                        view.image(picture(net, X, y), width="stretch")
                        score.metric("Right on new data", f"{m['val_acc']:.0%}", f"round {m['epoch']} of {epochs}",
                                     delta_color="off")
                        curve.line_chart({"error": losses}, height=200)
                        shown = time.perf_counter()
                    start = time.perf_counter()
            finally:
                slots.release()
            st.caption(f"{net.num_params():,} numbers learned in {spent:.2f} s (drawing not counted).")

with text_tab:
    st.write("An LSTM reads a few short stories, one letter at a time, and slowly learns to write.")
    if st.button("Teach it to write", type="primary"):
        if not slots.acquire(blocking=False):
            st.warning("The demo is busy. Try again in a few seconds.")
        else:
            try:
                writer = SequenceModel("lstm", len(vocab), 64, len(vocab), 0)
                bar, sample, curve, losses = st.progress(0.0), st.empty(), st.empty(), []
                for m in train_char(writer, make_optimizer("adam", 0.01), corpus_ids, vocab, 15):
                    losses.append(m["loss"])
                    bar.progress(m["epoch"] / 15, f"Round {m['epoch']} of 15, error {m['loss']:.2f}")
                    sample.code(m["sample"], language=None, wrap_lines=True)
                    curve.line_chart({"error": losses}, height=200)
                st.session_state["writer"] = writer
            finally:
                slots.release()
    if "writer" in st.session_state:
        with st.form("sample"):
            begin = st.text_input("Start with", "The ", max_chars=60)
            heat = st.slider("Creativity", 0.2, 1.5, 0.7, 0.1)
            if st.form_submit_button("Write"):
                st.code(sample_text(st.session_state["writer"], vocab, begin, 300, heat), language=None, wrap_lines=True)

with check_tab:
    st.write("Each gradient is worked out by hand in the code. This compares it with a slow, simple method. "
             "An error close to zero means the maths is right.")
    if st.button("Run the check"):
        st.table([{"Part": r["name"], "Biggest error": f"{r['max_rel_error']:.1e}", "Result": "Pass" if r["passed"] else "Fail"}
                  for r in run_all()])

lock_button()
