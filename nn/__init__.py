"""NeuralNet From Scratch: a tiny deep-learning library written with NumPy only."""
import os

# Our matrices are small, so multi-threaded BLAS spends more time syncing threads than
# computing (measured ~10x slower here). Must be set before NumPy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .layers import Dense, ReLU, Sigmoid, Tanh, he_init, sigmoid, softmax, xavier_init
from .losses import MSE, SoftmaxCrossEntropy
from .model import Sequential, accuracy, build_mlp, fit_classifier
from .optim import SGD, Adam, clip_grad_norm, make_optimizer
from .recurrent import LSTM, RNN, SequenceModel

__all__ = ["Dense", "ReLU", "Sigmoid", "Tanh", "he_init", "xavier_init", "sigmoid", "softmax",
           "MSE", "SoftmaxCrossEntropy", "Sequential", "accuracy", "build_mlp", "fit_classifier",
           "SGD", "Adam", "clip_grad_norm", "make_optimizer", "LSTM", "RNN", "SequenceModel"]
