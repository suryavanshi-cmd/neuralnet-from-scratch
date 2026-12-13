# Lets pytest import the `nn` package from the project root.
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # small matrices: threads only add overhead
