"""Test-session setup."""

import os
import sys

if sys.platform == "darwin":
    # PyTorch and LightGBM each bring an OpenMP runtime. The app trains every model in its own
    # process, but some tests fit both in one process, where the two thread pools deadlock on
    # macOS. With one OpenMP thread no pool is started (the test data is tiny anyway).
    os.environ.setdefault("OMP_NUM_THREADS", "1")
