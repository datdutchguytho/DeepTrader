"""Makes the dashboard work however it is started.

* Adds ``src/`` to the import path, so ``stockml`` is found even when
  ``pip install -e .`` was not run, or was run in a different Python environment
  than the one Streamlit uses.
* Makes the repository the working directory, so ``configs/``, ``data/`` and
  ``runs/`` are found even when Streamlit is started from another folder.

Every page imports this module before importing ``stockml``.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
