# The product harness lives at the repo root (`../harness`). Evals run from
# evals/ (`python -m lib.…`, pytest with pythonpath=["."]), so make the repo
# root importable here instead of installing the harness as a package.
import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parents[2])
if _ROOT not in _sys.path:
    _sys.path.append(_ROOT)
