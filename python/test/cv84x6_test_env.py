"""Allow graph-only unit tests to run without the optional MLIR Python bindings."""
import sys
import types
from pathlib import Path

PY_ROOT = Path(__file__).resolve().parents[1]
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

try:
    import llm  # noqa: F401 - prefer the real exporter package in the build image
except ModuleNotFoundError:
    package = types.ModuleType("llm")
    package.__path__ = [str(PY_ROOT / "llm")]
    sys.modules["llm"] = package
