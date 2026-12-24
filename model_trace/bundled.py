"""Small offline examples, available from both the checkout and the wheel."""
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent


def _directory(installed, checkout):
    path = _PACKAGE / installed
    return path if path.is_dir() else _PACKAGE.parent / "examples" / checkout


QWEN_DEMO = _directory("qwen_demo", "demo")
DSV41_SHAPE = _directory("dsv41_demo", "demo-dsv41") / "shape.json"
