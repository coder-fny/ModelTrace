"""The public capture contract. Publish both files only after a successful capture."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def output_dir(path):
    root = Path(path)
    if root.name == "trace_view.json":
        root = root.parent
    elif root.suffix == ".json":
        raise ValueError("Choose a directory or a path ending in trace_view.json")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"Choose a new or empty output directory: {root}")
    return root


def execution_graph(folder):
    """Bundle control values only for an explicitly recorded control capture."""
    graph = json.loads((folder / "execution_graph.json").read_bytes())
    controls = folder / "tensor_values.json"
    if controls.is_file():
        graph["tensor_values"] = json.loads(controls.read_bytes())
    return graph


def publish(root, trace, graph):
    """Stage on the same filesystem. No previous run may be overwritten."""
    root = output_dir(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=".model-trace-") as staging:
        for name, value in (("trace_view.json", trace), ("execution_graph.json", graph)):
            dest = Path(staging, name)
            if isinstance(value, Path):
                if not value.stat().st_size:
                    raise ValueError(f"Empty capture file: {value}")
                shutil.copyfile(value, dest)
            else:
                dest.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
        # Rename also refuses to replace a directory populated during capture.
        Path(staging).replace(root)
    print(root / "trace_view.json", root / "execution_graph.json", sep="\n")
