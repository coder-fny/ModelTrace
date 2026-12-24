"""Export a recorded A5 single-device prefill as a Chrome Trace Event JSON file."""
import argparse
import gzip
from importlib.resources import files
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="model-trace demo", description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("trace_view.json"),
                        help="New JSON file or directory for trace_view.json")
    args = parser.parse_args(argv)
    path = args.output
    if path.is_dir() or not path.suffix:
        path = path / "trace_view.json"
    if path.suffix != ".json":
        parser.error("expected a .json file or directory")
    path.parent.mkdir(exist_ok=True, parents=True)
    sample = files("model_trace").joinpath("samples").joinpath("trace_view.json.gz")
    payload = gzip.decompress(sample.read_bytes())
    try:
        with path.open("xb") as out:
            out.write(payload)
    except FileExistsError:
        parser.error(f"{path} already exists, choose a new output")
    print(path)


if __name__ == "__main__":
    main()
