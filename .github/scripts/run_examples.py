"""Run example scripts and notebooks concurrently with grouped CI logs."""

import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run_example(path: Path) -> tuple[bool, str]:
    try:
        if path.suffix == ".py":
            result = subprocess.run(
                [sys.executable, str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            return result.returncode == 0, result.stdout

        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, timeout=600, kernel_name="python3").execute()
    except Exception:
        return False, traceback.format_exc()
    return True, ""


def main() -> int:
    examples = Path("examples")
    scripts = sorted(examples.glob("*.py"))
    notebooks = sorted(examples.glob("notebooks/*.ipynb"))
    if not scripts or not notebooks:
        sys.exit("Expected both example scripts and notebooks")

    paths = sorted(scripts + notebooks)
    failed = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = pool.map(run_example, paths)
        for path, (success, output) in zip(paths, results, strict=True):
            print(f"::group::{path}")
            print(output.rstrip())
            print("::endgroup::", flush=True)
            if not success:
                failed.append(str(path))
    if failed:
        sys.exit(f"Failed examples: {', '.join(failed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
