"""Project checks.

python scripts/check.py         quick checks, no packages needed
python scripts/check.py --full  also runs the dashboard with made-up prices
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILES = (".h5", ".keras", ".pkl")


def check_dashboard():
    """dashboard.py is valid Python and the files it loads exist."""
    try:
        tree = ast.parse((ROOT / "dashboard.py").read_text(encoding="utf-8"))
    except SyntaxError as error:
        return [f"dashboard.py, line {error.lineno}: {error.msg}"]
    names = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return [
        f"dashboard.py loads {name}, which does not exist"
        for name in names
        if name.endswith(MODEL_FILES) and not (ROOT / name).exists()
    ]


def check_notebook(path):
    """The notebook opens, its code is valid Python and no saved output is an error."""
    try:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    except (ValueError, KeyError):
        return [f"{path.name}: not a valid notebook file"]
    problems = []
    for number, cell in enumerate(cells, start=1):
        if cell["cell_type"] != "code":
            continue
        # Lines such as "%matplotlib inline" and "!pip install" only work in notebooks
        lines = "".join(cell["source"]).splitlines()
        code = "\n".join("" if line.startswith(("%", "!")) else line for line in lines)
        try:
            ast.parse(code)
        except SyntaxError as error:
            problems.append(f"{path.name}, cell {number}, line {error.lineno}: {error.msg}")
        if any(output["output_type"] == "error" for output in cell["outputs"]):
            problems.append(f"{path.name}, cell {number}: the saved output is an error")
    return problems


def main():
    problems = check_dashboard()
    for path in sorted((ROOT / "ModelTraining").glob("*.ipynb")):
        problems += check_notebook(path)
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        return 1
    print("Quick checks passed")
    if "--full" in sys.argv[1:]:
        return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
