import argparse
import os
import sys

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def execute_notebook(notebook_path, output_path=None, kernel_name="python3", timeout=600):
    notebook_path = os.path.abspath(notebook_path)
    if output_path is None:
        base, ext = os.path.splitext(notebook_path)
        output_path = f"{base}_executed{ext}"

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=timeout, kernel_name=kernel_name)
    ep.preprocess(nb, {"metadata": {"path": os.path.dirname(notebook_path) or os.getcwd()}})

    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    return output_path


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_notebook = os.path.join(script_dir, "experimentation.ipynb")

    parser = argparse.ArgumentParser(description="Execute the train notebook experimentation.ipynb")
    parser.add_argument(
        "notebook",
        nargs="?",
        default=default_notebook,
        help="Path to the notebook to execute. Defaults to experimentation.ipynb in the script directory.",
    )
    parser.add_argument("-o", "--output", help="Path to save the executed notebook.")
    parser.add_argument("-k", "--kernel", default="python3", help="Kernel name for notebook execution.")
    parser.add_argument("-t", "--timeout", type=int, default=600, help="Execution timeout in seconds.")
    args = parser.parse_args()

    if not os.path.exists(args.notebook):
        print(f"Notebook not found: {args.notebook}", file=sys.stderr)
        sys.exit(1)

    output_path = execute_notebook(args.notebook, args.output, args.kernel, args.timeout)
    print(f"Executed notebook written to: {output_path}")


if __name__ == "__main__":
    main()
