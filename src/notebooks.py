"""Run the two bundled notebooks in fresh, in-process IPython namespaces."""
from nbformat import read, write, validate, v4
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from src.sources import ROOT


def run():
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        print(f"Running {path.name}")
        book = read(path, as_version=4)
        shell = InteractiveShell.instance()
        shell.reset(new_session=True)
        number = 0
        for cell in book.cells:
            if cell.cell_type != "code":
                continue
            number += 1
            cell.execution_count = number
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=False)
            result.raise_error()
            cell.outputs = []
            for key in ["stdout", "stderr"]:
                output = getattr(captured, key)
                if output:
                    cell.outputs.append(v4.new_output("stream", name=key, text=output))
            for rich in captured.outputs:
                cell.outputs.append(v4.new_output("display_data", data=rich.data, metadata=rich.metadata))
        validate(book)
        write(book, path)


if __name__ == "__main__":
    run()
