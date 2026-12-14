"""Start gnn-ids with its local Python environment."""
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    env = root / ".venv"
    if Path(sys.prefix).resolve() != env and env.is_dir():
        name = "pythonw.exe" if Path(sys.executable).stem.lower() == "pythonw" else "python.exe"
        python = env / "Scripts" / name
        if not python.is_file():
            raise SystemExit(f'Подготовьте окружение: uv sync --locked --project "{root}"')
        return subprocess.call([str(python), str(root / "app.py")])
    if not env.is_dir():
        from importlib.util import find_spec
        if any(find_spec(name) is None for name in ("PySide6", "torch", "matplotlib", "numpy", "networkx")):
            raise SystemExit(f'Подготовьте окружение: uv sync --locked --project "{root}"')
    from gnn_ids.window import main as open_window

    return open_window()


if __name__ == "__main__":
    sys.exit(main())
