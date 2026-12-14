"""Locations and shared protocol for the desktop client."""

import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DATASETS = ROOT / "datasets" / "packets"
ROLES = {"train": "Обучение", "calibration": "Калибровка"}


def is_gzip(path):
    return Path(path).suffix.lower() == ".gz"


def data_directory():
    return str(DATASETS) if DATASETS.is_dir() else ""


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def manifest(path):
    path = Path(path)
    data = read(path)
    if not isinstance(data, dict) or not isinstance(data.get("blocks"), list):
        raise ValueError("Манифест должен содержать список blocks")
    for i, r in enumerate(data["blocks"], 1):
        if not isinstance(r, dict) or not isinstance(r.get("role"), str) or r["role"] not in ROLES:
            raise ValueError(f"Раздел {i}: укажите роль train или calibration")
        for k in ("network", "journal", "labels"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                raise ValueError(f"Раздел {i}: заполните поле {k}")
        for k in ("lo", "hi"):
            if r.get(k) not in (None, ""):
                try:
                    if not isinstance(r[k], (str, int)) or isinstance(r[k], bool):
                        raise ValueError
                    r[k] = int(r[k])
                    if r[k] < 0:
                        raise ValueError
                except ValueError as exc:
                    raise ValueError(
                        f"Раздел {i}: {k} должно быть временем Unix в микросекундах"
                    ) from exc
        for k in ("journal", "labels"):
            r[k] = str((path.parent / r[k]).resolve())
    return data["blocks"]


@contextmanager
def staging(parent):
    """Stage beside the destination so published data inherit its Windows permissions."""
    parent = Path(parent).resolve()
    temp = parent / (".gnn-ids-" + uuid4().hex)
    temp.mkdir()
    try:
        yield temp
    finally:
        if temp.resolve().parent != parent or temp.is_symlink() or temp.is_junction():
            raise RuntimeError("Неожиданный путь временного каталога")
        shutil.rmtree(temp)
