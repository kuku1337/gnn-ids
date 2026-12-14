"""Command-line entry to the exact same operations that Qt runs in a child process."""

import argparse
import json
import sys
from pathlib import Path

from .common import PACKAGE, manifest, read


def explain(error):
    message = str(error)
    if isinstance(error, MemoryError) or "out of memory" in message.lower():
        return "Недостаточно памяти. Закройте лишние приложения или разделите запись с прогревом каждого участка."
    if isinstance(error, PermissionError):
        return "Нет доступа к файлу. Проверьте папку и права на запись. " + message
    if isinstance(error, FileNotFoundError):
        return "Файл не найден. Проверьте путь и повторите выбор. " + message
    return message or type(error).__name__


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=["preview", "fit", "detect", "compare"])
    p.add_argument("config", type=Path)
    p.add_argument("--cancel", type=Path)
    a = p.parse_args(argv)

    def send(kind, value):
        print(json.dumps({"kind": kind, "value": value}, ensure_ascii=True), flush=True)

    def check():
        if a.cancel and a.cancel.exists():
            raise InterruptedError("Операция отменена")

    try:
        cfg = read(a.config)
        if cfg.get("technical"):
            raise ValueError("Проверочные комплекты недоступны для работы.")
        if cfg.get("manifest"):
            cfg["blocks"] = manifest(cfg["manifest"])
        check()
        if a.operation in ("preview", "fit"):
            from .b0_train import prepare_job

            result = prepare_job(cfg, a.operation == "fit", lambda msg: send("stage", msg), check)
        elif a.operation == "detect":
            from .packet_jobs import detect_job

            result = detect_job(cfg, lambda msg: send("stage", msg), check)
        else:
            from .storage import compare

            result = compare(cfg["db"], cfg["labels"], cfg["record"], check)
        modules = {name: mod.__file__ for name, mod in sys.modules.items()
                   if name.startswith("gnn_ids.") and getattr(mod, "__file__", None)}
        send("runtime", dict(executable=sys.executable, core=str(PACKAGE), modules=modules,
                             operation=a.operation, bundle=cfg.get("bundle"), journal=cfg.get("journal"),
                             training_mode=cfg.get("training_mode"), source_bundle=cfg.get("source_bundle")))
        send("result", result)
    except Exception as e:
        send("error", explain(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
