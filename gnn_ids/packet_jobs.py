"""Shared B0 detection and publication for the command line and Qt worker."""
import argparse
import csv
import gzip
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack
from itertools import batched
from pathlib import Path

from .b0_format import US, snapshot
from .common import staging, is_gzip
from .packets import read_record
from .storage import check_destination, connect, initialize, indexes, journal_version, _journal_digest


def decisions(model, record, device, check, progress):
    from .b0 import frames, score
    for group in batched(frames(record, check=check), 32):
        values = iter(score(model, group, device))
        for f in group:
            for i in f.ips[f.targets]:
                yield f.t * US, record.ips[i], float(next(values))
        progress(f"Расчёт · {group[-1].t-record.begin+1} из {record.end-record.begin+1} с")
        check()


def index_traffic(db, rec, check):
    def rows():
        for i in range(len(rec.sec)):
            if i % 8192 == 0:
                check()
            yield (int(rec.sec[i])*US, rec.ips[rec.src[i]], rec.ips[rec.dst[i]],
                   int(rec.counts[i,0]), int(rec.counts[i,1]))
    db.executemany("INSERT INTO edges VALUES(?,?,?,?,?)", rows())
    # Only observed addresses, even if a recording has a larger IP dictionary.
    import numpy as np
    used = np.zeros(len(rec.ips), dtype=bool)
    used[rec.src] = used[rec.dst] = True
    check()
    db.executemany("INSERT INTO addresses VALUES(?)", ((rec.ips[i],) for i in np.flatnonzero(used)))
    indexes(db)


class Series:
    """Keep the start logit and the last positive tick per receiver."""
    def __init__(self):
        self.open = {}
        self.closed = []

    def add(self, t, ip, score):
        prev = self.open.get(ip)
        if prev and t - prev[3] <= 30*US:
            prev[3] = t
            prev[4] += 1
        else:
            if prev:
                self.closed.append(prev)
            self.open[ip] = [t, ip, score, t, 1]

    def result(self):
        return sorted(self.closed + list(self.open.values()))


def require_new(p):
    if os.path.lexists(p):
        raise ValueError(f"Файл уже существует. Выберите новое имя для {p.name}.")


def detect_job(cfg, progress, check):
    from .b0 import load, device_for
    journal = Path(cfg["journal"]).absolute()
    bundle = Path(cfg["bundle"]).absolute()
    stdout = str(cfg["out"]) == "-"
    out = Path(cfg["out"]).absolute() if not stdout else Path(tempfile.gettempdir())/"scores.csv"
    if not out.name.lower().endswith((".csv", ".csv.gz")):
        raise ValueError("Результат должен иметь расширение CSV или CSV.GZ")
    stem = out.with_suffix("") if is_gzip(out) else out
    series = stem.with_suffix(".series.csv")
    paths = [] if stdout else [out, series]
    dbfile = Path(cfg["db"]) if cfg.get("db") else None

    def guard():
        for path in paths:
            check_destination(journal, bundle, path)
            require_new(path)
    guard()
    version = journal_version(journal)
    changed = "Изменился исходный журнал. Откройте журнал заново."
    if version != cfg.get("journal_version", version):
        raise ValueError(changed)
    source_hash = _journal_digest(journal, check)
    check()
    device, status = device_for(cfg.get("device", "auto"))
    model, actual = load(bundle, device, cfg.get("expected_model"))
    progress(f"{status} · чтение пакетов и прогрев 330 с")
    record = read_record(journal, check, progress)
    cut = actual["threshold"]
    out.parent.mkdir(parents=True, exist_ok=True)
    count = alarms = 0
    notices = Series()
    with staging(out.parent) as tmp:
        scores = tmp / out.name
        intervals = tmp / series.name
        with ExitStack() as stack:
            db = None
            if dbfile:
                check_destination(journal, bundle, dbfile)
                require_new(dbfile)
                db = stack.enter_context(connect(dbfile))
                initialize(db)
                db.execute("CREATE TABLE series(time INTEGER,dst TEXT,score REAL,last INTEGER,"
                           "signals INTEGER,PRIMARY KEY(time,dst)) WITHOUT ROWID")
            op = gzip.open if is_gzip(scores) else open
            stream = stack.enter_context(op(scores, "xt", encoding="utf-8", newline=""))
            writer = csv.writer(stream)
            writer.writerow(("journal","decision_us","dst","score","alarm"))
            for t, ip, z in decisions(model, record, device, check, progress):
                alarm = int(z >= cut)
                writer.writerow((journal.name, t, ip, z, alarm))
                count += 1
                if alarm:
                    alarms += 1
                    notices.add(t, ip, z)
                if db is not None:
                    db.execute("INSERT INTO scores VALUES(?,?,?,?)", (t, ip, z, alarm))
            items = notices.result()
            with intervals.open("x", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(("journal","first_us","dst","first_logit","last_us","signals"))
                w.writerows((journal.name, *item) for item in items)
            if db is not None:
                progress("Подготовка карты и списка тревог")
                db.executemany("INSERT INTO series VALUES(?,?,?,?,?)", items)
                index_traffic(db, record, check)
        if _journal_digest(journal, check) != source_hash or journal_version(journal) != version:
            raise ValueError(changed)
        snapshot(bundle, actual)
        guard()
        check()
        if stdout:
            with scores.open(encoding="utf8", newline="") as f:
                shutil.copyfileobj(f, sys.stdout)
        else:
            # Windows rename never replaces a file. The main CSV is the commit point.
            os.rename(intervals, series)
            try:
                os.rename(scores, out)
            except OSError:
                os.rename(series, intervals)
                raise
    return dict(db=cfg.get("db"), job_id=cfg.get("job_id"), model=actual,
                journal_version=version, journal_sha256=source_hash, journal=journal.name,
                out=str(out) if not stdout else "-", series_file=str(series) if not stdout else None,
                first=record.begin*US, last=record.end*US, count=count, alarms=alarms,
                series=len(items), device=status, bundle=str(bundle))


def cli(argv=None):
    parser = argparse.ArgumentParser(description="gnn-ids · пакетный детектор B0 last5")
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("detect", "prepare"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--journal", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if mode == "detect":
            cmd.add_argument("--bundle", type=Path, required=True)
            cmd.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            if args.out.suffix.lower() != ".npz":
                raise ValueError("Укажите новый файл .npz")
            require_new(args.out)
            rec = read_record(args.journal)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with staging(args.out.parent) as tmp:
                rec.save(tmp / args.out.name)
                require_new(args.out)
                os.rename(tmp / args.out.name, args.out)
        else:
            import json
            result = detect_job(vars(args), lambda s: print(s, file=sys.stderr), lambda: None)
            print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
    except Exception as exc:
        from .worker import explain
        parser.exit(1, explain(exc)+"\n")
