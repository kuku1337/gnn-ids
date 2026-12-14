"""Compact disk-backed journal for mapping, key checks and browsing results."""

import os
import csv
import gzip
import hashlib
import sqlite3
from ipaddress import ip_address
from pathlib import Path
from .common import is_gzip
from .b0_format import DECISION_US


def check_destination(journal, bundle, out):
    """Check both the directory entry and its target, including NTFS hard links."""
    dest = out.resolve()
    root = bundle.resolve()
    if (out.absolute().is_relative_to(bundle.absolute())
            or out.parent.resolve().is_relative_to(root) or dest.is_relative_to(root)):
        raise ValueError("Нельзя сохранять прогнозы внутри комплекта модели")
    if dest == journal.resolve():
        raise ValueError("Файл результата совпадает с исходным журналом")
    try:
        existing = out.stat()
    except FileNotFoundError:
        return
    if os.path.samestat(existing, journal.stat()):
        raise ValueError("Файл результата совпадает с исходным журналом")

    def fail(error):
        raise error

    for folder, dirs, files in root.walk(on_error=fail):
        dirs[:] = [d for d in dirs if not (folder / d).is_junction()]
        for name in files:
            if os.path.samestat(existing, (folder / name).stat()):
                raise ValueError("Файл результата совпадает с файлом комплекта модели")


class Database(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


def connect(path):
    db = sqlite3.connect(path, factory=Database)
    db.row_factory = sqlite3.Row
    return db


def initialize(db):
    db.executescript("""
        CREATE TABLE edges(t INTEGER,src TEXT,dst TEXT,packets INTEGER,bytes INTEGER);
        CREATE TABLE addresses(ip TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE scores(time INTEGER,dst TEXT,score REAL,alarm INTEGER,PRIMARY KEY(time,dst)) WITHOUT ROWID;
        CREATE TABLE truth(time INTEGER,dst TEXT,y INTEGER,PRIMARY KEY(time,dst)) WITHOUT ROWID;
    """)


def indexes(db):
    db.executescript("""
        CREATE INDEX edge_time ON edges(t);
        CREATE INDEX score_dst ON scores(dst,time);
        CREATE INDEX alarms ON scores(time,dst) WHERE alarm=1;
    """)


def open_text(path):
    return (
        gzip.open(path, "rt", encoding="utf-8-sig", newline="")
        if is_gzip(path)
        else open(path, encoding="utf-8-sig", newline="")
    )


def label_rows(path, record, check=lambda: None):
    classes = {"штатное": 0, "DoS/DDoS": 1, "неизвестно": -1}
    classes.update({"1": 1, "0": 0, "-1": -1})
    with open_text(path) as f:
        rows = csv.DictReader(f)
        if not {"journal", "decision_us", "dst", "class"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: нужны journal,decision_us,dst,class")
        for i, r in enumerate(rows, 2):
            if i % 32768 == 0:
                check()
            try:
                if r["journal"] != record:
                    raise ValueError(f"ожидалось имя журнала {record}")
                stamp = int(r["decision_us"])
                if stamp < 0 or stamp % DECISION_US:
                    raise ValueError(f"decision_us вне сетки 1 с")
                if r["class"] not in classes:
                    raise ValueError("неизвестное обозначение класса")
                yield stamp, str(ip_address(r["dst"])), classes[r["class"]]
            except (TypeError, ValueError) as e:
                raise ValueError(f"{path}, строка {i}: {e}") from e


def load_truth(db, path, record, check):
    for t, d, y in label_rows(path, record, check):
        try:
            db.execute("INSERT INTO truth VALUES(?,?,?)", (t, d, y))
        except sqlite3.IntegrityError as e:
            raise ValueError(f"{path}: повтор или противоречие у {record}, {t}, {d}") from e


def compare(database, labels, record, check):
    with connect(database) as db:
        db.execute("DELETE FROM truth")
        load_truth(db, labels, record, check)
        if not db.execute("SELECT 1 FROM truth LIMIT 1").fetchone():
            raise ValueError("Файл разметки пуст")
        bad = db.execute(
            "SELECT time,dst FROM truth EXCEPT SELECT time,dst FROM scores LIMIT 1"
        ).fetchone()
        if bad:
            raise ValueError(
                f"Нет оценки для ключа {record}, {bad[0]}, {bad[1]} — проверьте запись, прогрев и границу"
            )
        rows = dict(
            ((r[0], r[1]), r[2])
            for r in db.execute(
                "SELECT y,alarm,count(*) FROM truth JOIN scores USING(time,dst) WHERE y>=0 GROUP BY y,alarm"
            )
        )
        tp, fp, fn, tn = [rows.get(pair, 0) for pair in [(1, 1), (0, 1), (1, 0), (0, 0)]]
        metrics = dict(tp=tp, fp=fp, fn=fn, tn=tn, positive=tp + fn, normal=fp + tn)
        counts = {-1: 0, 0: 0, 1: 0}
        for i, (status,) in enumerate(db.execute("""
            SELECT CASE WHEN max(y)=1 THEN 1 WHEN min(coalesce(y,-1))<0 THEN -1 ELSE 0 END
            FROM series a JOIN scores s ON s.dst=a.dst AND s.time BETWEEN a.time AND a.last
            LEFT JOIN truth t ON s.dst=t.dst AND s.time=t.time WHERE s.alarm=1
            GROUP BY a.time,a.dst""")):
            if i % 512 == 0:
                check()
            counts[status] += 1
        metrics.update(false=counts[0], confirmed=counts[1], uncertain=counts[-1])
        metrics["unknown"] = db.execute("SELECT count(*) FROM scores").fetchone()[0] - sum(rows.values())
        check()
        return metrics


def journal_version(path):
    """Bind a job to a file identity. The worker also checks the full digest."""
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), device=stat.st_dev, file=stat.st_ino,
                size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _journal_digest(path, check):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            check()
            sha.update(block)
    return sha.hexdigest()
