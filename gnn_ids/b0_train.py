"""Train/continue a single-network B0. No test split, threshold search on calibration only."""
import bisect
import math
import os
import sqlite3
import tempfile
from contextlib import closing
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .b0 import Frame, LastFive, batch, device_for, frames, load
from .b0_format import US, metadata, snapshot, network_id
from .common import PACKAGE, read, staging, write
from .packet_jobs import decisions, require_new
from .packets import Recording, read_record
from .storage import _journal_digest, label_rows


def calibrate(rows, hours, check=lambda: None):
    """Rows (logit, block, dst, second, label). Insert tied levels atomically."""
    if not rows or hours <= 0 or not any(r[-1] == 0 for r in rows):
        raise ValueError("Нужны известный штатный фон и ненулевая длительность калибровки")
    limit = math.floor(0.5 * hours + 1e-12)
    rows.sort(key=lambda r: -r[0])
    cut = math.nextafter(rows[0][0], math.inf)
    false = accepted = seen = 0
    spans = {}
    for value, level in groupby(rows, key=lambda r: r[0]):
        for _, block, ip, t, y in level:
            if seen % 4096 == 0:
                check()
            seen += 1
            intervals = spans.setdefault((block,ip), [])
            j = bisect.bisect_left(intervals, (t,))
            start = end = t
            status = {0:0, -1:1, 1:2}[y]
            if j and t - intervals[j-1][1] <= 30:
                j -= 1
                start, last, old = intervals.pop(j)
                end = max(end, last)
                false -= int(old == 0)
                status = max(status, old)
            if j < len(intervals) and intervals[j][0] - end <= 30:
                _, end, old = intervals.pop(j)
                false -= int(old == 0)
                status = max(status, old)
            intervals.insert(j, (start, end, status))
            false += int(status == 0)
        if false > limit:
            break
        cut, accepted = value, false
    return dict(threshold=cut, hours=hours, limit=limit, false=accepted,
                silent=cut>rows[0][0], rate=0.5, keys=len(rows))


def section(block, check, progress):
    r = read_record(block["journal"], check, progress)
    lo = block.get("lo") if block.get("lo") not in ("",None) else r.first
    hi = block.get("hi") if block.get("hi") not in ("",None) else r.last
    if lo < r.first or hi > r.last or lo >= hi:
        raise ValueError("Границы должны быть внутри записи, начало раньше конца")
    if lo != r.first or hi != r.last:
        # The first usable history is open at ceil(lo). Only ticks <= floor(hi) are read.
        a = 0 if lo == r.first else np.searchsorted(r.sec,(lo+US-1)//US,"right")
        b = len(r.sec) if hi == r.last else np.searchsorted(r.sec,hi//US,"right")
        r = Recording(lo, hi, r.ips, r.sec[a:b], r.src[a:b], r.dst[a:b], r.counts[a:b]).check()
    return r


class FrameStore:
    """Anonymous temporary binary arrays, no serialization of executable objects."""
    def __init__(self, file):
        self.file = file
        self.index = []
        self.counts = np.zeros(2, dtype="i8")

    def add(self, f, y):
        known = y >= 0
        idx = f.targets[known]
        if not len(idx):
            return
        self.counts += np.bincount(y[known], minlength=2)
        self.index.append((self.file.tell(), len(f.ips), len(f.attr), len(idx)))
        for a in (f.x, f.edge, f.attr, f.pooled, f.short, idx, y[known]):
            self.file.write(a.tobytes())

    def get(self, i):
        offset,n,m,k = self.index[i]
        self.file.seek(offset)

        def array(kind, *shape):
            dtype = np.dtype(kind)
            buf = self.file.read(dtype.itemsize * math.prod(shape))
            return np.frombuffer(buf, dtype).reshape(shape)
        frame = Frame(0, np.arange(n), array("f4",n,15), array("i8",2,m), array("f4",m,8),
                      array("f4",n,16), array("f4",n,3), array("i8",k))
        return frame, array("i1",k)


def labels(db, block, rec, check):
    db.execute("DROP TABLE IF EXISTS labels")
    db.execute("CREATE TABLE labels(t INTEGER,ip TEXT,y INTEGER,PRIMARY KEY(t,ip)) WITHOUT ROWID")
    partial = any(block.get(k) not in ("",None) for k in ("lo","hi"))
    keys = label_rows(block["labels"], Path(block["journal"]).name, check)
    try:
        db.executemany("INSERT INTO labels VALUES(?,?,?)",
                       ((t//US,ip,y) for t,ip,y in keys if not partial or rec.begin<=t//US<=rec.end))
    except sqlite3.IntegrityError as exc:
        raise ValueError("Повтор пары времени и IP в разметке") from exc
    db.commit()
    return db.execute("SELECT count(*) FROM labels").fetchone()[0]


def inspect_blocks(blocks, data, db, progress, check):
    if not blocks or len({b["network"] for b in blocks}) != 1:
        raise ValueError("Для B0 нужна одна сеть на комплект")
    if any(not Path(b[k]).is_file() for b in blocks for k in ("journal","labels")):
        raise ValueError("Проверьте пути к файлам пакетов и меток")
    summary = []
    end = -1
    for i,b in enumerate(blocks):
        check()
        if b["role"] not in ("train","calibration") or (b["role"]=="train" and summary
                                                        and summary[-1]["role"]=="calibration"):
            raise ValueError("Сначала обучение, затем отдельная калибровка. Другие роли недопустимы.")
        progress(f"Проверка раздела {i+1} · {Path(b['journal']).name}")
        digests = {k:_journal_digest(Path(b[k]),check) for k in ("journal","labels")}
        r = section(b, check, progress)
        if r.first < end:
            raise ValueError("Участки пересекаются или нарушена хронология")
        end = r.last
        expected = labels(db,b,r,check)
        counts = np.zeros(3, dtype="i8")
        for f in frames(r, check=check):
            values = dict(db.execute("SELECT ip,y FROM labels WHERE t=?", (f.t,)))
            try:
                y = np.asarray([values[r.ips[k]] for k in f.ips[f.targets]], dtype="i1")
            except KeyError as exc:
                raise ValueError(f"Нет метки на секунде {f.t} у {exc}. Явно укажите -1 для неизвестных.") from exc
            counts += np.bincount(y.astype("i4")+1, minlength=3)
            if data and b["role"] == "train":
                data.add(f, y)
        if int(counts.sum()) != expected or not expected:
            raise ValueError("Разметка пуста или содержит лишние ключи")
        summary.append(dict(role=b["role"], file=Path(b["journal"]).name, sha256=digests,
                            first=r.first, last=r.last, counts=counts.tolist()))
    if {b["role"] for b in blocks} != {"train","calibration"}:
        raise ValueError("Укажите разделы train и calibration")
    if any(sum(row["counts"][j] for row in summary if row["role"]==role)==0
           for role,j in (("train",1),("train",2),("calibration",1))):
        raise ValueError("Для обучения нужны оба класса, для калибровки нужен штатный фон")
    return summary


def pieces(data, ids):
    size, start = 0, 0
    for j,i in enumerate(ids):
        n = data.index[i][2]
        if j > start and size+n > 300000:
            yield ids[start:j]
            size, start = 0, j
        size += n
    yield ids[start:]


def optimize(model, data, device, network, epochs, progress, check):
    templates = read(PACKAGE/"batches.json")
    key = network.lower()
    bounds = templates.get(key, ())
    n = len(data.index)
    original_layout = bool(bounds and bounds[-1] == n)
    if not original_layout:
        size = {"cic":135, "orion":191, "unsw":165}.get(key,128)
        bounds = [*range(0,n,size), n]
    mass = {"cic":2724, "orion":12768, "unsw":4965}.get(key,1)
    factors = np.asarray(mass/data.counts, dtype="f4")
    mean_weight = 2*mass/int(data.counts.sum())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0015)
    # Keep the frame order independent of the model initialization.
    order_seed = 42
    rng = np.random.default_rng(order_seed)
    steps = 0
    model.train()
    for epoch in range(1,epochs+1):
        order = rng.permutation(n)
        seen = 0
        for j,(a,b) in enumerate(zip(bounds,bounds[1:])):
            if j % 25 == 0:
                progress(f"Эпоха {epoch}/{epochs} · пакет {j+1} из {len(bounds)-1}")
            ids = order[a:b]
            count = sum(data.index[i][3] for i in ids)
            optimizer.zero_grad(set_to_none=True)
            groups = list(pieces(data,ids))
            for part in groups:
                check()
                ff, yy = zip(*(data.get(i) for i in part))
                args, active = batch(ff,device)
                y = np.concatenate(yy)
                seen += len(y)
                z = model(*args)[active]
                loss = F.binary_cross_entropy_with_logits(
                    z, torch.as_tensor(y,device=device,dtype=torch.float32),
                    weight=torch.as_tensor(factors[y],device=device),
                    reduction="sum" if len(groups)>1 else "mean")
                (loss / (mean_weight * (count if len(groups)>1 else 1))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        if seen != data.counts.sum():
            raise RuntimeError("Число учебных примеров не совпало с описью")
    return dict(steps=steps, epochs=epochs, epoch=epochs, selection="last", optimizer="Adam",
                lr=.0015, clip=5, weights=factors.tolist(), counts=data.counts.tolist(),
                reference_batches=original_layout, order_seed=order_seed)


def prepare_job(cfg, fit, progress, check):
    if cfg.get("technical"):
        raise ValueError("Проверочные комплекты недоступны для работы.")
    blocks = cfg["blocks"]
    if not blocks:
        raise ValueError("Откройте манифест с обучением и калибровкой")
    network = blocks[0]["network"]
    fine = cfg.get("training_mode") == "finetune"
    source = cfg.get("source_bundle")
    if fine:
        if not source:
            raise ValueError("Выберите исходную модель для дообучения.")
        _, parent, _ = snapshot(source, cfg.get("expected_model"))
        if network_id(parent["network"]) != network_id(network) and not cfg.get("confirm_transfer"):
            raise ValueError("Сеть модели отличается от сети данных. Подтвердите перенос.")
    elif source or cfg.get("training_mode", "scratch") != "scratch":
        raise ValueError("Проверьте режим обучения и выбор исходной модели.")
    with tempfile.TemporaryFile() as file, closing(sqlite3.connect("")) as db:
        with db:
            data = FrameStore(file) if fit else None
            summary = inspect_blocks(blocks,data,db,progress,check)
            if not fit:
                device, status = device_for("auto")
                return dict(network=network, blocks=summary, device=status, available=device.type=="cuda")
            if cfg.get("preview", summary) != summary:
                raise ValueError("Данные изменились. Повторите проверку.")
            out = Path(cfg["out"]).resolve()
            require_new(out)
            if fine and out.is_relative_to(Path(source).resolve()):
                raise ValueError("Новый комплект должен быть вне исходной модели")
            seed = int(cfg["seed"])
            device, status = device_for("cuda")
            progress(status)
            torch.manual_seed(seed)
            if fine:
                model, parent = load(source,device,cfg.get("expected_model"))
            else:
                model, parent = LastFive().to(device), None
            plan = optimize(model,data,device,network,10,progress,check)
            model.eval()
            rows, hours = [], 0.
            for i,b in enumerate(blocks):
                if b["role"] != "calibration":
                    continue
                progress("Калибровка · 0,5 ложной серии в час")
                rec = section(b,check,progress)
                labels(db,b,rec,check)
                hours += ((rec.last-rec.first+int(rec.last%US==US-1))/US-330)/3600
                current = None
                for t,ip,z in decisions(model,rec,device,check,progress):
                    if t != current:
                        current = t
                        values = dict(db.execute("SELECT ip,y FROM labels WHERE t=?",(t//US,)))
                    rows.append((z,i,ip,t//US,values[ip]))
            cal = calibrate(rows,hours,check)
    for b,s in zip(blocks,summary,strict=True):
        for k,h in s["sha256"].items():
            if _journal_digest(Path(b[k]),check) != h:
                raise ValueError("Данные изменились. Повторите проверку.")
    if fine:
        snapshot(source,parent)
    out.parent.mkdir(parents=True,exist_ok=True)
    with staging(out.parent) as tmp:
        dest = tmp / "bundle"
        dest.mkdir()
        path = dest / "weights.pt"
        torch.save(model.state_dict(),path)
        meta = metadata(network,seed,cal["threshold"],path.read_bytes(),
                        parent=parent,training=plan,calibration=cal,blocks=summary)
        write(dest / "manifest.json",meta)
        _, actual = load(dest,device)
        check()
        require_new(out)
        os.rename(dest,out)
    return dict(bundle=str(out), device=status, model=actual, blocks=summary,
                training=plan, calibration=cal, parent=parent)
