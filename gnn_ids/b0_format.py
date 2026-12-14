"""Portable contract. Reading the model selector never imports PyTorch."""
import hashlib
import json
import math
from pathlib import Path

US = 1_000_000
DECISION_US = US
WINDOW_US = 30 * US
HISTORY_US = 300 * US
NODES = [
    "log_packets", "log_bytes", "log_senders", "log_new_senders",
    "log_hist_packets_per_30", "log_hist_bytes_per_30", "log_hist_senders",
    "delta_log_packets", "delta_log_bytes", "delta_log_senders", "new_fraction",
    "top_packets_share", "top_bytes_share", "no_history", "no_current",
]
EDGES = [
    "log_last_packets", "log_last_bytes", "signed_delta_packets", "signed_delta_bytes",
    "hist_packets_share", "hist_bytes_share", "no_hist_packets", "no_hist_bytes",
]
SHORT = ["log_packets_per_s_5", "log_bytes_per_s_5", "log_min_packets_5"]
SCHEMA = dict(version=3, architecture="B0-last5", score="logit", step_us=DECISION_US,
              history_s=300, window_s=30, recent_s=5, warmup_s=330, gap_s=30,
              node=NODES, edge=EDGES, last5=SHORT, layers=2, parameters=5593,
              head=[58, 24, 24, 1], inputs=["node", "edge_mean", "edge_max", "h2", "last5"])


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def metadata(network, seed, threshold, raw, **extra):
    return dict(SCHEMA, network=network, seed=seed, threshold=float(threshold),
                weights_sha256=sha(raw), technical=False, **extra)


def snapshot(folder, expected=None):
    """Validate bounded files and bind the threshold to the exact bytes later decoded."""
    folder = Path(folder)
    try:
        def bounded(name):
            p = folder / name
            if p.resolve().parent != folder.resolve():
                raise ValueError("Ссылка ведёт за пределы комплекта")
            with p.open("rb") as f:
                b = f.read(1_048_577)
            if not b or len(b) > 1_048_576:
                raise ValueError("Пустой или слишком большой файл модели")
            return b

        raw = bounded("manifest.json")
        m = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(m, dict) or any(m.get(k) != v or type(m[k]) is not type(v)
                                          for k, v in SCHEMA.items()):
            raise ValueError("Нужен пакетный комплект B0 last5 версии 3. Проверьте порядок признаков.")
        if (not isinstance(m.get("network"), str) or not m["network"].strip()
                or len(m["network"]) > 80 or type(m.get("seed")) is not int
                or not 0 <= m["seed"] < 2**32 or type(m.get("threshold")) not in (float, int)
                or not math.isfinite(m["threshold"])):
            raise ValueError("Некорректная сеть, инициализация или порог логита")
        if m.get("technical") is not False:
            raise ValueError("Проверочную модель нельзя использовать. Выберите рабочий комплект B0.")
        buf = bounded("weights.pt")
        if sha(buf) != m.get("weights_sha256"):
            raise ValueError("Контрольная сумма весов не совпадает с манифестом")
        binding = dict(version=3, key="B0-last5", seed=m["seed"], network=m["network"],
                       threshold=float(m["threshold"]), weights_sha256=sha(buf),
                       manifest_sha256=sha(raw), technical=False)
        if expected is not None and binding != expected:
            raise ValueError("Версия изменилась")
        return m, binding, buf
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        if expected is not None:
            raise ValueError("Комплект изменился. Выберите модель заново.") from exc
        raise


def network_id(network):
    key = network.casefold().replace(" ", "").replace("-", "")
    return {
        "cicids2017": "cic", "cicids2017improved": "cic",
        "unswiot": "unsw", "unswiotattacktraces2018": "unsw",
    }.get(key, key)
