"""One full, directed frame per decision time. Selection never queries the detector."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from math import log1p, pi
from typing import NamedTuple

import numpy as np
from .b0_format import WINDOW_US, HISTORY_US
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from .storage import connect


def clock(us):
    return datetime.fromtimestamp(us / 1e6, UTC).strftime("%H:%M:%S")


def stamp(us):
    return datetime.fromtimestamp(us / 1e6, UTC).strftime("%d.%m.%Y %H:%M:%S UTC")


def interval(lo, hi):
    return f"({clock(lo)}, {clock(hi)}]"


class Edge(NamedTuple):
    src: str
    dst: str
    packets: int
    bytes: int

    @property
    def pair(self):
        return self.src, self.dst


def read_edges(db, lo, hi):
    return tuple(
        Edge(*r)
        for r in db.execute(
            "SELECT src,dst,sum(packets),sum(bytes) FROM edges "
            "WHERE t>? AND t<=? GROUP BY src,dst ORDER BY sum(packets) DESC,src,dst",
            (lo, hi),
        )
    )


@dataclass(frozen=True)
class Frame:
    record: str
    end: int
    history: tuple
    current: tuple
    nodes: frozenset
    scores: dict
    truth: dict


def snapshot(result, end):
    t = end - WINDOW_US
    with connect(result["db"]) as db:
        history = read_edges(db, t - HISTORY_US, t)
        current = read_edges(db, t, end)
        scores = {
            ip: (score, flag)
            for ip, score, flag in db.execute(
                "SELECT dst,score,alarm FROM scores WHERE time=?", (end,)
            )
        }
        truth = dict(db.execute("SELECT dst,y FROM truth WHERE time=?", (end,)))
    return Frame(
        result.get("journal", ""),
        end,
        history,
        current,
        frozenset(n for e in history for n in e.pair),
        scores,
        truth,
    )


def traffic(edges):
    return (
        len(edges),
        sum(e.packets for e in edges),
        sum(e.bytes for e in edges),
    )


class Receiver:
    def __init__(self, frame, ip):
        self.frame, self.ip = frame, ip
        self.first = tuple(e for e in frame.history if e.dst == ip)
        senders = {e.src for e in self.first}
        self.second = tuple(e for e in frame.history if e.dst in senders)
        self.nodes = senders | {ip} | {e.src for e in self.second}
        self.induced = tuple(
            e for e in frame.history if e.src in self.nodes and e.dst in self.nodes
        )
        self.previous = traffic(self.first)
        self.current = traffic([e for e in frame.current if e.dst == ip])
        self.score, self.alarm = frame.scores.get(ip, (None, None))
        self.status = {None: "Нет оценки", 0: "Без тревоги", 1: "Тревога"}[self.alarm]
        self.truth = {None: "Нет разметки", -1: "Неизвестно", 0: "Штатное", 1: "DoS/DDoS"}[
            frame.truth.get(ip)
        ]


def score_figure(db_path, receiver, cut):
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    end = receiver.frame.end
    with connect(db_path) as db:
        rows = list(
            db.execute(
                "SELECT time,score,y FROM scores LEFT JOIN truth USING(time,dst) WHERE dst=? "
                "AND time BETWEEN ? AND ? ORDER BY time",
                (receiver.ip, end - 1800_000_000, end + 1800_000_000),
            )
        )
    fig = Figure(figsize=(8, 3), layout="constrained")
    ax = fig.subplots()
    ax.set_title(f"{receiver.frame.record}   {stamp(end)}   {receiver.ip}", fontsize=9, loc="left")
    ax.scatter([r[0] / 1e6 for r in rows], [r[1] for r in rows], s=12, label="Оценка")
    hits = [r for r in rows if r[2] == 1]
    if hits:
        ax.scatter(
            [r[0] / 1e6 for r in hits],
            [r[1] for r in hits],
            s=46,
            facecolors="none",
            edgecolors="#b8730b",
            label="Разметка DoS/DDoS",
        )
    ax.axhline(cut, ls="--", color="#805295", label="Порог")
    ax.axvline(end / 1e6, color="#398272", label="Решение")
    if len(rows) < 2:
        ax.set_xlim(end / 1e6 - 150, end / 1e6 + 150)
    ax.set(xlabel="Время решения, UTC", ylabel="Логит")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: clock(x * 1e6)))
    ax.legend(fontsize=7, ncol=4, loc="best")
    return fig


def positions_for(nodes, edges, previous):
    """Anchor shared vertices exactly. Place new vertices without reusing occupied slots."""
    retained = {n: previous[n] for n in nodes if n in previous}
    missing = sorted(nodes - retained.keys())
    if not missing:
        return retained
    if not retained and len(nodes) <= 700:
        import networkx as nx

        graph = nx.Graph()
        graph.add_nodes_from(missing)
        graph.add_weighted_edges_from((e.src, e.dst, 1 + log1p(e.packets)) for e in edges)
        xy = nx.spring_layout(graph, seed=42, iterations=35)
        # Use both screen dimensions even for narrow star-shaped networks.
        a = np.array([xy[n] for n in missing])
        a = (
            1.84 * (a - a.min(axis=0)) / np.maximum(np.ptp(a, axis=0), 1e-8) - 0.92
            if len(a) > 1
            else np.zeros((1, 2))
        )
        if len(a) > 40:
            # Preserve the ordering of each axis while giving crowded regions more screen space.
            ranks = np.argsort(np.argsort(a, axis=0, kind="stable"), axis=0, kind="stable")
            a = 0.28 * a + 0.72 * (1.84 * ranks / (len(a) - 1) - 0.92)
        return {n: tuple(v) for n, v in zip(missing, a, strict=False)}
    degree = Counter(n for e in edges for n in e.pair)
    size = max(16, int(np.ceil(np.sqrt(len(nodes) * 2))))
    used = {
        (round((x / 0.99 + 1) * size / 2), round((y / 0.99 + 1) * size / 2))
        for x, y in retained.values()
    }
    slots = [(x, y) for x in range(size + 1) for y in range(size + 1) if (x, y) not in used]
    # A deterministic shuffle spreads arrivals throughout the canvas.
    np.random.default_rng(42).shuffle(slots)
    for n, (x, y) in zip(sorted(missing, key=lambda n: (-degree[n], n)), slots, strict=False):
        retained[n] = ((2 * x / size - 1) * 0.99, (2 * y / size - 1) * 0.99)
    return retained


def edge_paths(pairs, positions, radius=0.035):
    """Keep a path per directed pair, with distinct arcs for reverse directions and loops."""
    keys = set(pairs)
    paths = []
    for a, b in pairs:
        x, y = positions[a]
        u, v = positions[b]
        if a == b:
            angles = np.linspace(-pi / 2, 3 * pi / 2, 16)
            paths.append(
                np.column_stack((x + radius * np.cos(angles), y + radius * (1 + np.sin(angles))))
            )
        elif (b, a) in keys:
            dx = u - x
            dy = v - y
            paths.append(
                np.array([(x, y), ((x + u) / 2 - 0.09 * dy, (y + v) / 2 + 0.09 * dx), (u, v)])
            )
        else:
            paths.append(np.array([(x, y), (u, v)]))
    return paths


def draw_edges(ax, pairs, positions, colors, widths, arrows, style="solid", radius=0.035):
    paths = edge_paths(pairs, positions, radius)
    lines = LineCollection(paths, colors=colors, linewidths=widths, linestyles=style, zorder=1)
    lines.set_gid("directed-edges")
    ax.add_collection(lines)
    heads = []
    inks = []
    for i in arrows:
        a, b = paths[i][-2:]
        delta = b - a
        length = np.linalg.norm(delta)
        if not length:
            continue
        along = delta / length
        normal = np.array([-along[1], along[0]])
        tip = a + 0.73 * delta
        h = min(radius * 0.85, length * 0.29)
        heads.append(
            [tip, tip - h * along + h * 0.48 * normal, tip - h * along - h * 0.48 * normal]
        )
        inks.append(colors[i])
    ax.add_collection(PolyCollection(heads, facecolors=inks, edgecolors="none", zorder=2))
    return lines


def visible_edges(collection, bounds):
    """Count centerlines inside or crossing the viewport, including bent paths and loops."""
    return sum(
        bounds.contains(*path.vertices[0]) or path.intersects_bbox(bounds, filled=False)
        for path in collection.get_paths()
    )


def quantity(n, singular, few, many):
    word = many if 11 <= n % 100 <= 14 else {1: singular, 2: few, 3: few, 4: few}.get(n % 10, many)
    return f"{n} {word}"


def keyline(color, name, **kw):
    return Line2D([], [], color=color, label=name, **kw)


class Drawing:
    def __init__(self):
        self.figure = Figure(dpi=100, facecolor="white")
        self.positions = {}
        self.zoom = 1.0
        self.center = (0.0, 0.0)
        self.layers = {}
        self.node_artists = {}
        self.labels = ()

    def plot(self, frame, ip, overlay, search_ip="", focus=None):
        if focus:
            from dataclasses import replace
            history = tuple(dict.fromkeys(focus.first + focus.second))
            current = tuple(e for e in frame.current if e.dst==ip)
            frame = replace(frame,history=history,current=current,nodes=frozenset(focus.nodes))
        fig = self.figure
        fig.clear()
        ax = self.axis = fig.add_axes([0.035, 0.17, 0.93, 0.59])
        ax.axis("off")
        current_nodes = {n for e in frame.current for n in e.pair}
        layout_nodes = frame.nodes | current_nodes
        self.positions = positions_for(layout_nodes, frame.history + frame.current, self.positions)
        if focus and len(layout_nodes) <= 18:
            senders = {e.src for e in focus.first} - {ip}
            other = set(layout_nodes) - senders - {ip}
            self.positions[ip] = (.77, 0.)
            for keys,x in ((senders, 0. if other else -.77), (other,-.77)):
                for i,node in enumerate(sorted(keys)):
                    self.positions[node]=(x,0. if len(keys)==1 else .88-1.76*i/(len(keys)-1))
        visible = frame.nodes
        if overlay:
            visible = visible | current_nodes
        if ip in self.positions:
            visible = visible | {ip}
        self.labels = sorted(visible)
        cx, cy = self.center
        half = 1.08 / self.zoom
        ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half))
        self.layers = {}
        for kind, edges in (
            ("history", frame.history),
            ("current", frame.current if overlay else ()),
        ):
            pairs = sorted((e.pair for e in edges), key=lambda p: (ip in p, p[1] == ip))
            current = kind == "current"
            color = "#168764" if current else "#9eabb8"
            selected_color = "#006b42" if current else "#176894"
            colors = [
                selected_color
                if dst == ip
                else ("#0c846a" if current else "#ae701b")
                if src == ip
                else color
                for src, dst in pairs
            ]
            widths = [1.45 if ip in pair else 0.62 for pair in pairs]
            arrows = [i for i, pair in enumerate(pairs) if focus or ip in pair or self.zoom >= 1.8]
            self.layers[kind] = (
                pairs,
                draw_edges(
                    ax,
                    pairs,
                    self.positions,
                    colors,
                    widths,
                    arrows,
                    "--" if current else "solid",
                    radius=0.032 / self.zoom,
                ),
            )
            self.layers[kind][1].set_gid(kind + "-pairs")
        self.node_artists = {}
        dense = len(visible) > 120
        group = self.labels
        if group:
            flags = [frame.scores.get(n, (None, None))[1] for n in group]
            colors = [{None: "#ffffff", 0: "#92c7dc", 1: "#d34c46"}[f] for f in flags]
            xy = np.array([self.positions[n] for n in group])
            artist = ax.scatter(
                *xy.T,
                s=10 if dense and self.zoom < 1.8 else 26,
                marker="o",
                facecolors=colors,
                edgecolors="#536777",
                linewidths=0.65,
                zorder=3,
                picker=5,
            )
            self.node_artists[artist] = group
        if ip in visible:
            x, y = self.positions[ip]
            ax.scatter(
                [x], [y], s=86, facecolors="none", edgecolors="#182c3b", linewidths=1.5, zorder=4
            )
        labels = self.labels if self.zoom >= 1.8 or len(visible) <= 12 else dict.fromkeys((ip, search_ip))
        for n in labels:
            if n not in visible:
                continue
            x, y = self.positions[n]
            if abs(x - cx) > half or abs(y - cy) > half:
                continue
            aligned = focus and len(layout_nodes) <= 18
            dx = 6 if aligned else 4
            ax.annotate(
                n,
                (x, y),
                xytext=((-dx if x > cx else dx), 0 if aligned else (5 if y < cy + half*.8 else -13)),
                va="center" if aligned else "baseline",
                ha="right" if x>cx else "left",
                textcoords="offset points",
                fontsize=8 if n == ip else 7,
                weight="bold" if n == ip else "normal",
                clip_on=True,
                zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.4),
            )
        title = "Входящие связи   ·   "+ip if focus else "Карта сети"
        fig.text(0.025, 0.98, title, va="top", weight="bold", fontsize=12, color="#194b60")
        self.export_date = fig.text(
            0.975, 0.965, stamp(frame.end), ha="right", va="top", fontsize=9, visible=False
        )
        summary = (
            quantity(len(frame.nodes), "адрес", "адреса", "адресов")
            + ", "
            + quantity(len(frame.history), "связь", "связи", "связей")
        )
        if overlay:
            summary += "     Текущие 30 с: " + quantity(
                len(frame.current), "связь", "связи", "связей"
            )
        fig.text(0.025, 0.865, summary, fontsize=9)
        if self.zoom > 1:
            historical = visible_edges(self.layers["history"][1], ax.viewLim)
            scope = f"В поле зрения: {historical} из {len(frame.history)} исторических связей"
            if overlay:
                visible_current = visible_edges(self.layers["current"][1], ax.viewLim)
                scope += f", {visible_current} из {len(frame.current)} текущих"
            fig.text(0.025, 0.805, scope, fontsize=8)
        self.export_source = fig.text(
            0.975,
            0.89,
            (frame.record if len(frame.record) <= 28 else frame.record[:18] + "…" + frame.record[-9:]),
            ha="right",
            fontsize=8,
            visible=False,
        )
        fig.text(
            0.025,
            0.104,
            f"История {interval(frame.end - (HISTORY_US + WINDOW_US), frame.end - WINDOW_US)} UTC"
            + (f"    Увеличение ×{self.zoom:.1f}" if self.zoom > 1 else ""),
            fontsize=8,
        )
        if not frame.history or (ip and not any(e.dst == ip for e in frame.history)):
            r = Receiver(frame, ip)
            msg = (
                f"{ip}: {r.status}. Входящая история пуста. Сейчас пакетов {r.current[1]}."
                if ip
                else f"История пуста. В текущем окне {len(frame.current)} связей."
            )
            ax.text(
                0.01,
                0.02,
                msg,
                transform=ax.transAxes,
                fontsize=8,
                bbox=dict(fc="white", ec="none"),
            )
        legend = [
            keyline(c, n, marker="o", linestyle="none", markeredgecolor="#536777", markersize=5)
            for c, n in [
                ("#d34c46", "Тревога"),
                ("#92c7dc", "Без тревоги"),
                ("white", "Нет оценки"),
            ]
        ]
        legend.append(keyline("#182c3b", "Выбранный IP", marker="o", mfc="none", linestyle="none"))
        if ip and frame.history:
            legend.extend([keyline("#176894", "К IP"), keyline("#ae701b", "От IP")])
        if overlay:
            legend.append(keyline("#168764", "Текущие 30 с", ls="--"))
        fig.legend(
            handles=legend,
            loc="lower left",
            bbox_to_anchor=(0.017, -0.005),
            ncol=len(legend),
            frameon=False,
            fontsize=7,
            handlelength=1.4,
            columnspacing=0.65,
        )
