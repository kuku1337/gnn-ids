"""Decision and complete, navigable receiver graphs from the map's current frame."""

from math import cos, pi, sin
from pathlib import Path

import os
from .common import staging
from .b0_format import HISTORY_US, WINDOW_US
from .packet_jobs import require_new
from .mapview import draw_edges, interval, keyline, quantity, score_figure, stamp, visible_edges
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W
from .widgets import button, fill, label, row, table


def save_figure(parent, figure, default):
    p, fmt = W.QFileDialog.getSaveFileName(
        parent, "Сохранить рисунок", default, "PNG (*.png);;SVG (*.svg)"
    )
    if p:
        path = Path(p)
        if not path.suffix:
            path = path.with_suffix(".svg" if fmt.startswith("SVG") else ".png")
        try:
            if path.suffix.lower() not in (".png", ".svg"):
                raise ValueError("Поддерживаются PNG и SVG")
            require_new(path)
            with staging(path.parent) as tmp:
                figure.savefig(tmp / path.name, dpi=160, facecolor="white", format=path.suffix[1:].lower())
                require_new(path)
                os.rename(tmp / path.name, path)
            return path
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(
                parent,
                "Сохранение рисунка",
                f"{exc}\nВыберите доступную папку и расширение PNG или SVG.",
            )


class Relations(W.QWidget):
    def __init__(self, receiver, layers):
        super().__init__()
        self.receiver = receiver
        self.complete = receiver
        self.layers = layers
        self.figure = Figure(figsize=(9, 5), facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.canvas.setMinimumSize(300, 160)
        self.zoom = 1.0
        box = W.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self.hbar = W.QScrollBar(C.Qt.Horizontal)
        self.vbar = W.QScrollBar(C.Qt.Vertical)
        for bar in (self.hbar, self.vbar):
            bar.setRange(0, 1000)
            bar.setValue(500)
            bar.valueChanged.connect(self.view)
        grid = W.QGridLayout()
        grid.setSpacing(0)
        grid.addWidget(self.canvas, 0, 0)
        grid.addWidget(self.vbar, 0, 1)
        grid.addWidget(self.hbar, 1, 0)
        box.addLayout(grid, 1)
        self.smaller = button("−", lambda: self.scale(1 / 1.5))
        self.larger = button("+", lambda: self.scale(1.5))
        self.reset_button = button("Сбросить масштаб", self.reset)
        self.smaller.setToolTip("Отдалить рисунок")
        self.larger.setToolTip("Приблизить рисунок")
        self.reset_button.setToolTip("Вернуть масштаб и положение, сохранив выбранную ветвь")
        controls = row(self.smaller, self.larger, self.reset_button)
        controls.addStretch()
        self.via = W.QComboBox()
        self.via.setAccessibleName("Ветвь окружения")
        self.via.addItem("Все входящие связи", None)
        for ip in sorted(e.src for e in receiver.first):
            self.via.addItem("Через " + ip, ip)
        controls.addWidget(self.via)
        self.via.setVisible(bool(receiver.first))
        self.via.currentIndexChanged.connect(self.filter_branch)
        box.addLayout(controls)
        self.canvas.mpl_connect(
            "scroll_event", lambda e: self.scale(1.5 if e.step > 0 else 1 / 1.5)
        )
        if len(receiver.nodes)>60 and receiver.first:
            middle = max(receiver.first, key=lambda e:e.packets).src
            self.via.setCurrentIndex(self.via.findData(middle))
        else:
            self.filter_branch()

    def filter_branch(self, *_):
        from copy import copy
        ip = self.via.currentData()
        self.receiver = r = copy(self.complete)
        if ip:
            r.first = tuple(e for e in r.first if e.src == ip)
            r.second = tuple(e for e in r.second if e.dst == ip)
            r.nodes = {r.ip,ip} | {e.src for e in r.second}
            r.induced = tuple(e for e in r.induced if e.src in r.nodes and e.dst in r.nodes)
        self.figure.clear()
        self.build()
        self.reset()

    def build(self):
        r = self.receiver
        f = self.figure
        self.axis = ax = f.add_axes([0.045, 0.14, 0.91, 0.60])
        ax.axis("off")
        title = "Связи по слоям" if self.layers else "Окружение узла"
        f.text(0.035, 0.95, title, weight="bold", fontsize=14, color="#194b60")
        f.text(0.975, 0.95, stamp(r.frame.end), ha="right", fontsize=9)
        via = self.via.currentData()
        subtitle = f"{r.frame.record}    {r.ip}    {r.status}"
        if via:
            subtitle += f"    ·    Ветвь через {via}    ·    Во всём окружении {len(self.complete.nodes)} IP"
        f.text(0.035, 0.865, subtitle, fontsize=9)
        blue, gold, gray = "#1a6c91", "#af671e", "#8b9ba5"
        first = {e.pair for e in r.first}
        second = {e.pair for e in r.second}
        self.edge_artists = []
        self.headings = []
        if self.layers:
            us = sorted(e.src for e in r.first)
            ws = sorted({e.src for e in r.second})
            pos = {}
            for col, group in enumerate((ws, us, [r.ip])):
                for i, n in enumerate(group):
                    pos[col, n] = (
                        col - 1,
                        0 if len(group) == 1 else 0.93 - 1.86 * i / (len(group) - 1),
                    )
            for level, edges, color in [(0, r.second, gold), (1, r.first, blue)]:
                pairs = [((level, e.src), (level + 1, e.dst)) for e in edges]
                self.edge_artists.append(
                    (
                        pairs,
                        draw_edges(
                            ax,
                            pairs,
                            pos,
                            [color] * len(pairs),
                            [1] * len(pairs),
                            range(len(pairs)),
                            radius=0.055,
                        ),
                    )
                )
            for j, (_, artist) in enumerate(self.edge_artists):
                artist.set_gid("incoming-step-" + str(2 - j))
            self.texts = []
            for (col, n), (x, y) in pos.items():
                self.texts.append(
                    ax.text(
                        x,
                        y,
                        n,
                        ha="center",
                        va="center",
                        fontsize=8,
                        clip_on=True,
                        weight="bold" if col == 2 else "normal",
                        zorder=3,
                        bbox=dict(
                            boxstyle="round,pad=.15",
                            fc="white",
                            ec=gold if col == 0 else blue,
                            lw=0.7,
                        ),
                    )
                )
            for x, name in zip(
                (-1, 0, 1),
                (
                    "Второй шаг: " + quantity(len(ws), "адрес", "адреса", "адресов"),
                    "Первый шаг: " + quantity(len(us), "адрес", "адреса", "адресов"),
                    "Получатель",
                ),
                strict=False,
            ):
                self.headings.append(
                    ax.text(
                        x,
                        1.05,
                        name,
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        fontsize=9,
                        weight="bold",
                    )
                )
            count = (f"Первый шаг · {quantity(len(first), 'переход', 'перехода', 'переходов')}    "
                     f"Второй шаг · {quantity(len(second), 'переход', 'перехода', 'переходов')}")
            self.limit = max(len(us), len(ws), 1)
        else:
            pos = {r.ip: (0.0, 0.0)}
            ring = sorted(r.nodes - {r.ip})
            for i, n in enumerate(ring):
                angle = 2 * pi * i / len(ring)
                pos[n] = (0.93 * cos(angle), 0.92 * sin(angle))
            pairs = [e.pair for e in r.induced]
            colors = [blue if p in first else gold if p in second else gray for p in pairs]
            self.edge_artists.append(
                (
                    pairs,
                    draw_edges(
                        ax, pairs, pos, colors, [1] * len(pairs), range(len(pairs)), radius=0.055
                    ),
                )
            )
            self.texts = []
            for n, (x, y) in pos.items():
                flag = r.frame.scores.get(n, (None, None))[1]
                ax.scatter(
                    [x],
                    [y],
                    s=55 if n == r.ip else 18,
                    zorder=3,
                    fc="white",
                    ec="#bc4038" if flag else blue,
                )
                self.texts.append(
                    ax.annotate(
                        n,
                        (x, y),
                        xytext=(0, -15 if y<0 else 8),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        weight="bold" if n == r.ip else "normal",
                        clip_on=True,
                        zorder=4,
                        bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3),
                    )
                )
            count = (quantity(len(r.nodes), "адрес", "адреса", "адресов") + ", "
                     + quantity(len(pairs), "связь", "связи", "связей"))
            self.limit = len(r.nodes)
        self.full_count = count
        self.scope = f.text(
            0.035,
            0.085,
            count + "    История " + interval(r.frame.end - (HISTORY_US + WINDOW_US), r.frame.end - WINDOW_US) + " UTC",
            fontsize=8,
        )
        handles = [keyline(blue, "К получателю"), keyline(gold, "К отправителям первого шага")]
        if not self.layers:
            handles.append(keyline(gray, "Другие связи"))
        f.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.025, 0.002),
            ncol=3,
            frameon=False,
            fontsize=8,
        )

    def view(self, *_):
        self.smaller.setEnabled(self.zoom > 1)
        self.larger.setEnabled(self.zoom < max(8, self.limit))
        self.reset_button.setEnabled(self.zoom > 1)
        for bar in (self.hbar, self.vbar):
            bar.setVisible(self.zoom > 1)
            bar.setPageStep(max(1, round(1000 / self.zoom)))
        xspan, yspan = 1.42, 1.1

        def limits(full, value):
            half = full / self.zoom
            mid = (2 * value / 1000 - 1) * (full - half)
            return mid - half, mid + half

        self.axis.set(
            xlim=limits(xspan, self.hbar.value()), ylim=limits(yspan, 1000 - self.vbar.value())
        )
        for heading in self.headings:
            heading.set_visible(
                self.axis.get_xlim()[0] <= heading.get_position()[0] <= self.axis.get_xlim()[1]
            )
        for artist in self.texts:
            artist.set_visible(self.limit <= max(12,self.zoom * 12) or artist.get_text()==self.receiver.ip)
        frame = self.receiver.frame
        text = self.full_count
        if self.zoom > 1:
            n = sum(visible_edges(artist, self.axis.viewLim) for _, artist in self.edge_artists)
            text += f"   В поле зрения: {n} связей"
        self.scope.set_text(
            text + "    История " + interval(frame.end - (HISTORY_US + WINDOW_US), frame.end - WINDOW_US) + " UTC"
        )
        self.canvas.draw_idle()

    def scale(self, factor):
        self.zoom = min(max(8, self.limit), max(1.0, self.zoom * factor))
        self.view()

    def reset(self):
        self.zoom = 1.0
        self.hbar.setValue(500)
        self.vbar.setValue(500)
        self.view()


class ReceiverCard(W.QDialog):
    def __init__(self, owner, r):
        super().__init__(owner)
        self.setWindowTitle("Карточка адреса " + r.ip)
        available = self.screen().availableGeometry()
        self.resize(min(975,available.width()-24), min(610,available.height()-54))
        self.receiver = r
        self.pages = W.QTabWidget()
        layout = W.QVBoxLayout(self)
        layout.addWidget(label(f"{r.ip}    ·    {stamp(r.frame.end)}    ·    {owner.bundle.name}"))
        layout.addWidget(self.pages, 1)
        first = W.QWidget()
        form = W.QVBoxLayout(first)
        score = "Нет оценки" if r.score is None else f"{r.score:.7g}"
        info = W.QFormLayout()
        info.addRow("Результат", label(r.status))
        info.addRow("Оценка, логит", label(score))
        info.addRow("Рабочий порог", label(f"{owner.cut:.9g}"))
        info.addRow("Разметка", label(r.truth))
        form.addLayout(info)
        grid = table(["Показатель", "Предыдущие 5 минут", "Текущие 30 секунд"])
        t = r.frame.end - WINDOW_US
        rows = [["Интервал UTC", interval(t - HISTORY_US, t), interval(t, r.frame.end)]]
        rows.extend(
            [name, f"{old:,}".replace(",", " "), f"{new:,}".replace(",", " ")]
            for name, old, new in zip(
                ("Отправители", "Пакеты", "Байты"),
                r.previous,
                r.current,
                strict=False,
            )
        )
        fill(grid, rows)
        grid.verticalHeader().setDefaultSectionSize(22)
        grid.setFixedHeight(127)
        form.addWidget(grid)
        if not r.first:
            form.addWidget(
                label("Входящая история пуста. Наблюдения текущего окна приведены в таблице.")
            )
        fig = score_figure(owner.result["db"], r, owner.cut)
        self.figures = {0: fig}
        score_canvas = FigureCanvasQTAgg(fig)
        score_canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        score_canvas.setMinimumHeight(105)
        form.addWidget(score_canvas, 1)
        self.pages.addTab(first, "Решение")
        for name in ["Окружение узла", "Связи по слоям"]:
            self.pages.addTab(W.QWidget(), name)
        self.pages.currentChanged.connect(self.switch)
        layout.addWidget(label("Стрелки показывают передачу пакетов. Соседство не доказывает участие в атаке."))
        self.views = {}
        self.save_btn = button("Сохранить рисунок", self.export)
        self.save_btn.setToolTip("Сохранить рисунок открытой вкладки карточки в PNG или SVG")
        layout.addLayout(row(self.save_btn, button("Закрыть", self.accept)))

    def switch(self, i):
        if i in self.figures:
            return
        area = Relations(self.receiver, i == 2)
        layout = W.QVBoxLayout(self.pages.widget(i))
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(area)
        self.views[i] = area
        self.figures[i] = area.figure

    def export(self):
        i = self.pages.currentIndex()
        save_figure(self, self.figures[i], ["Решение.png", "Окружение.png", "Слои.png"][i])
