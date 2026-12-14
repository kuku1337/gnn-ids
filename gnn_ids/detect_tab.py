from concurrent.futures import ThreadPoolExecutor
from ipaddress import ip_address
from pathlib import Path
from uuid import uuid4

from .common import ROOT, is_gzip
from .b0_format import snapshot as bundle_snapshot, DECISION_US
from .mapview import Drawing, Receiver, clock, snapshot, stamp, quantity
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6 import QtCore as C, QtGui as G
from PySide6 import QtWidgets as W
from .receiver_card import ReceiverCard, save_figure
from .storage import connect, journal_version
from .widgets import JobLog, ModelPicker, short_name, button, field, fill, label, open_file, row, table


class Detection(W.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.result = self.state = self.receiver = None
        self.selected_ip = ""
        self.generation = 0
        self.pending = self.request = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.metrics = None
        self.last_log = ""
        self.journal = field()
        self.out = field()
        for item in (self.journal, self.out):
            item.setParent(self)
            item.hide()
        main = W.QVBoxLayout(self)
        main.setContentsMargins(8, 5, 8, 5)
        main.setSpacing(3)
        self.file_label = label("Запись не выбрана")
        self.file_label.setWordWrap(False)
        self.file_label.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.file_label.setMinimumWidth(113)
        self.start = button("Начать анализ", self.detect, True)
        self.start.setShortcut("Ctrl+Return")
        self.start.setToolTip("Выберите запись и модель · Ctrl+Enter")
        self.models = ModelPicker()
        self.models.setMaximumWidth(310)
        self.models.selected.connect(self.selected_model)
        self.models.failed.connect(self.win.error)
        self.auto_out = True
        bar = row(button("Открыть запись", self.pick_journal), self.file_label,
                  self.models, self.start, button("Сведения", self.info))
        bar.setStretch(1, 1)
        bar.setStretch(2, 1)
        main.addLayout(bar)
        self.summary = label()
        self.summary.setWordWrap(False)
        self.summary.setStyleSheet("color:#17556e;font-weight:600")
        self.folder_button = button("Открыть папку результата", self.show_destination)
        self.folder_button.hide()
        self.next_file = button("Куда сохранить…", self.pick_out)
        self.notice = label()
        self.notice.setStyleSheet("color:#176652; margin-left:12px; padding-left:10px; border-left:1px solid #acbec9")
        self.notice.setWordWrap(False)
        self.notice.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.notice.hide()
        self.notice_timer = C.QTimer(self, interval=4500, singleShot=True)
        self.notice_timer.timeout.connect(self.notice.hide)
        result_bar = row(self.summary)
        result_bar.addWidget(self.notice, 1)
        result_bar.addStretch(0)
        result_bar.addWidget(self.folder_button)
        result_bar.addWidget(self.next_file)
        main.addLayout(result_bar)
        self.feedback = label("")
        self.feedback.setStyleSheet("color:#91332d")
        main.addWidget(self.feedback)
        self.intro = W.QWidget()
        intro = W.QVBoxLayout(self.intro)
        intro.addStretch(1)
        self.intro_title = title = label()
        title.setStyleSheet("font-size:20px;font-weight:600;color:#194b60")
        title.setAlignment(C.Qt.AlignCenter)
        intro.addWidget(title)
        hint = label("PCAP, пакетный CSV или NPZ    ·    Прогрев 330 с    ·    Решение каждую секунду")
        hint.setAlignment(C.Qt.AlignCenter)
        intro.addWidget(hint)
        intro.addStretch(2)
        main.addWidget(self.intro, 1)
        self.workspace = W.QWidget()
        main.addWidget(self.workspace, 1)
        area = W.QVBoxLayout(self.workspace)
        area.setSpacing(3)
        area.setContentsMargins(0, 0, 0, 0)
        split = W.QSplitter()
        area.addWidget(split, 1)
        left = W.QWidget()
        ll = W.QVBoxLayout(left)
        ll.setSpacing(3)
        ll.setContentsMargins(0, 0, 0, 0)
        self.ip = field()
        self.ip.setPlaceholderText("Найти IP")
        self.ip.setAccessibleName("IP для поиска")
        self.ip.setToolTip("Введите IPv4 или IPv6 и нажмите Enter или «Найти»")
        self.ip.setMaximumWidth(186)
        self.ip.returnPressed.connect(self.search)
        self.current = W.QCheckBox("Текущий трафик")
        self.current.setToolTip("Показать пакеты за последние 30 секунд поверх истории")
        self.focus = W.QCheckBox("Входящие связи")
        self.focus.setToolTip("Показать два шага входящих связей выбранного IP")
        self.focus.setChecked(True)
        self.focus.toggled.connect(self.render)
        self.card_btn = button("Карточка адреса", self.show_card)
        self.search_button = button("Найти", self.search)
        self.search_button.setEnabled(False)
        self.search_button.setToolTip("Проверить адрес по всей записи · Enter")
        self.search_notice = label()
        self.search_notice.hide()
        area.insertWidget(0, self.search_notice)
        self.ip.textChanged.connect(self.query_changed)
        controls = row(self.ip, self.search_button, self.card_btn)
        controls.addStretch()
        self.tools = []
        for title, callback in [
            ("−", lambda: self.zoom(1 / 1.5)),
            ("+", lambda: self.zoom(1.5)),
            ("Сбросить масштаб", self.reset_view),
        ]:
            self.tools.append(button(title, callback))
            controls.addWidget(self.tools[-1])
        for item, tip in zip(self.tools, ("Отдалить карту", "Приблизить карту",
                                         "Вернуть масштаб и положение карты, сохранив фильтры")):
            item.setToolTip(tip)
            item.setAccessibleName(tip)
        ll.addLayout(controls)
        self.drawing = Drawing()
        self.canvas = FigureCanvasQTAgg(self.drawing.figure)
        self.canvas.setMinimumSize(320, 235)
        self.canvas.mpl_connect("button_press_event", self.mouse_down)
        self.canvas.mpl_connect("button_release_event", self.mouse_up)
        self.canvas.mpl_connect("scroll_event", self.wheel)
        self.drag = None
        ll.addWidget(self.canvas, 1)
        self.export_btn = button("Сохранить рисунок", self.pick_export)
        self.edges_btn = button("Таблица связей", self.all_edges)
        self.edges_btn.setToolTip("Связи всех адресов за выбранный период, независимо от фильтра карты")
        self.export_btn.setToolTip("Сохранить вид карты в PNG или SVG")
        actions = row(self.edges_btn, self.current, self.focus)
        actions.addStretch()
        actions.addWidget(self.export_btn)
        ll.addLayout(actions)
        split.addWidget(left)
        right = W.QWidget()
        rr = W.QVBoxLayout(right)
        rr.setSpacing(3)
        rr.setContentsMargins(5, 0, 0, 0)
        self.alert_title = label("Тревоги")
        self.alert_title.setStyleSheet("font-weight:600")
        rr.addWidget(self.alert_title)
        self.alarms = table(["Время UTC", "Получатель"])
        self.alarms.setMinimumWidth(175)
        self.alarms.currentCellChanged.connect(self.jump)
        self.alarms.cellActivated.connect(self.jump)
        self.alarms.cellClicked.connect(self.revisit)
        self.seconds = W.QCheckBox("Отдельные срабатывания")
        self.seconds.toggled.connect(self.change_list)
        rr.addWidget(self.seconds)
        rr.addWidget(self.alarms, 1)
        self.pager = W.QWidget()
        self.pagen = label("")
        self.back = button("‹", lambda: self.change_page(-1))
        self.forward = button("›", lambda: self.change_page(1))
        self.back.setToolTip("Предыдущая страница тревог")
        self.forward.setToolTip("Следующая страница тревог")
        pager = row(self.back, self.pagen, self.forward)
        pager.setContentsMargins(0, 0, 0, 0)
        self.pager.setLayout(pager)
        rr.addWidget(self.pager)
        rr.addWidget(button("Сверить с разметкой", self.pick_truth))
        self.quality_summary = label()
        rr.addWidget(self.quality_summary)
        self.details_btn = button("Показатели ▸", self.toggle_quality)
        rr.addWidget(self.details_btn)
        self.quality = label("")
        rr.addWidget(self.quality)
        rr.addStretch()
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setSizes([870, 247])
        self.scale = W.QSlider(C.Qt.Horizontal)
        self.when = label("")
        self.when.setWordWrap(False)
        self.play = button("▶", self.play_pause)
        self.step_back = button("−1 с", lambda: self.step(-1))
        self.step_next = button("+1 с", lambda: self.step(1))
        area.addLayout(
            row(
                self.step_back,
                self.play,
                self.scale,
                self.step_next,
                self.when,
            )
        )
        self.scale.setAccessibleName("Время решения по секундам")
        self.play.setAccessibleName("Воспроизведение")
        self.play.setToolTip("Начать или приостановить просмотр по секундам")
        self.timer = C.QTimer(self, interval=850)
        self.timer.timeout.connect(lambda: self.step(1))
        self.poll = C.QTimer(self, interval=20)
        self.poll.timeout.connect(self.deliver)
        self.poll.start()
        self.scale.valueChanged.connect(self.refresh)
        self.current.toggled.connect(self.render)
        self.journal.textChanged.connect(self.journal_changed)
        self.bundle = self.cut = self.model = self.card = None
        self.clear()

    def selected_model(self):
        self.bundle = self.models.folder
        self.model = self.models.binding
        self.cut = self.model["threshold"] if self.model else None
        self.clear()

    def set_bundle(self, path):
        return self.models.choose(path)

    def show_destination(self):
        if not self.result:
            return
        files = [Path(self.result[k]) for k in ("out", "series_file")]
        if not all(p.is_file() for p in files):
            return self.win.error("Файл результата перемещён. Проверьте пути в сведениях.")
        if not G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(files[0].parent))):
            self.win.error(f"Не удалось открыть папку {files[0].parent}")

    def show_notice(self, text, path):
        self.notice.setText(text + short_name(path, 22))
        self.notice.setToolTip(str(path))
        self.notice.show()
        self.notice_timer.start()

    def toggle_quality(self):
        show = self.quality.isHidden()
        self.quality.setVisible(show)
        self.details_btn.setText("Показатели " + ("▾" if show else "▸"))

    def update_intro(self, busy=False):
        if busy:
            text = "Идёт анализ записи"
        elif not self.model:
            text = "Откройте свою модель или создайте её на вкладке «Обучение»"
        elif not self.journal.text():
            text = "Откройте запись пакетов"
        else:
            text = "Можно начать анализ"
        self.intro_title.setText(text)

    def clear(self):
        if self.win.proc and self.win.operation in ("detect", "compare"):
            self.win.cancel()
        self.job_id = self.comparison_id = None
        if self.card is not None:
            self.card.reject()
        self.card_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.rows = []
        self.alert_title.setText("Тревоги")
        self.timer.stop()
        self.play.setText("▶")
        self.result = self.state = self.receiver = self.request = self.metrics = None
        self.generation += 1
        self.selected_ip = ""
        self.search_ip = ""
        self.query_pending = True
        self.ip.clear()
        self.search_button.setEnabled(False)
        self.search_notice.hide()
        self.notice_timer.stop()
        self.notice.hide()
        self.feedback.clear()
        self.feedback.hide()
        self.summary.clear()
        self.summary.setToolTip("")
        self.folder_button.hide()
        self.next_file.setVisible(bool(self.journal.text()))
        self.quality_summary.setText("Разметка не загружена")
        self.details_btn.hide()
        self.details_btn.setText("Показатели ▸")
        self.quality.clear()
        self.quality.hide()
        self.workspace.hide()
        self.intro.show()
        self.pager.hide()
        self.update_intro()
        self.start.setEnabled(bool(self.journal.text()) and self.model is not None)
        self.alarms.setRowCount(0)
        self.drawing.positions = {}
        self.drawing.node_artists = {}
        self.drawing.layers.clear()
        self.drawing.zoom = 1.0
        self.drawing.center = (0.0, 0.0)
        self.drawing.figure.clear()
        self.current.setChecked(False)
        self.focus.setChecked(True)

    def journal_changed(self, *_):
        self.clear()
        self.file_label.setText(short_name(self.journal.text(), 23))
        self.file_label.setToolTip(self.journal.text())

    def info(self):
        dlg = W.QDialog(self)
        dlg.setWindowTitle("Сведения об анализе")
        screen = self.screen().availableGeometry()
        dlg.resize(min(835, screen.width() - 36), min(562, screen.height() - 54))
        base = W.QVBoxLayout(dlg)
        form = W.QFormLayout()
        form.setContentsMargins(6, 4, 6, 4)
        form.setVerticalSpacing(2)
        r = self.result or {}
        for key, value in [
            ("Запись", self.journal.text() or "Не выбрана"),
            ("Сеть", (self.model or {}).get("network")),
            ("Путь модели", str(self.bundle) if self.bundle else None),
            ("Модель", self.bundle.name if self.bundle else "Не выбрана"),
            ("Версия", "B0 last5 · v3 · 58 входов"),
            ("SHA-256 весов", (self.model or {}).get("weights_sha256", "—")),
            ("SHA-256 описания", (self.model or {}).get("manifest_sha256", "—")),
            ("SHA-256 записи", r.get("journal_sha256", "—")),
            ("Инициализация", (self.model or {}).get("seed")),
            ("Рабочий порог", self.cut),
            ("Устройство", r.get("device", "Доступно после анализа")),
            ("Пар «секунда и IP»", r.get("count")),
            ("Срабатываний", r.get("alarms")),
            ("Серий", r.get("series")),
            ("История", "5 минут"),
            ("Окно решения", "30 с · последние 5 с · шаг 1 с"),
            ("Файл серий", r.get("series_file")),
            ("Файл прогнозов", r.get("out")),
            ("Следующий анализ", self.out.text() if not r or self.out.text() != r.get("out") else None),
        ]:
            if value not in ("", None, "—"):
                item = label(str(value))
                item.setWordWrap(False)
                item.setMinimumWidth(item.sizeHint().width())
                item.setToolTip(str(value))
                form.addRow(key, item)
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(W.QFrame.NoFrame)
        panel = W.QWidget()
        panel.setLayout(form)
        area.setWidget(panel)
        base.addWidget(area)
        if self.last_log:
            log = JobLog(base, self.last_log)
            log.setMaximumHeight(74)
        base.addWidget(button("Закрыть", dlg.accept))
        dlg.exec()

    def set_journal(self, p):
        journal = Path(p).absolute()
        if self.journal.text() == str(journal):
            self.journal_changed()
        else:
            self.journal.setText(str(journal))
        self.auto_out = True
        self.new_path()

    def new_path(self):
        p = Path(self.journal.text())
        stem = (p.with_suffix("") if is_gzip(p) else p).stem
        self.out.setText(str(ROOT / "results" / f"{stem[:90]}-{uuid4().hex[:8]}.csv"))
        self.next_file.setToolTip("Файл прогнозов следующего запуска\n" + self.out.text())

    def pick_journal(self):
        p = open_file(self, "Открыть запись", "Пакеты (*.npz *.pcap *.pcapng *.pcap.gz *.pcapng.gz *.cap *.csv *.csv.gz)")
        if p:
            self.set_journal(p)

    def pick_out(self):
        p = W.QFileDialog.getSaveFileName(
            self, "Файл прогнозов следующего запуска", self.out.text(), "CSV (*.csv);;Сжатый CSV (*.csv.gz)"
        )[0]
        if p:
            self.auto_out = False
            self.out.setText(p)
            self.next_file.setToolTip("Файл прогнозов следующего запуска\n" + p)
            self.show_notice("Следующий файл · ", p)

    def detect(self):
        if self.win.proc:
            return
        if self.cut is None:
            return self.win.error("Откройте папку модели или сначала обучите модель.")
        if not self.journal.text() or not self.out.text():
            return self.win.error("Выберите запись и путь следующего анализа.")
        if self.auto_out and Path(self.out.text()).exists():
            self.new_path()
        self.clear()
        try:
            version = journal_version(self.journal.text())
            bundle_snapshot(self.bundle, self.model)
        except ValueError as exc:
            self.models.choose("")
            return self.win.error(exc)
        except OSError as exc:
            return self.win.error(f"Не удалось открыть запись. {exc}")
        self.job_id = uuid4().hex
        self.win.work(
            "detect",
            dict(
                journal=self.journal.text(),
                journal_version=version,
                job_id=self.job_id,
                expected_model=self.model,
                out=self.out.text(),
                bundle=str(self.bundle),
                db=str(self.win.temp / f"map-{self.job_id}.db"),
            ),
            self.open_result,
        )

    def open_result(self, r):
        if self.job_id is None or r.get("job_id") != self.job_id:
            return
        self.clear()
        if r["model"] != self.model:
            return self.win.error("Комплект модели изменился. Выберите модель заново.")
        try:
            bundle_snapshot(self.bundle, self.model)
        except ValueError as exc:
            return self.win.error(exc)
        try:
            current = journal_version(self.journal.text())
        except OSError:
            current = None
        if current != r["journal_version"]:
            return self.win.error("Исходный журнал изменился. Откройте журнал заново.")
        self.cut = r["model"]["threshold"]
        self.result = r
        self.page = 0
        text = quantity(r["series"], "серия тревог", "серии тревог", "серий тревог")
        self.summary.setText("Анализ завершён · " + (text if r["series"] else "тревог нет"))
        self.folder_button.setToolTip(r["out"] + "\n" + r["series_file"])
        self.folder_button.show()
        self.auto_out = True
        self.new_path()
        for control in (self.alert_title, self.seconds, self.alarms):
            control.setVisible(bool(r["series"]))
        self.seconds.setEnabled(bool(r["series"]))
        self.first = r["first"]
        self.last = max(self.first, r["last"] // DECISION_US * DECISION_US)
        with C.QSignalBlocker(self.scale):
            self.scale.setRange(0, (self.last - self.first) // DECISION_US)
            self.scale.setValue(0)
        with C.QSignalBlocker(self.seconds):
            self.seconds.setChecked(False)
        self.load_alerts()
        self.intro.hide()
        self.workspace.show()
        if self.rows:
            self.alarms.selectRow(0)
        else:
            with connect(r["db"]) as db:
                first = db.execute(
                    "SELECT time,dst FROM scores ORDER BY time,dst LIMIT 1"
                ).fetchone()
            if first:
                self.select(first[1], first[0])
            else:
                self.refresh()

    def change_list(self, *_):
        if self.result:
            self.page = 0
            self.load_alerts()
            self.sync_row()

    def load_alerts(self):
        all_ticks = self.seconds.isChecked()
        self.total = self.result["alarms" if all_ticks else "series"]
        title = "Секунды тревог" if all_ticks else "Начала серий"
        self.alert_title.setText(f"{title} ({self.total})" if self.total else "Тревог нет")
        query = "scores WHERE alarm=1" if all_ticks else "series"
        with connect(self.result["db"]) as db:
            self.rows = list(db.execute(f"SELECT time,dst,score FROM {query} "
                             "ORDER BY time,dst LIMIT 100 OFFSET ?", (self.page * 100,)))
        with C.QSignalBlocker(self.alarms):
            fill(self.alarms, [[clock(t), ip] for t, ip, _ in self.rows])
        pages = max(1, (self.total + 99) // 100)
        self.pager.setVisible(pages > 1)
        self.back.setEnabled(self.page > 0)
        self.forward.setEnabled(self.page + 1 < pages)
        self.pagen.setText(f"{self.page + 1} из {pages}")

    def change_page(self, delta):
        self.page = max(0, min(self.page + delta, (self.total - 1) // 100))
        self.load_alerts()
        self.sync_row()

    def sync_row(self):
        end = self.first + self.scale.value()*DECISION_US
        with C.QSignalBlocker(self.alarms):
            self.alarms.clearSelection()
            for i,(t,ip,_) in enumerate(self.rows):
                if t == end and ip == self.selected_ip:
                    self.alarms.selectRow(i)
                    break

    def revisit(self, i, *_):
        if 0 <= i < len(self.rows):
            moment, ip, _ = self.rows[i]
            if self.query_pending or self.selected_ip != ip or self.first + self.scale.value() * DECISION_US != moment:
                self.jump(i)

    def jump(self, i, *_):
        if self.result and 0 <= i < len(self.rows):
            end, ip, _ = self.rows[i]
            self.select(ip, end)

    def select(self, ip, end=None):
        self.timer.stop()
        self.play.setText("▶")
        changed = self.selected_ip != ip
        self.selected_ip = ip
        self.search_ip = ip
        with C.QSignalBlocker(self.ip):
            self.ip.setText(ip)
        self.search_button.setEnabled(bool(ip))
        self.query_pending = False
        self.search_notice.hide()
        self.search_notice.clear()
        if changed and self.drawing.zoom > 1:
            self.drawing.zoom, self.drawing.center = 1.0, (0.0, 0.0)
        if end is not None:
            with C.QSignalBlocker(self.scale):
                self.scale.setValue((end - self.first) // DECISION_US)
        self.refresh()

    def query_changed(self, text):
        self.query_pending = True
        self.search_button.setEnabled(bool(text.strip()))
        self.update_card()
        if self.result:
            self.search_notice.setStyleSheet("color:#315569")
            self.search_notice.setText(self.selection_hint() + "Введите IP и нажмите «Найти» или Enter.")
            self.search_notice.show()

    def selection_hint(self):
        return f"На карте выбран {self.selected_ip}. " if self.selected_ip else ""

    def update_card(self):
        enabled = bool(self.receiver and self.selected_ip and not self.query_pending
                       and self.receiver.ip == self.selected_ip == self.ip.text())
        self.card_btn.setEnabled(enabled)
        self.card_btn.setToolTip("Открыть решение и связи для " + self.selected_ip if enabled
                                 else "Выберите узел на карте, строку тревоги или подтвердите IP поиском")

    def search(self):
        if not self.result or not self.ip.text().strip():
            return
        try:
            ip = str(ip_address(self.ip.text().strip()))
            with connect(self.result["db"]) as db:
                if not db.execute("SELECT 1 FROM addresses WHERE ip=?", (ip,)).fetchone():
                    return self.search_failed("Адрес отсутствует в записи.")
            self.select(ip)
        except ValueError:
            self.search_failed("Проверьте формат IPv4 или IPv6.")

    def search_failed(self, message):
        self.query_pending = True
        self.update_card()
        self.search_notice.setStyleSheet("color:#91332d")
        self.search_notice.setText(message + " " + self.selection_hint())
        self.search_notice.show()

    def refresh(self, *_, reload=False):
        if not self.result:
            return
        end = self.first + self.scale.value() * DECISION_US
        self.when.setText(stamp(end))
        self.step_back.setEnabled(end > self.first)
        self.step_next.setEnabled(end < self.last)
        if end == self.last:
            self.timer.stop()
            self.play.setText("▶")
        self.play.setEnabled(end < self.last)
        self.sync_row()
        if not reload and self.state and self.state.end == end:
            self.receiver = Receiver(self.state, self.selected_ip)
            self.render()
            return
        self.generation += 1
        self.request = (self.generation, self.result, end)
        self.edges_btn.setEnabled(False)
        self.canvas.setUpdatesEnabled(False)
        self.canvas.figure.clear()
        self.canvas.setUpdatesEnabled(True)
        self.canvas.draw_idle()
        self.state = self.receiver = None
        self.card_btn.setEnabled(False)
        self.export_btn.setEnabled(False)

    def deliver(self):
        if self.pending and self.pending.done():
            version = self.loading
            future = self.pending
            self.pending = None
            try:
                frame = future.result()
                if version == self.generation:
                    self.state = frame
                    self.receiver = Receiver(frame, self.selected_ip)
                    self.render()
            except Exception as exc:
                if version == self.generation:
                    self.win.error(exc)
        if self.request and self.pending is None:
            self.loading, result, end = self.request
            self.request = None
            self.pending = self.pool.submit(snapshot, result, end)

    def render(self, *_):
        if not self.state:
            return
        focus = self.receiver if self.focus.isChecked() and self.selected_ip else None
        self.drawing.plot(
            self.state,
            self.selected_ip,
            self.current.isChecked(),
            self.search_ip,
            focus,
        )
        self.canvas.draw_idle()
        self.edges_btn.setEnabled(True)
        self.focus.setEnabled(bool(self.selected_ip))
        self.tools[0].setEnabled(self.drawing.zoom > 1)
        self.tools[1].setEnabled(self.drawing.zoom < 40)
        self.tools[2].setEnabled(self.drawing.zoom > 1)
        self.update_card()
        self.export_btn.setEnabled(True)

    def show_card(self):
        if self.card_btn.isEnabled() and self.receiver and not self.query_pending:
            self.timer.stop()
            self.play.setText("▶")
            self.card = ReceiverCard(self, self.receiver)
            try:
                self.card.exec()
            finally:
                self.card.deleteLater()
                self.card = None

    def step(self, delta):
        if not self.result:
            return
        self.scale.setValue(self.scale.value() + delta)

    def play_pause(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("▶")
        else:
            self.timer.start()
            self.play.setText("Пауза")

    def zoom(self, factor, anchor=None):
        d = self.drawing
        old = d.zoom
        d.zoom = max(1.0, min(40.0, old * factor))
        if d.zoom == 1:
            d.center = (0.0, 0.0)
        elif anchor is not None:
            d.center = tuple(
                a + (v - a) * old / d.zoom for a, v in zip(anchor, d.center, strict=False)
            )
        elif old == 1 and self.selected_ip in d.positions:
            d.center = d.positions[self.selected_ip]
        self.render()

    def reset_view(self):
        self.drawing.center = (0.0, 0.0)
        self.drawing.zoom = 1.0
        self.render()

    def wheel(self, e):
        if self.state and e.inaxes and e.xdata is not None:
            self.zoom(1.5 if e.step > 0 else 1 / 1.5, (e.xdata, e.ydata))

    def mouse_down(self, e):
        self.drag = (e.x, e.y) if self.state and e.inaxes and e.button == 1 else None

    def mouse_up(self, e):
        if not self.drag or not self.state:
            return
        x, y = self.drag
        self.drag = None
        d = self.drawing
        if abs(e.x - x) + abs(e.y - y) > 5:
            if d.zoom > 1:
                inv = d.axis.transData.inverted()
                delta = inv.transform([x, y]) - inv.transform([e.x, e.y])
                d.center = tuple(delta + d.center)
                self.render()
            return
        hits = []
        for artist, group in d.node_artists.items():
            matched, detail = artist.contains(e)
            if matched:
                for i in detail["ind"]:
                    pos = d.axis.transData.transform(d.positions[group[i]])
                    hits.append(((pos[0] - e.x) ** 2 + (pos[1] - e.y) ** 2, group[i]))
        if hits:
            self.select(min(hits)[1])

    def pick_truth(self):
        p = open_file(self, "Сверить с разметкой")
        if p:
            self.compare(p)

    def compare(self, p):
        result = self.result
        if result is None or self.win.proc:
            return
        comparison = uuid4().hex
        self.comparison_id = comparison

        def receive(metrics):
            if self.result is result and self.comparison_id == comparison:
                self.comparison_id = None
                self.show_metrics(metrics)

        self.win.work(
            "compare",
            dict(db=result["db"], labels=str(p), record=result["journal"]),
            receive,
        )

    def show_metrics(self, m):
        self.metrics = m

        def rate(n, den):
            return f"{100 * n / den:.2f}%" if den else "Нет данных"

        known = m["positive"] + m["normal"]
        if not known:
            summary = "Все метки неизвестны"
        elif not m["positive"]:
            summary = "Среди известных меток атак нет"
        else:
            summary = f"Найдено {m['tp']} из {m['positive']} атакующих пар"
        self.quality_summary.setText(summary)
        self.quality_summary.setToolTip("Одна пара — получатель в одну секунду")
        self.quality.setText(
            f"TP {m['tp']}    FP {m['fp']}\nFN {m['fn']}    TN {m['tn']}\n"
            f"Полнота   {rate(m['tp'], m['positive'])}\n"
            f"Ложные решения   {rate(m['fp'], m['normal'])}\n"
            f"Неизвестных пар   {m['unknown']}\n"
            f"Серий верных {m['confirmed']}, ложных {m['false']}, неясных {m['uncertain']}"
        )
        self.details_btn.show()
        self.refresh(reload=True)

    def all_edges(self):
        if not self.state:
            return
        frame = self.state
        dlg = W.QDialog(self)
        dlg.setWindowTitle("Таблица связей")
        dlg.resize(650, 440)
        lay = W.QVBoxLayout(dlg)
        source = W.QComboBox()
        source.addItems(["Предыдущие 5 минут", "Текущие 30 секунд"])
        lay.addWidget(source)
        search = field()
        search.setPlaceholderText("Адрес отправителя или получателя")
        search.setToolTip("Поиск по части IP в обоих столбцах · Ctrl+L очищает фильтр")
        lay.addWidget(search)
        tab = table(["Отправитель", "Получатель", "Пакеты", "Байты"])
        lay.addWidget(tab)
        page = W.QSpinBox()
        page.setMinimum(1)
        page.setPrefix("Страница ")
        lay.addWidget(page)
        status = label("")
        lay.addWidget(status)

        def update(*_):
            term = search.text().strip()
            edges = frame.current if source.currentIndex() else frame.history
            found = [e for e in edges if term in e.src or term in e.dst] if term else edges
            with C.QSignalBlocker(page):
                page.setMaximum(max(1, (len(found) + 199) // 200))
                page.setSuffix(f" из {page.maximum()}")
            page.setVisible(len(found) > 200)
            status.setText(
                f"Связей: {len(found)} из {len(edges)}" if term else f"Связей: {len(edges)}"
            )
            start = (page.value() - 1) * 200
            fill(tab, [[e.src, e.dst, e.packets, e.bytes] for e in found[start : start + 200]])

        def changed(*_):
            with C.QSignalBlocker(page):
                page.setValue(1)
            update()

        page.valueChanged.connect(update)
        source.currentIndexChanged.connect(changed)
        search.textChanged.connect(changed)
        update()
        dlg.exec()

    def pick_export(self):
        if not self.state:
            return
        drawing = self.drawing
        try:
            drawing.export_date.set_visible(True)
            drawing.export_source.set_visible(True)
            path = save_figure(self, drawing.figure, "Карта.png")
            if path:
                self.show_notice("Рисунок сохранён · ", path)
        finally:
            drawing.export_date.set_visible(False)
            drawing.export_source.set_visible(False)
            self.canvas.draw_idle()
