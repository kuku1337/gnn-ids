from datetime import UTC, datetime
from pathlib import Path

from .common import ROOT, ROLES, manifest
from .b0_format import network_id, snapshot
from PySide6 import QtCore as C, QtWidgets as W
from .widgets import JobLog, ModelPicker, short_name, BlockDialog, button, field, fill, label, open_file, pathrow, row, table


def timestamp(n):
    return (
        datetime.fromtimestamp(n / 1e6, UTC)
        .strftime("%d.%m.%Y %H:%M:%S.%f")
        .rstrip("0")
        .rstrip(".")
    )


class Training(W.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.blocks = []
        self.manifest_path = None
        base = W.QVBoxLayout(self)
        self.mode = W.QComboBox()
        self.mode.addItem("С нуля", "scratch")
        self.mode.addItem("Дообучить", "finetune")
        self.parent_choice = ModelPicker()
        self.parent_choice.setAccessibleName("Исходная модель")
        self.parent_choice.setMinimumWidth(265)
        modes = row(label("Режим"), self.mode, self.parent_choice)
        modes.addStretch()
        self.data_path = label()
        modes.addWidget(self.data_path)
        base.addLayout(modes)
        self.device = label("Обучение требует CUDA. Устройство определяется при проверке данных.")
        base.addWidget(self.device)
        self.edit = button("Изменить", lambda: self.add_block(True))
        self.remove_btn = button("Убрать", self.remove)
        self.edit.setToolTip("Выберите строку и измените её файлы, роль или границы")
        self.remove_btn.setToolTip("Убрать выбранную строку из задания. Файлы останутся на диске")
        load_list = button("Загрузить список данных…", self.pick_manifest)
        load_list.setToolTip("Выберите JSON со списком участков обучения и калибровки")
        base.addLayout(
            row(
                button("Добавить данные", self.add_block),
                self.edit,
                self.remove_btn,
                load_list,
            )
        )
        self.coverage = table(["Пакетная запись", "Сеть", "Роль", "Штатные пары", "DoS/DDoS"])
        self.coverage.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.coverage.horizontalHeader().setMinimumSectionSize(95)
        self.coverage.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeToContents)
        self.coverage.horizontalHeader().setMaximumSectionSize(325)
        self.coverage.setMaximumHeight(260)
        self.coverage.setMinimumHeight(104)
        self.coverage.horizontalHeader().setStretchLastSection(False)
        self.coverage.horizontalHeader().setDefaultAlignment(C.Qt.AlignLeft | C.Qt.AlignVCenter)
        base.addWidget(self.coverage, 1)
        self.inspect = button("Проверить данные", self.preview)
        self.start = button("Обучить модель", self.train, True)
        self.use = button("Использовать модель", self.transfer)
        self.use.hide()
        actions = row(self.inspect, self.start, self.use)
        actions.addStretch()
        base.addLayout(actions)
        self.feedback = label("")
        self.feedback.setStyleSheet("color:#91332d")
        self.feedback.hide()
        base.addWidget(self.feedback)
        self.result = label()
        base.addWidget(self.result)
        self.toggle = button("Дополнительные настройки ▸", self.toggle_settings)
        base.addWidget(self.toggle)
        self.settings = W.QWidget()
        settings = W.QVBoxLayout(self.settings)
        settings.setContentsMargins(0, 0, 0, 0)
        self.seed = W.QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(42)
        self.seed_title = label()
        self.seed_note = label()
        self.seed_title.setWordWrap(False)
        self.seed_note.setWordWrap(False)
        self.seed_title.setBuddy(self.seed)
        parameters = row(self.seed_title, self.seed, self.seed_note)
        self.seed.setFixedWidth(120)
        parameters.addStretch()
        plan = label("10 эпох · до 0,5 ложной серии в час на калибровке")
        plan.setWordWrap(False)
        parameters.addWidget(plan)
        settings.addLayout(parameters)
        self.training_info = label()
        self.training_info.hide()
        settings.addWidget(self.training_info)
        self.out = field()
        self.out.setPlaceholderText("По умолчанию — новая папка в models")
        settings.addLayout(
            row(label("Комплект"), pathrow(self.out, self.choose_out))
        )
        self.details = label()
        settings.addWidget(self.details)
        self.log = JobLog(settings)
        base.addWidget(self.settings)
        base.addStretch(1)
        self.settings.hide()
        self.coverage.itemSelectionChanged.connect(self.detail)
        self.mode.currentIndexChanged.connect(lambda: self.parent_choice.choose(""))
        self.parent_choice.selected.connect(self.changed)
        self.parent_choice.failed.connect(self.win.error)
        self.seed.valueChanged.connect(self.changed)
        self.changed()

    def toggle_settings(self):
        visible = self.settings.isHidden()
        self.settings.setVisible(visible)
        self.toggle.setText("Дополнительные настройки " + ("▾" if visible else "▸"))
        if not visible:
            self.log.collapse()

    def changed(self, *_):
        fine = self.mode.currentData() == "finetune"
        self.parent_choice.setVisible(fine)
        self.seed_title.setText("Seed запуска" if fine else "Инициализация (seed)")
        self.seed.setAccessibleName(self.seed_title.text())
        self.seed_note.setText("Веса берутся из исходной модели." if fine else "")
        self.seed_note.setVisible(fine)
        self.seed.setToolTip(
            "Число записывается в новый комплект. Исходные веса загружаются из выбранной модели."
            if fine else "Число для начальной случайной инициализации весов."
        )
        self.start.setText("Дообучить модель" if fine else "Обучить модель")
        self.previewed = self.confirmed = False
        self.start.setEnabled(False)
        self.use.hide()
        self.saved = None
        self.training_info.hide()
        self.feedback.hide()
        self.data_path.setText(short_name(self.manifest_path) if self.manifest_path else "")
        self.data_path.setToolTip(str(self.manifest_path or ""))
        self.device.setText("Для обучения нужна CUDA. Проверка данных покажет доступное устройство.")
        self.counts = []
        self.draw_rows()
        reason = "Проверьте данные перед запуском."
        if not self.blocks:
            reason = "Добавьте данные обучения и калибровки или загрузите их список."
        need_parent = fine and self.parent_choice.folder is None
        if need_parent:
            reason = "Выберите исходную модель для дообучения."
        self.result.setText(reason)
        self.result.setToolTip("")
        self.start.setToolTip(reason)
        self.inspect.setEnabled(bool(self.blocks) and not need_parent)
        self.inspect.setToolTip(reason if not self.inspect.isEnabled() else "Проверить границы, разметку и устройство")

    def draw_rows(self):
        self.coverage.clearContents()
        fill(
            self.coverage,
            [
                [
                    Path(b["journal"]).name,
                    b["network"],
                    ROLES[b["role"]],
                    self.counts[i]["normal"] if self.counts else "…",
                    self.counts[i]["positive"] if self.counts else "…",
                ]
                for i, b in enumerate(self.blocks)
            ],
        )
        if self.blocks:
            self.coverage.selectRow(0)
        self.detail()

    def detail(self):
        i = self.coverage.currentRow()
        self.edit.setEnabled(0 <= i < len(self.blocks))
        self.remove_btn.setEnabled(0 <= i < len(self.blocks))
        if i < 0 or i >= len(self.blocks):
            self.details.clear()
            self.details.setToolTip("")
            return
        b = self.blocks[i]
        bounds = self.counts[i] if self.counts else b

        def limit(k):
            v = bounds.get(k)
            if v in (None, ""):
                return "граница записи"
            try:
                return f"{timestamp(int(v))} UTC ({v})"
            except (ValueError, OverflowError, OSError):
                return str(v)

        journal, truth = b["journal"], b["labels"]
        self.details.setToolTip(f"{journal}\n{truth}")
        self.details.setText(
            f"Пакеты  {short_name(journal, 55)}\nРазметка  {short_name(truth, 55)}\nОт  {limit('lo')}   до  {limit('hi')}"
        )

    def choose_out(self):
        p = W.QFileDialog.getExistingDirectory(self, "Где создать новый комплект?")
        if p:
            prefix = "Дообучение" if self.parent_choice.folder else "Граф"
            self.out.setText(str(Path(p) / f"{prefix}-{self.seed.value()}"))

    def pick_manifest(self):
        p = open_file(self, "Загрузить список данных", "JSON (*.json)")
        if p:
            self.use_manifest(p)

    def use_manifest(self, p):
        try:
            blocks = manifest(p)
            if not blocks:
                raise ValueError("В списке нет участков обучения и калибровки.")
            path = Path(p).resolve()
        except (ValueError, OSError, RuntimeError) as exc:
            return self.win.error(exc)
        if self.blocks:
            ask = W.QMessageBox(self)
            ask.setWindowTitle("Заменить список данных?")
            ask.setIcon(W.QMessageBox.Question)
            ask.setText(f"Загрузить «{short_name(path)}» вместо текущих участков?")
            ask.setInformativeText("Введённые строки будут заменены. Файлы на диске сохранятся.")
            replace = ask.addButton("Заменить", W.QMessageBox.AcceptRole)
            cancel = ask.addButton("Отмена", W.QMessageBox.RejectRole)
            ask.setDefaultButton(cancel)
            ask.setEscapeButton(cancel)
            ask.exec()
            if ask.clickedButton() is not replace:
                return
        self.blocks, self.manifest_path = blocks, path
        self.changed()

    def add_block(self, edit=False):
        i = self.coverage.currentRow()
        if edit and i < 0:
            return
        dlg = BlockDialog(self, self.blocks[i] if edit else None)
        if dlg.exec():
            b = dlg.value()
            try:
                for k in ("journal","labels"):
                    b[k] = str(Path(b[k]).resolve(strict=True))
                    if not Path(b[k]).is_file():
                        raise ValueError("Выберите файлы пакетов и разметки")
                if not b["network"]:
                    raise ValueError("Укажите сеть")
                for k in ("lo","hi"):
                    if b[k]:
                        b[k] = int(b[k])
            except (ValueError,OSError) as exc:
                return self.win.error(exc)
            self.manifest_path = None
            if edit:
                self.blocks[i] = b
            else:
                self.blocks.append(b)
            self.changed()

    def remove(self):
        i = self.coverage.currentRow()
        if i >= 0:
            self.blocks.pop(i)
            self.manifest_path = None
            self.changed()

    def cfg(self):
        parent = self.parent_choice.folder
        return dict(
            training_mode=self.mode.currentData(),
            source_bundle=str(parent) if parent else None,
            expected_model=self.parent_choice.binding,
            confirm_transfer=self.confirmed,
            blocks=self.blocks,
            seed=self.seed.value(),
            out=self.out.text(),
        )

    def preview(self):
        self.changed()
        if not self.inspect.isEnabled():
            return
        info = self.parent_choice.binding
        if info and network_id(info["network"]) != network_id(self.blocks[0]["network"]):
            reply = W.QMessageBox.question(
                self, "Перенос на другую сеть",
                f"Исходная сеть — {info['network']}. Данные — {self.blocks[0]['network']}. "
                "Продолжить дообучение на другой сети?",
                W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No)
            if reply != W.QMessageBox.Yes:
                return
            self.confirmed = True
        self.win.work("preview", self.cfg(), self.show_counts)

    def show_counts(self, r):
        self.checked = r["blocks"]
        self.counts = [dict(normal=x["counts"][1],positive=x["counts"][2],
                            lo=x["first"],hi=x["last"]) for x in self.checked]
        self.draw_rows()
        unknown = sum(x["counts"][0] for x in self.checked)
        self.device.setText(r["device"] if r["available"] else "Обучение недоступно · " + r["device"])
        self.result.setText(f"Данные проверены · пар с неизвестной меткой {unknown}")
        self.previewed = r["available"]
        self.start.setEnabled(self.previewed)
        self.start.setToolTip("Сохранить новый комплект" if self.previewed else "Требуется CUDA")

    def train(self):
        if not self.previewed or self.win.proc:
            return
        cfg = self.cfg()
        cfg["preview"] = self.checked
        if not cfg["out"]:
            prefix = "Дообучение" if cfg["source_bundle"] else "Граф"
            name = f"{prefix}-{self.seed.value()}-{datetime.now():%Y%m%d-%H%M%S-%f}"
            cfg["out"] = str(ROOT / "models" / name)
        elif not Path(cfg["out"]).is_absolute():
            cfg["out"] = str(ROOT / "models" / cfg["out"])
        self.result.setText("Новый комплект · " + short_name(cfg["out"]))
        self.result.setToolTip(cfg["out"])
        self.win.work("fit", cfg, self.finished)

    def finished(self, r):
        self.use.hide()
        self.saved = None
        self.previewed = False
        self.start.setEnabled(False)
        self.start.setToolTip("Повторите проверку для нового обучения")
        try:
            snapshot(r["bundle"], r["model"])
        except (OSError, ValueError) as exc:
            self.result.clear()
            return self.win.error(exc)
        self.saved = r["bundle"]
        self.saved_model = r["model"]
        self.use.show()
        cal, plan = r["calibration"], r["training"]
        self.result.setText(f"Модель сохранена · {short_name(self.saved, 40)} · эпоха {plan['epoch']}")
        self.result.setToolTip(self.saved)
        self.training_info.setText(
            f"Обновлений {plan['steps']} · порог {cal['threshold']:.9g} · "
            f"ложных серий {cal['false']} из допустимых {cal['limit']}"
            + (" · тревог на калибровке нет" if cal["silent"] else ""))
        self.training_info.show()

    def transfer(self):
        if not self.saved:
            return
        try:
            snapshot(self.saved, self.saved_model)
        except (OSError, ValueError) as exc:
            self.use.hide()
            self.saved = None
            self.win.detect.models.choose("")
            return self.win.error(exc)
        if self.win.detect.set_bundle(self.saved):
            self.win.tabs.setCurrentWidget(self.win.detect)
