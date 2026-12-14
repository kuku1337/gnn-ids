"""Small shared widgets. Choosing a model is always explicit."""
from pathlib import Path

from PySide6 import QtWidgets as W, QtCore as C, QtGui as G
from .common import ROOT, ROLES, data_directory
from .b0_format import snapshot


def short_name(file, limit=28):
    name = Path(file).name
    return name if len(name) <= limit else name[:limit-11] + "…" + name[-10:]


class ModelPicker(W.QPushButton):
    selected = C.Signal()
    failed = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.folder = self.binding = None
        self.setAccessibleName("Модель обнаружения")
        self.setMinimumWidth(182)
        self.clicked.connect(self.browse)
        self.choose(None)

    def browse(self):
        start = self.folder.parent if self.folder else ROOT / "models"
        path = W.QFileDialog.getExistingDirectory(
            self, "Выберите папку модели с manifest.json и weights.pt",
            str(start if start.is_dir() else ROOT),
        )
        if path:
            self.choose(path)

    def choose(self, path):
        folder = Path(path).absolute() if path else None
        reason = None
        binding = None
        if folder:
            try:
                _, binding, _ = snapshot(folder)
            except FileNotFoundError:
                reason = "Комплект не найден. Выберите папку модели с файлами manifest.json и weights.pt."
                folder = binding = None
            except (ValueError, OSError) as exc:
                reason = str(exc)
                folder = binding = None
        self.folder, self.binding = folder, binding
        if folder:
            name = self.fontMetrics().elidedText(folder.name, C.Qt.ElideMiddle, 140)
            self.setText(name.replace("&", "&&") + "…")
            self.setToolTip(f"{folder}\nСеть — {binding['network']} · Выбрать другую модель")
        else:
            self.setText("Открыть модель…")
            self.setToolTip("Выберите папку с manifest.json и weights.pt")
        self.selected.emit()
        if reason:
            self.failed.emit(reason)
        return folder is not None


def label(s=""):
    w = W.QLabel()
    w.setTextFormat(C.Qt.PlainText)
    w.setText(s)
    w.setWordWrap(True)
    w.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
    return w


def button(s, fn, primary=False):
    b = W.QPushButton(s)
    b.clicked.connect(fn)
    if primary:
        b.setObjectName("primary")
    return b


def row(*items):
    lay = W.QHBoxLayout()
    for v in items:
        lay.addLayout(v) if isinstance(v, W.QLayout) else lay.addWidget(v)
    return lay


def field():
    e = W.QLineEdit()
    e.setClearButtonEnabled(True)
    for clear in e.findChildren(W.QToolButton):
        clear.setToolTip("Очистить поле · Ctrl+L")
        clear.setAccessibleName("Очистить поле")
    shortcut = G.QShortcut(G.QKeySequence("Ctrl+L"), e)
    shortcut.setContext(C.Qt.WidgetShortcut)
    shortcut.activated.connect(e.clear)
    return e


class JobLog(W.QPlainTextEdit):
    """Collapsible transcript of one task, owned by the corresponding tab."""
    def __init__(self, layout, text=""):
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumHeight(100)
        self.toggle = button("Журнал последней операции ▸", self.toggle_view)
        layout.addWidget(self.toggle)
        layout.addWidget(self)
        self.replace_log(text)

    def replace_log(self, text):
        self.setPlainText(text)
        self.toggle.setVisible(bool(text))
        self.collapse()

    def collapse(self):
        self.hide()
        self.toggle.setText("Журнал последней операции ▸")

    def toggle_view(self):
        if self.isHidden():
            self.show()
            self.toggle.setText("Журнал последней операции ▾")
        else:
            self.collapse()


def pathrow(e, fn):
    return row(e, button("Обзор…", fn))


def open_file(parent, title, pattern="CSV (*.csv *.csv.gz)"):
    return W.QFileDialog.getOpenFileName(parent, title, data_directory(), pattern)[0]


def table(headers):
    t = W.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide()
    t.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    t.setSelectionMode(W.QAbstractItemView.SingleSelection)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def fill(t, rows):
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            item = W.QTableWidgetItem(str(v))
            item.setToolTip(str(v))
            t.setItem(i, j, item)


class BlockDialog(W.QDialog):
    def __init__(self, parent, block=None):
        super().__init__(parent)
        self.setWindowTitle("Раздел пользовательских данных")
        self.resize(650, 280)
        self.fields = {k: field() for k in ("journal", "labels", "network", "lo", "hi")}
        self.role = W.QComboBox()
        for k, v in ROLES.items():
            self.role.addItem(v, k)
        f = W.QFormLayout(self)
        for k, n in [("journal", "Журнал"), ("labels", "Разметка")]:
            f.addRow(n, pathrow(self.fields[k], lambda checked=False, k=k: self.pick(k)))
        f.addRow("Сеть", self.fields["network"])
        f.addRow("Роль", self.role)
        limits = W.QWidget()
        fields = W.QFormLayout(limits)
        self.bounds = W.QCheckBox("Задать границы участка вручную")
        self.bounds.toggled.connect(limits.setVisible)
        f.addRow(self.bounds)
        f.addRow(limits)
        for k, n in (("lo", "Начало, мкс Unix"), ("hi", "Конец, мкс Unix")):
            self.fields[k].setPlaceholderText("Граница исходного журнала")
            fields.addRow(n, self.fields[k])
        if block:
            for k, e in self.fields.items():
                value = block.get(k)
                e.setText("" if value is None else str(value))
            self.role.setCurrentIndex(self.role.findData(block["role"]))
        self.bounds.setChecked(any(self.fields[k].text() for k in ("lo", "hi")))
        limits.setVisible(self.bounds.isChecked())
        buttons = W.QDialogButtonBox()
        buttons.addButton("Сохранить", W.QDialogButtonBox.AcceptRole)
        buttons.addButton("Отмена", W.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        f.addRow(buttons)

    def pick(self, k):
        kind = "Пакеты (*.npz *.pcap *.pcapng *.cap *.pcap.gz *.pcapng.gz *.csv *.csv.gz)" if k=="journal" else "CSV (*.csv *.csv.gz)"
        p = open_file(self, "Выбрать файл", kind)
        if p:
            self.fields[k].setText(p)

    def value(self):
        data = {k: e.text().strip() for k, e in self.fields.items()}
        if not self.bounds.isChecked():
            data["lo"] = data["hi"] = ""
        return dict(role=self.role.currentData(), **data)
