"""Russian desktop application for the DoS/DDoS graph model."""

import json
import sys
import tempfile
from collections import deque
from pathlib import Path

from .common import ROOT, write
from .detect_tab import Detection
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W
from .train_tab import Training
from .widgets import button, label, row


class DesktopLayout(W.QVBoxLayout):
    def hasHeightForWidth(self):
        # Do not force the canvas' preferred height on small displays.
        return False


class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("gnn-ids")
        available = self.screen().availableGeometry()
        self.resize(min(1180, available.width()-24), min(690, available.height()-62))
        self.scratch = tempfile.TemporaryDirectory(prefix="gnn-ids-")
        self.temp = Path(self.scratch.name)
        self.proc = None
        self.closing = False
        self.serial = 0
        central = W.QWidget()
        viewport = W.QScrollArea()
        viewport.setFrameShape(W.QFrame.NoFrame)
        viewport.setWidgetResizable(True)
        viewport.setWidget(central)
        self.setCentralWidget(viewport)
        base = DesktopLayout(central)
        base.setSizeConstraint(W.QLayout.SetMinimumSize)
        central.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        base.setContentsMargins(12, 6, 12, 6)
        self.tabs = W.QTabWidget()
        base.addWidget(self.tabs, 1)
        self.train = Training(self)
        self.detect = Detection(self)
        self.tabs.addTab(self.detect, "Обнаружение")
        self.tabs.addTab(self.train, "Обучение")
        self.tabs.setCurrentWidget(self.detect)
        self.tabs.currentChanged.connect(lambda *_: self.train.log.collapse())
        self.status = label("")
        self.status.hide()
        self.bar = W.QProgressBar()
        self.bar.setMaximumWidth(140)
        self.bar.hide()
        self.stop = button("Отменить", self.cancel)
        self.stop.hide()
        self.events = deque(maxlen=500)
        base.addLayout(row(self.status, self.bar, self.stop))
        self.last_error = ""
        self.setStyleSheet("""
        QWidget {font-family:'Segoe UI';font-size:13px;color:#213849}
        QMainWindow,QTabWidget::pane {background:#f8fafb}
        QLineEdit,QSpinBox,QComboBox,QTableWidget,QPlainTextEdit {
            background:white;border:1px solid #b9c9d1;border-radius:3px;padding:3px }
        QPushButton {background:#eff4f6;border:1px solid #acbec9;border-radius:4px;padding:4px 8px}
        QPushButton:focus,QToolButton:focus {border:2px solid #16816d}
        QPushButton:hover {background:#d9e9ef}
        QPushButton:disabled {color:#87959c;background:#f1f4f5}
        QPushButton#primary {background:#20596e;color:white;font-weight:600}
        QPushButton#primary:disabled {background:#91a5ac}
        QTableWidget {alternate-background-color:#f0f5f7;
            selection-background-color:#c9e5ec;selection-color:#143945}
        QHeaderView::section {background:#e7eef1;padding:6px;border:none}
        QComboBox {padding-left:6px}
        QTableWidget {gridline-color:#dce5ea}
        QTabBar::tab {background:#e7eef1;padding:5px 23px}
        QTabBar::tab:selected {color:#17556e;font-weight:600;border-bottom:3px solid #23847e}
        """)

    def error(self, e):
        if self.tabs.currentWidget() is None:
            C.QTimer.singleShot(0, lambda: self.error(e))
            return
        self.last_error = str(e)
        target = self.tabs.currentWidget()
        target.feedback.setText(self.last_error)
        target.feedback.show()
        self.status.hide()

    def work(self, operation, cfg, callback):
        if self.proc:
            return
        self.operation = operation
        self.serial += 1
        self.buffer = b""
        self.stderr_text = ""
        self.reply = None
        self.job_error = ""
        self.last_error = ""
        self.callback = callback
        req = self.temp / f"job-{self.serial}.json"
        self.flag = req.with_suffix(".cancel")
        write(req, cfg)
        self.tabs.currentWidget().feedback.hide()
        self.status.setText(
            {
                "detect": "Чтение журнала и подготовка анализа",
                "compare": "Проверка разметки",
                "preview": "Проверка данных",
                "fit": "Подготовка модели к обучению",
            }[operation]
        )
        self.status.show()
        self.events.clear()
        if operation in ("detect", "compare"):
            self.log_title = ("Обнаружение · " + Path(cfg["journal"]).name if operation == "detect"
                              else "Сверка разметки · " + Path(cfg["labels"]).name)
        else:
            self.train.log.collapse()
            mode = "Дообучение" if cfg["training_mode"] == "finetune" else "Обучение с нуля"
            self.log_title = ("Проверка данных · " if operation == "preview" else "") + mode
        self.events.append(self.status.text())
        self.stop.show()
        self.stop.setEnabled(True)
        self.tabs.setEnabled(False)
        if operation == "detect":
            self.detect.update_intro(busy=True)
        self.bar.setRange(0, 0)
        self.bar.show()
        self.proc = C.QProcess(self)
        args = [operation, str(req), "--cancel", str(self.flag)]
        self.proc.setProgram(str(Path(sys.executable).with_name("python.exe")))
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setArguments(["-u", "-m", "gnn_ids.worker", *args])
        env = C.QProcessEnvironment.systemEnvironment()
        env.remove("PYTHONPATH")
        env.remove("PYTHONHOME")
        env.insert("PYTHONUTF8", "1")
        env.insert("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self.receive)
        self.proc.readyReadStandardError.connect(self.stderr)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.process_error)
        self.proc.start()

    def process_error(self, error):
        if self.sender() is self.proc and error == C.QProcess.FailedToStart:
            self.finished(1)

    def _current_process(self):
        # Queued signals from a completed QProcess must not consume its successor's reply.
        return self.proc is not None and (self.sender() is None or self.sender() is self.proc)

    def stderr(self):
        if self._current_process():
            self.stderr_text = (
                self.stderr_text + bytes(self.proc.readAllStandardError()).decode("utf8", "replace")
            )[-5000:]

    def receive(self):
        if not self._current_process():
            return
        self.buffer += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            try:
                r = json.loads(line)
            except ValueError:
                continue
            kind, value = r["kind"], r["value"]
            if kind == "runtime":
                self.worker_runtime = value
            elif kind == "result":
                self.reply = value
            elif kind == "error":
                self.job_error = value
            else:
                self.status.setText(str(value).replace(" · ", "    "))
                self.events.append(self.status.text())
                if str(value).startswith("Расчёт · "):
                    fields = value.split()
                    self.bar.setRange(0,int(fields[4]))
                    self.bar.setValue(int(fields[2]))
                if str(value).startswith("Эпоха "):
                    self.bar.setRange(0, int(value.split()[1].split("/")[1]))
                    self.bar.setValue(int(value.split()[1].split("/")[0]))

    def finished(self, code, *_):
        if not self._current_process():
            return
        self.receive()
        self.stderr()
        p = self.proc
        self.proc = None
        p.deleteLater()
        self.tabs.setEnabled(True)
        if self.operation == "detect":
            self.detect.update_intro()
        self.stop.hide()
        self.bar.hide()
        if self.operation in ("detect", "compare") and self.flag.exists():
            self.reply = None
            self.job_error = "Операция отменена"
        if code == 0 and self.reply is not None:
            self.status.hide()
            try:
                self.callback(self.reply)
            except Exception as e:
                self.error(e)
            self.events.append(self.last_error or "Операция завершена")
        else:
            message = self.job_error or self.stderr_text or "Не удалось запустить рабочий процесс"
            if "отменена" not in message.lower():
                hint = {
                    "detect": "Проверьте журнал, выбранную модель и путь CSV.",
                    "compare": "Проверьте имя журнала, время решения и IP в файле меток.",
                    "preview": "Исправьте выбранный раздел и повторите проверку.",
                    "fit": "Проверьте данные, CUDA и путь нового каталога модели.",
                }[self.operation]
                message += "\n" + hint
            self.events.append(message)
            self.error(message)
        transcript = "\n".join((self.log_title, *self.events))
        if self.operation in ("detect", "compare"):
            self.detect.last_log = transcript
        else:
            self.train.log.replace_log(transcript)
        if self.closing:
            self.close()

    def cancel(self):
        if self.proc:
            if self.operation in ("detect", "compare"):
                self.detect.job_id = self.detect.comparison_id = None
            self.flag.touch()
            self.stop.setEnabled(False)
            self.status.setText("Отмена…")

    def closeEvent(self, event):
        if self.proc:
            self.closing = True
            self.cancel()
            event.ignore()
            return
        self.detect.poll.stop()
        self.detect.timer.stop()
        self.detect.pool.shutdown(wait=True, cancel_futures=True)
        self.scratch.cleanup()
        event.accept()


def main():
    app = W.QApplication(sys.argv[:1])
    app.setApplicationName("gnn-ids")
    app.setApplicationDisplayName("gnn-ids")
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(C.Qt.ColorScheme.Light)
    palette = G.QPalette()
    for role, color in {
        "Window": "#f8fafb",
        "WindowText": "#213849",
        "Base": "#ffffff",
        "AlternateBase": "#f0f5f7",
        "Text": "#213849",
        "Button": "#eff4f6",
        "ButtonText": "#213849",
        "Highlight": "#cae7ee",
        "HighlightedText": "#13313d",
    }.items():
        palette.setColor(getattr(G.QPalette.ColorRole, role), G.QColor(color))
    app.setPalette(palette)
    win = Window()
    win.show()
    return app.exec()
