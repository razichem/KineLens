import os, re, tempfile, unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QAbstractButton, QComboBox, QTabWidget, QTableWidget, QLineEdit, QMessageBox,
)
from kinelens import help as guide
from kinelens.gui import Window

app = QApplication.instance() or QApplication([])
PERSIAN = re.compile("[\u0600-\u06ff]")


def texts(w):
    for x in w.findChildren(QWidget):
        if isinstance(x, (QLabel, QAbstractButton)):
            yield x.text()
        if isinstance(x, QLineEdit):
            yield x.placeholderText()
        if isinstance(x, QComboBox):
            yield from (x.itemText(i) for i in range(x.count()))
        if isinstance(x, QTabWidget):
            yield from (x.tabText(i) for i in range(x.count()))
        if isinstance(x, QTableWidget):
            yield from (x.horizontalHeaderItem(c).text() for c in range(x.columnCount()) if x.horizontalHeaderItem(c))


class Session(unittest.TestCase):
    def setUp(self):
        QMessageBox.warning = lambda *a: self.fail(a[-1])
        self.w = Window()
        self.wait()

    def wait(self):
        for _ in range(1000):
            app.processEvents()
            if self.w.worker and self.w.worker.isRunning():
                self.w.worker.wait(50)

    def fill(self):
        w = self.w
        w.prompt.setText("draft")
        w.srx.add("->", "X", "Y", "", "2")
        w.cmp[3]()
        w.fdata.add()
        w.notes.setPlainText("note")
        return (w.srx.toPlainText(), w.cmp_list[:], w.fdata.tabs.count(), w.notes.toPlainText(), w.prompt.text())

    def state(self):
        w = self.w
        return (w.srx.toPlainText(), w.cmp_list[:], w.fdata.tabs.count(), w.notes.toPlainText(), w.prompt.text())

    def test_language_and_theme_keep_data(self):
        before = self.fill()
        start_fa = self.w.fa
        if start_fa:
            self.w.rebuild(True)
        left = {t for t in texts(self.w) if PERSIAN.search(t) and t != "فارسی"}
        self.assertEqual(left, set())
        self.w.rebuild(False)
        self.w.rebuild(True)
        self.assertEqual(self.state(), before)
        self.assertTrue(any(PERSIAN.search(t) for t in texts(self.w)))

    def test_close_asks_and_saves(self):
        w = self.w
        w.show()
        for answer, accepted in (("cancel", False), ("discard", True)):
            w.ask_close = lambda: answer
            event = QCloseEvent()
            w.closeEvent(event)
            self.assertEqual(event.isAccepted(), accepted)
        before = self.fill()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp, "p.kine"))
            w.path = lambda *a: path
            w.ask_close = lambda: "save"
            event = QCloseEvent()
            w.closeEvent(event)
            self.assertTrue(event.isAccepted() and Path(path).exists())
            w.srx.table.setRowCount(0)
            w.cmp_list.clear()
            w.load()
            self.wait()
            self.assertEqual(self.state()[:4], before[:4])
        w.hide()

    def test_guides(self):
        for i in range(self.w.pages.count()):
            for fa in (True, False):
                self.assertIn("<p>", guide.page(i, fa))
