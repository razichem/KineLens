import os, unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox
from kinelens.gui import Window

app = QApplication.instance() or QApplication([])


class Gui(unittest.TestCase):
    def setUp(self):
        self.errors = []
        QMessageBox.warning = lambda *a: self.errors.append(a[-1])
        self.w = Window()

    def wait(self):
        while self.w.worker and self.w.worker.isRunning():
            self.w.worker.wait(20)
            app.processEvents()
        app.processEvents()

    def test_every_page_and_action(self):
        w = self.w
        for i in range(w.pages.count()):
            w.select(i)
        for op in (w.simulate, w.calculate, lambda: w.demo(True), lambda: w.demo(False)):
            op()
            self.wait()
        w.refresh(True)
        self.wait()
        for i in range(w.extra.count()):
            w.extra.setCurrentIndex(i)
            w.set_extra()
            w.run_extra()
            self.wait()
        w.real_example()
        w.run_fit(False)
        self.wait()
        self.assertIn("SSE = 19.87", w.fout.toPlainText())
        w.rebuild(True)
        w.rebuild(False)
        self.wait()
        self.assertEqual(self.errors, [])
