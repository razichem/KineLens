import os, unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from kinelens import editor, fitting
from kinelens.gui import Window

app = QApplication.instance() or QApplication([])


class ComparePage(unittest.TestCase):
    def table(self, rows, names=("استیک اسید", "B")):
        e = editor.Experiments()
        e.sync(list(names))
        t = e.tabs.widget(0).data if e.tabs.count() else (e.add(), e.tabs.widget(0).data)[1]
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                t.setItem(r, c, editor.QTableWidgetItem(v))
        e.tabs.widget(0).start.setItem(0, 0, editor.QTableWidgetItem("۱"))
        return e

    def test_names_with_spaces_persian_digits_and_comma(self):
        e = self.table([("۲", "۰٫۵۴۸۸", "0,4512"), ("0", "1", "0"), ("1", "0.7408", "")])
        r = fitting.fit("استیک اسید -> B", e.toPlainText())
        self.assertAlmostEqual(r["k"][0], 0.3, places=3)

    def test_bad_cells_are_reported(self):
        for rows in ([("0", "abc", "0")], [("", "1", "0")], [("0", "nan", "0")]):
            with self.assertRaises(ValueError):
                self.table(rows).toPlainText()

    def test_page_end_to_end(self):
        errors = []
        QMessageBox.warning = lambda *a: errors.append(a[-1])
        w = Window()

        def wait():
            for _ in range(2000):
                app.processEvents()
                if w.worker and w.worker.isRunning():
                    w.worker.wait(50)

        wait()
        w.demo(False)
        wait()
        rx, data, out, add, run, take = w.cmp
        add()
        take()
        run()
        wait()
        self.assertEqual(errors, [])
        self.assertIn("%", out.toPlainText())
