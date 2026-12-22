import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile, unittest
from pathlib import Path
from PySide6.QtWidgets import QApplication
from kinelens.gui import Window
from kinelens.research import extract


class Desktop(unittest.TestCase):
    def test_roundtrip(self):
        app = QApplication.instance() or QApplication([])
        w = Window()
        w.show()
        app.processEvents()
        with tempfile.TemporaryDirectory() as d:
            w.notes.setPlainText("کیامهر")
            for i in range(7):
                w.select(i)
                w.spec.setCurrentIndex(i)
                app.processEvents()
            w.rebuild(False)
            w.rebuild(True)
            w.select(0)
            w.spec.setCurrentIndex(1)
            w.preset(3)
            w.pin()
            w.preset(4)
            for i in range(5):
                w.mode.setCurrentIndex(i)
            for k in ("pdf", "py", "md", "svg", "kine"):
                path = Path(d) / ("test." + k)
                w.path = lambda *a: str(path)
                if k == "svg":
                    w.export_plot(w.fig)
                elif k == "kine":
                    w.save()
                else:
                    w.export(k)
                self.assertGreater(path.stat().st_size, 100)
                if k == "pdf":
                    self.assertIn("KineLens", extract(path))
                if k == "py":
                    compile(path.read_text("utf8"), "script", "exec")
            w.notes.clear()
            w.load()
            w.worker.wait()
            app.processEvents()
            self.assertEqual(w.notes.toPlainText(), "کیامهر")
            self.assertEqual(w.result["best"]["model"], 1)
            w.close()
