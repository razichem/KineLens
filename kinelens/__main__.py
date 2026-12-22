import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = os.environ.get("KINELENS_THREADS", "1")
from PySide6.QtWidgets import QApplication
from .gui import Window

app = QApplication([])
win = Window()
win.show()
raise SystemExit(app.exec())
