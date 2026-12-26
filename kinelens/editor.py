"""Table editors for reactions and experiments; they read/write the fitting text format."""
import re
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QComboBox, QPushButton, QTabWidget, QLineEdit, QLabel, QHeaderView,
)
from . import fitting
from .i18n import t

KINDS = [("->", "یک‌طرفه →"), ("<->", "برگشت‌پذیر ⇌"), ("order", "مرتبه دلخواه"), ("mm", "آنزیمی (M-M)")]
TEMPLATES = {
    "تبدیل A → B": ("->", "A", "B", ""),
    "تجزیه A → B + C": ("->", "A", "B + C", ""),
    "ترکیب A + B → C": ("->", "A + B", "C", ""),
    "تبادل A + B → C + D": ("->", "A + B", "C + D", ""),
    "دیمرشدن 2A → B": ("->", "2 A", "B", ""),
    "مرتبه سوم 2A + B → C": ("->", "2 A + B", "C", ""),
    "برگشتی A ⇌ B": ("<->", "A", "B", ""),
    "برگشتی A + B ⇌ C + D": ("<->", "A + B", "C + D", ""),
    "کاتالیزوری A + E → B + E": ("->", "A + E", "B + E", ""),
    "خودکاتالیزوری A + B → 2B": ("->", "A + B", "2 B", ""),
    "مرتبه صفر": ("order", "A", "B", "A=0"),
    "مرتبه کسری": ("order", "A", "B", "A=0.5"),
    "میکائیلیس–منتن": ("mm", "S", "P", "S"),
}


TEMPLATE_EN = dict(zip(TEMPLATES, ["A → B conversion","Decomposition A → B + C","Synthesis A + B → C","Exchange A + B → C + D","Dimerisation 2A → B","Third order 2A + B → C","Reversible A ⇌ B","Reversible A + B ⇌ C + D","Catalytic A + E → B + E","Autocatalytic A + B → 2B","Zero order","Fractional order","Michaelis–Menten"]))
KIND_EN = ["One-way →", "Reversible ⇌", "Custom order", "Enzyme (M-M)"]


class Grid(QTableWidget):
    """Table with Excel-style paste."""

    def __init__(self, *size):
        super().__init__(*size)
        self.verticalHeader().setDefaultSectionSize(36)
        self.horizontalHeader().setMinimumSectionSize(90)

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.StandardKey.Paste):
            r0, c0 = max(self.currentRow(), 0), max(self.currentColumn(), 0)
            for i, line in enumerate(QApplication.clipboard().text().rstrip("\n").split("\n")):
                for j, v in enumerate(line.split("\t")):
                    if c0 + j < self.columnCount():
                        if r0 + i >= self.rowCount():
                            self.setRowCount(r0 + i + 1)
                        self.setItem(r0 + i, c0 + j, QTableWidgetItem(v.strip()))
        elif e.key() == Qt.Key.Key_Delete:
            for it in self.selectedItems():
                it.setText("")
        else:
            super().keyPressEvent(e)

    def cell(self, r, c):
        it = self.item(r, c)
        return it.text().strip() if it else ""


def number(text, where):
    """Accepts Persian/Arabic digits and decimal commas."""
    clean = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫,", "01234567890123456789.."))
    try:
        value = float(clean)
        if not np.isfinite(value):
            raise ValueError
    except ValueError:
        raise ValueError(t(f"{where}: «{text}» عدد نیست", f"{where}: '{text}' is not a number"))
    return clean


def button(text, op):
    b = QPushButton(text)
    b.clicked.connect(lambda _=False: op())
    return b


def row(*widgets):
    h = QHBoxLayout()
    for w in widgets:
        h.addWidget(w)
    return h


class Reactions(QWidget):
    def __init__(self, rates=False, changed=lambda: None):
        super().__init__()
        self.changed, self.rates = changed, rates
        self.table = Grid(0, 6)
        self.table.setHorizontalHeaderLabels([t("نوع", "Type"), t("واکنش‌دهنده‌ها", "Reactants"), t("فرآورده‌ها", "Products"), t("مرتبه / سوبسترا", "Order / substrate"), "k", "Km"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 160)
        for c in (4, 5):
            self.table.setColumnHidden(c, not rates)
        self.table.itemChanged.connect(lambda _: self.changed())
        self.pick = QComboBox()
        for name in TEMPLATES:
            self.pick.addItem(t(name, TEMPLATE_EN[name]), name)
        v = QVBoxLayout(self)
        v.addLayout(row(self.pick, button(t("افزودن واکنش", "Add reaction"), lambda: self.add(*TEMPLATES[self.pick.currentData()])),
                        button(t("حذف ردیف", "Delete row"), self.remove)))
        v.addWidget(self.table)

    def add(self, kind, left, right, extra, k="0.3", km="0.5"):
        r = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(r)
        box = QComboBox()
        for (key, title), en in zip(KINDS, KIND_EN):
            box.addItem(t(title, en), key)
        box.setCurrentIndex([x[0] for x in KINDS].index(kind))
        box.currentIndexChanged.connect(lambda _: self.changed())
        self.table.setCellWidget(r, 0, box)
        for c, value in enumerate((left, right, extra, k, km), 1):
            self.table.setItem(r, c, QTableWidgetItem(value))
        self.table.blockSignals(False)
        self.changed()

    def remove(self):
        self.table.removeRow(max(self.table.currentRow(), 0))
        self.changed()

    def rows(self):
        t = self.table
        return [(t.cellWidget(r, 0).currentData(), *(t.cell(r, c) for c in range(1, 6))) for r in range(t.rowCount())]

    def toPlainText(self):
        out = []
        for kind, a, b, extra, k, km in self.rows():
            if not a or not b:
                continue
            line = f"{a} {'<->' if kind == '<->' else '->'} {b}"
            if kind in ("order", "mm"):
                line += f" ; {kind} {extra}"
            out.append(line)
        return "\n".join(out)

    def setPlainText(self, text):
        self.table.setRowCount(0)
        for line in text.replace("→", "->").replace("⇌", "<->").splitlines():
            line, _, law = line.partition(";")
            if not line.strip():
                continue
            arrow = "<->" if "<->" in line else "->"
            a, b = (s.strip() for s in line.split(arrow))
            word, _, rest = law.strip().partition(" ")
            if word in ("order", "mm"):
                self.add(word, a, b, rest)
            else:
                self.add(arrow, a, b, "")


class Experiments(QWidget):
    def __init__(self):
        super().__init__()
        self.species = []
        self.tabs = QTabWidget()
        v = QVBoxLayout(self)
        v.addLayout(row(button(t("آزمایش جدید", "New experiment"), self.add), button(t("حذف آزمایش", "Delete experiment"), self.remove), button(t("ردیف بیشتر", "More rows"), self.more)))
        v.addWidget(self.tabs)
        v.addWidget(QLabel(t("داده را از اکسل کپی کن و با Ctrl+V بچسبان. خانه خالی = اندازه‌گیری نشده.", "Copy from Excel and paste with Ctrl+V. Empty cell = not measured.")))

    def add(self, initial=None, temp="298.15", extra="", columns=None, data=()):
        page = QWidget()
        page.start = Grid(1, 0)
        page.start.verticalHeader().hide()
        page.start.setFixedHeight(104)
        page.temp = QLineEdit(temp)
        page.extra = QLineEdit(extra)
        page.extra.setPlaceholderText(t("فقط برای جذب:  ε A = 1200 | l=1", "Absorbance only:  ε A = 1200 | l=1"))
        page.data = Grid(max(len(data), 12), 0)
        page.data.setMinimumHeight(230)
        v = QVBoxLayout(page)
        v.addWidget(QLabel(t("غلظت اولیه", "Initial concentration")))
        v.addWidget(page.start)
        v.addLayout(row(QLabel(t("دما (K)", "Temperature (K)")), page.temp, page.extra))
        v.addWidget(page.data, 1)
        self.tabs.addTab(page, t(f"آزمایش {self.tabs.count() + 1}", f"Experiment {self.tabs.count() + 1}"))
        self.fill(page, initial or {}, columns or ["t", *self.species], data)
        self.tabs.setCurrentWidget(page)

    def fill(self, page, initial, columns, data):
        names = list(dict.fromkeys([*self.species, *initial]))
        page.start.setColumnCount(len(names))
        page.start.setHorizontalHeaderLabels(names)
        for c, n in enumerate(names):
            page.start.setItem(0, c, QTableWidgetItem(str(initial.get(n, ""))))
        columns = list(dict.fromkeys(["t", *columns[1:], *self.species]))
        page.data.clearContents()
        page.data.setColumnCount(len(columns))
        page.data.setHorizontalHeaderLabels(columns)
        for r, values in enumerate(data):
            for n, value in values.items():
                page.data.setItem(r, columns.index(n), QTableWidgetItem(str(value)))

    def read(self, page):
        head = [page.data.horizontalHeaderItem(c).text() for c in range(page.data.columnCount())]
        data = [{n: page.data.cell(r, c) for c, n in enumerate(head) if page.data.cell(r, c)}
                for r in range(page.data.rowCount())]
        start = {page.start.horizontalHeaderItem(c).text(): page.start.cell(0, c)
                 for c in range(page.start.columnCount()) if page.start.cell(0, c)}
        return start, head, [d for d in data if "t" in d]

    def state(self):
        """Raw cells, so half-finished tables survive saving."""
        out = []
        for i in range(self.tabs.count()):
            page = self.tabs.widget(i)
            start, head, _ = self.read(page)
            data = [{n: page.data.cell(r, c) for c, n in enumerate(head) if page.data.cell(r, c)}
                    for r in range(page.data.rowCount())]
            while data and not data[-1]:
                data.pop()
            out.append([start, page.temp.text(), page.extra.text(), head, data])
        return out

    def restore(self, state):
        self.tabs.clear()
        for start, temp, extra, head, data in state:
            self.add(start, temp, extra, head, data)

    def sync(self, species):
        self.species = species
        for i in range(self.tabs.count()):
            page = self.tabs.widget(i)
            start, head, data = self.read(page)
            used = [n for n in head if n in species or any(n in d for d in data)]
            self.fill(page, start, used or ["t"], data)

    def more(self):
        t = self.tabs.currentWidget().data
        t.setRowCount(t.rowCount() + 10)

    def remove(self):
        if self.tabs.count() > 1:
            self.tabs.removeTab(self.tabs.currentIndex())

    def toPlainText(self):
        blocks = []
        for i in range(self.tabs.count()):
            page = self.tabs.widget(i)
            start, head, data = self.read(page)
            where = t(f"آزمایش {i + 1}", f"Experiment {i + 1}")
            for r in range(page.data.rowCount()):
                if not page.data.cell(r, 0) and any(page.data.cell(r, c) for c in range(1, len(head))):
                    raise ValueError(t(f"{where}، ردیف {r + 1}: زمان t خالی است", f"{where}, row {r + 1}: time t is empty"))
            start = {n: number(v, t(f"{where}، غلظت اولیه {n}", f"{where}, initial {n}")) for n, v in start.items()}
            data = [{n: number(v, t(f"{where}، ستون {n}", f"{where}, column {n}")) for n, v in d.items()} for d in data]
            data.sort(key=lambda d: float(d["t"]))
            first = ", ".join(f"{n}={v}" for n, v in start.items()) or "A=0"
            temp = number(page.temp.text().strip() or "298.15", t(f"{where}، دما", f"{where}, temperature"))
            if float(temp) <= 0:
                raise ValueError(t(f"{where}: دما باید بر حسب کلوین و مثبت باشد", f"{where}: temperature must be positive kelvin"))
            first += f" | T={temp}"
            extra = [s.strip() for s in page.extra.text().split("|") if s.strip()]
            cols = [n for n in head[1:] if any(n in d for d in data)]
            groups = [cols] if extra or all(n in d for d in data for n in cols) else [[n] for n in cols]
            for g in groups:
                lines = ["\t".join(["t", *g])]
                lines += ["\t".join([d["t"], *(d[n] for n in g)]) for d in data if all(n in d for n in g)]
                if g:
                    blocks.append("\n".join([first, *extra, *lines]))
        return "\n\n".join(blocks)

    def setPlainText(self, text):
        self.tabs.clear()
        for block in re.split(r"\n\s*\n", text.strip()):
            rows = [r.strip() for r in block.splitlines() if r.strip() and r.strip()[0] != "#"]
            if not rows:
                continue
            head, _, temp = rows.pop(0).partition("|")
            extra = []
            while rows and fitting.cells(rows[0])[0] != "t":
                extra.append(rows.pop(0))
            cols = fitting.cells(rows[0]) if rows else ["t"]
            data = [dict(zip(cols, fitting.cells(r))) for r in rows[1:]]
            self.add(fitting.initial(head), temp.partition("=")[2] or "298.15", " | ".join(extra), cols, data)
        if not self.tabs.count():
            self.add()
