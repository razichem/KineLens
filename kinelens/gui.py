from PySide6.QtWidgets import QDialog, QFormLayout, QDialogButtonBox
from . import studio
from PySide6.QtWidgets import (
    QProgressBar, QTabWidget, QScrollArea,
    QApplication,
    QListView,
    QStyledItemDelegate,
    QStyleFactory,
    QToolButton,
)
from PySide6.QtGui import QIcon, QPixmap, QPalette, QDesktopServices, QIcon
from PySide6.QtCore import QUrl, QSize
import os, re, json, math, traceback
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
    QFileDialog,
    QMessageBox,
    QTextEdit,
    QCheckBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QSizePolicy,
    QScrollArea,
    QInputDialog,
)
from PySide6.QtCore import Qt, QThread, Signal, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QPolygonF
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from .catalog import NETWORKS, COMPOUNDS
from . import inference as kin, lab, iofiles as files, research

COL = ["#1e88e5", "#9b4dff", "#14a6a0", "#d6568b"]
LTR = Qt.LayoutDirection.LeftToRight
RTL = Qt.LayoutDirection.RightToLeft


def label(text, kind=""):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(kind)
    return w


def field(x, width=86):
    w = QLineEdit(str(x))
    w.setLayoutDirection(LTR)
    if width:
        w.setFixedWidth(width)
    return w


def box(*items, vertical=False, name="", pad=0):
    w = QWidget()
    w.setObjectName(name)
    layout = (QVBoxLayout if vertical else QHBoxLayout)(w)
    layout.setSpacing(10)
    layout.setContentsMargins(pad, pad, pad, pad)
    for i in items:
        if i is None:
            layout.addStretch()
        elif isinstance(i, tuple):
            layout.addWidget(*i)
        else:
            layout.addWidget(i)
    return w


def combo(items):
    w = QComboBox()
    w.setView(QListView())
    w.setItemDelegate(QStyledItemDelegate(w))
    w.setMinimumHeight(36)
    w.addItems(items)
    return w


FLAGS = {
    "ambiguous": ("No mechanism is clearly best", "هیچ مسیری با اطمینان برتر نیست"),
    "A-only": ("Only A measured: also measure B or I", "فقط A داری؛ B یا I را هم اندازه بگیر"),
    "outlier": ("Some points fit poorly", "بعضی نقاط با مدل جور نیستند"),
    "negative": ("Negative concentrations in data", "غلظت منفی در داده هست"),
    "balance": ("Total concentration exceeds A₀", "جمع غلظت‌ها از A₀ بیشتر است"),
    "balance-low": ("Total concentration is below A₀", "جمع غلظت‌ها از A₀ کمتر است"),
    "boundary": ("A rate hit the search limit", "یک ثابت سرعت به مرز جست‌وجو رسیده"),
    "fast-step": (
        "A very short-lived intermediate (faster than your sampling) cannot be ruled out: sample earlier",
        "حدواسط خیلی کوتاه‌عمر (سریع‌تر از نمونه‌برداری) رد نمی‌شود؛ در زمان‌های ابتدایی‌تر نمونه بگیر",
    ),
    "reversible": (
        "A reversible model fits much better: use the Fit to data page",
        "مدل برگشت‌پذیر بسیار بهتر برازش می‌شود؛ از صفحه «برازش روی داده» استفاده کن",
    ),
    "grid": ("Interval too narrow for the grid", "بازه از دقت شبکه باریک‌تر است"),
}


from . import fitting, editor, assistant, i18n, help as guide

LOGO = Path(__file__).parent / "assets" / "logo.png"


def scrollable(page):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidget(page)
    return area


class Task(QThread):
    done = Signal(object)

    def __init__(self, op):
        super().__init__()
        self.op = op

    def run(self):
        try:
            self.done.emit(self.op())
        except Exception as exc:
            self.done.emit(exc)


class Board(QWidget):
    """Click source, then destination to add, change or remove a directed edge."""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.start = None
        self.setMinimumSize(255, 195)

    def vertices(self):
        return [
            QPointF(x * self.width(), y * self.height())
            for x, y in [(0.14, 0.5), (0.50, 0.14), (0.86, 0.5), (0.50, 0.86)]
        ]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        nodes = self.vertices()
        for a, b, k in self.app.edges:
            u, v = nodes[a], nodes[b]
            dx = v.x() - u.x()
            dy = v.y() - u.y()
            l = math.hypot(dx, dy)
            d = QPointF(dx / l, dy / l)
            n = QPointF(-dy / l, dx / l)
            end = v - d * 23 + n * 6
            p.setPen(QPen(QColor("#7894a2"), 2))
            p.drawLine(u + n * 6, end)
            p.setBrush(QColor("#7894a2"))
            p.drawPolygon(QPolygonF([end, end - d * 9 + n * 4, end - d * 9 - n * 4]))
            p.setPen(QColor(self.app.ink))
            p.drawText((u + v) * 0.5 + n * 17 - QPointF(9, 0), str(k))
        for j, c in enumerate(nodes):
            p.setPen(QPen(QColor("#edb42f" if self.start == j else COL[j]), 4))
            p.setBrush(QColor(COL[j]))
            p.drawEllipse(c, 19, 19)
            p.setPen(QColor("white"))
            p.drawText(c + QPointF(-5, 5), "AIBC"[j])
            if self.app.names[j] != "AIBC"[j]:
                p.setPen(QColor(self.app.ink))
                p.drawText(
                    QRectF(c.x() - 65, c.y() + 21, 130, 20),
                    Qt.AlignmentFlag.AlignHCenter,
                    self.app.names[j],
                )
        p.end()

    def mousePressEvent(self, event):
        for j, c in enumerate(self.vertices()):
            if (event.position() - c).manhattanLength() > 29:
                continue
            if self.start is None:
                self.start = j
            else:
                i, self.start = self.start, None
                if i != j:
                    old = next(
                        (k for a, b, k in self.app.edges if (a, b) == (i, j)), 0.25
                    )
                    k, ok = QInputDialog.getDouble(
                        self,
                        "AIBC"[i] + " → " + "AIBC"[j],
                        self.app.tr2(
                            "Rate (s⁻¹) · 0 removes",
                            "ثابت سرعت (۱ بر ثانیه) · صفر برای حذف",
                        ),
                        old,
                        0,
                        1e5,
                        6,
                    )
                    if ok:
                        self.app.edges = [e for e in self.app.edges if e[:2] != [i, j]]
                        if k:
                            self.app.edges.append([i, j, k])
                        self.app.guard(self.app.simulate)
            self.update()
            break


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.fa = True
        self.dark = False
        self.page = 0
        self.worker = None
        self.setWindowTitle("KineLens")
        self.resize(1300, 810)
        self.t, self.y = kin.example()
        self.source = "Synthetic AB · seed 42"
        self.opts = ["1", "0.03", "1,1,2,2"]
        self.edges = [[0, 1, 0.52], [1, 2, 0.23]]
        self.note = ""
        self.title = "Kinetics 01"
        self.result = None
        self.names = list("AIBC")
        self.scenario = None
        self.uv = None
        self.history, self.consent = [], False
        self.fit_rx = "A <-> B"
        self.fit_data = "A=1 | T=298\nt A B\n0 1 0\n2 0.55 0.45\n5 0.33 0.67\n10 0.26 0.74"
        self.build()

    def help(self):
        QDesktopServices.openUrl(
            QUrl.fromLocalFile(
                str(Path(__file__).resolve().parents[1] / ("Guide-FA.html" if self.fa else "KineLens-User-Guide-English.html"))
            )
        )

    def tr2(self, en, fa):
        i18n.record(fa, en)
        return fa if self.fa else en

    def guard(self, op):
        try:
            return op()
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "KineLens", str(e))

    def btn(self, text, op, kind=""):
        b = QPushButton(text)
        b.setObjectName(kind)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda checked=False: self.guard(op))
        return b

    def apply_style(self):
        self.ink = "#e7edf5" if self.dark else "#1c1e3c"
        self.bg = "#0f1020" if self.dark else "#f1f0f8"
        self.paper = "#191a30" if self.dark else "#ffffff"
        line = "#3a3b5c" if self.dark else "#e2e0f0"
        muted = "#a3b8c5" if self.dark else "#587182"
        app = QApplication.instance()
        if app.style().objectName().lower() != "fusion":
            app.setStyle("Fusion")
        pal = app.palette()
        for role, value in dict(
            Window=self.bg,
            WindowText=self.ink,
            Base=self.paper,
            AlternateBase=self.bg,
            Text=self.ink,
            Button=self.paper,
            ButtonText=self.ink,
            Highlight="#5b3fd6",
            HighlightedText="#ffffff",
            ToolTipBase=self.paper,
            ToolTipText=self.ink,
            PlaceholderText=muted,
        ).items():
            pal.setColor(getattr(QPalette.ColorRole, role), QColor(value))
        app.setPalette(pal)
        self.setLayoutDirection(RTL if self.fa else LTR)
        self.setStyleSheet(f"""
        QMainWindow,QWidget#base{{background:{self.bg}}}
        QWidget{{color:{self.ink};font-size:15px}}
        QWidget#rail{{background:#141a3a}}
        QLabel#brand{{font-size:25px;font-weight:bold;color:white;padding:8px}}
        QLabel#credit{{font-size:14px;color:#c9bcff;background:#2b2560;border-radius:8px;padding:8px}}
        QLabel#header{{font-weight:600;font-size:23px}}
        QLabel#h{{font-weight:600;font-size:16px}}
        QLabel#sub{{color:{muted};font-size:14px}}
        QWidget#card{{background:{self.paper};border:1px solid {line};border-radius:11px}}
        QPushButton,QLineEdit,QComboBox,QTextEdit,QTableWidget{{background:{self.paper};border:1px solid {line};border-radius:6px;padding:7px}}
        QPushButton{{padding:8px 13px;font-weight:500}}
        QPushButton:hover{{border-color:#7c5cff;color:#6a4be8}}
        QPushButton#go{{color:white;background:#5b3fd6;border-color:#5b3fd6}}
        QPushButton#go:hover{{background:#4a31b8}}
        QPushButton#nav,QPushButton#on{{background:transparent;color:#cfd0ee;border:none;text-align:{"right" if self.fa else "left"};padding:10px}}
        QPushButton#on,QPushButton#nav:hover{{background:#5b3fd6;color:#ffffff}}
        QHeaderView::section{{background:{self.bg};color:{self.ink};padding:6px;border:none}}
        QTableWidget{{gridline-color:{line}}}
        QToolBar,QScrollArea{{background:transparent;border:none}} QToolButton{{background:#eeecf9}}
        QComboBox QAbstractItemView,QListView,QMenu{{background-color:{self.paper};color:{self.ink};selection-color:white;selection-background-color:#5b3fd6;border:1px solid {line};outline:0;padding:4px}}
        QComboBox QAbstractItemView::item,QListView::item{{min-height:34px;padding:3px 9px;color:{self.ink};background-color:{self.paper}}}
        QListView::item:selected,QListView::item:hover,QComboBox QAbstractItemView::item:selected,QComboBox QAbstractItemView::item:hover,QMenu::item:selected{{color:#ffffff;background-color:#5b3fd6;border-radius:4px}}
        QComboBox:focus,QLineEdit:focus,QTextEdit:focus{{border:1px solid #7c5cff}}
        QToolButton{{background:{self.paper};color:{self.ink};padding:5px 8px;border:1px solid {line};border-radius:5px;margin:2px}}
        QToolButton:checked,QToolButton:hover{{background:#5b3fd6;color:white}}
        QTabBar::tab{{background:{self.paper};color:{self.ink};border-radius:6px;padding:10px 18px;margin:2px}}
        QTabBar::tab:selected{{background:#5b3fd6;color:white}}
        QToolTip{{background:{self.paper};color:{self.ink}}}
        """)

    def build(self):
        i18n.FA = self.fa
        T = self.tr2
        self.apply_style()
        titles = [
            T("Model comparison", "مقایسه مکانیسم‌ها"),
            T("Reaction network", "شبکه واکنش"),
            T("Virtual laboratory", "آزمایشگاه مجازی"),
            T("Graph digitizer", "استخراج از نمودار"),
            T("KineAI and literature", "دستیار و مقالات"),
            T("Research notebook", "دفترچه پژوهشی"),
            T("Advanced analysis", "تحلیل پیشرفته"),
        ]
        self.nav = [
            self.btn(n, lambda i=i: self.select(i), "nav") for i, n in enumerate(titles)
        ]
        self.heading = label("", "header")
        self.project = field(self.title, 155)
        rail = box(
            label("KineLens", "brand"),
            *self.nav,
            None,
            self.btn(
                T("Dark / light", "روشن / تیره"), lambda: self.rebuild(False), "nav"
            ),
            self.btn(
                self.tr2("فارسی", "English"), lambda: self.rebuild(True), "nav"
            ),
            self.btn(T("User guide", "راهنمای برنامه"), self.help, "nav"),
            vertical=True,
            name="rail",
            pad=14,
        )
        rail.setFixedWidth(220)
        self.head = box(
            self.heading,
            None,
            self.project,
            self.btn(T("Open", "باز کردن"), self.load),
            self.btn(T("Save project", "ذخیره پروژه"), self.save, "go"),
        )
        self.pages = QStackedWidget()
        self.pages.addWidget(scrollable(self.compare_tabs()))
        self.pages.addWidget(scrollable(self.net_page()))
        self.pages.addWidget(scrollable(self.lab_page()))
        self.pages.addWidget(scrollable(self.digi_page()))
        self.pages.addWidget(scrollable(self.ai_page()))
        self.notes = QTextEdit()
        self.notes.setPlainText(self.note)
        self.pages.addWidget(
            box(
                label(
                    T(
                        "Saved with the local project",
                        "یادداشت‌ها همراه پروژه ذخیره می‌شوند",
                    ),
                    "sub",
                ),
                self.notes,
                vertical=True,
                name="card",
                pad=16,
            )
        )
        self.pages.addWidget(scrollable(self.advanced()))
        self.pages.addWidget(scrollable(self.fit_page()))
        self.pages.addWidget(scrollable(self.overview_page()))
        titles += [T("Fit to data", "برازش روی داده"), T("Overview", "نمای کلی")]
        for i in (7, 8):
            self.nav.append(self.btn(titles[i], lambda i=i: self.select(i), "nav"))
        order = [8, 0, 7, 1, 2, 3, 6, 4, 5]
        items = rail.layout()
        for b in self.nav:
            items.removeWidget(b)
        for pos, i in enumerate(order):
            items.insertWidget(1 + pos, self.nav[i])
        mark = QLabel()
        pix = QPixmap(str(LOGO))
        mark.setPixmap(pix.scaled(72, 72, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        items.insertWidget(0, mark)
        self.setWindowIcon(QIcon(str(LOGO)))
        items.addWidget(self.btn(self.tr2("❓ Section guide", "❓ راهنمای این بخش"), self.section_help, "nav"))
        main = box(self.head, (self.pages, 1), vertical=True, pad=20)
        main.setMinimumSize(960, 675)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(main)
        main.setObjectName("base")
        scroll.viewport().setObjectName("base")
        self.setCentralWidget(box(rail, (scroll, 1), name="base"))
        self.select(self.page)
        if self.result is None and not hasattr(self, "built"):
            self.refresh()
        self.built = True
        if self.result:
            self.overview(self.result)

    def select(self, i):
        self.page = i
        self.pages.setCurrentIndex(i)
        self.heading.setText(self.nav[i].text())
        for j, b in enumerate(self.nav):
            b.setObjectName("on" if i == j else "nav")
            b.style().unpolish(b)
            b.style().polish(b)

    def rebuild(self, lang):
        """Switch language or theme in place: nothing the user typed is recreated."""
        if self.worker and self.worker.isRunning():
            return
        if lang:
            self.fa = not self.fa
            i18n.FA = self.fa
        else:
            self.dark = not self.dark
        self.apply_style()
        if lang:
            i18n.translate(self)
        for canvas in self.findChildren(FigureCanvasQTAgg):
            figure = canvas.figure
            figure.set_facecolor(self.paper)
            for ax in figure.axes:
                ax.set_facecolor(self.paper)
                ax.tick_params(colors=self.ink)
                ax.xaxis.label.set_color(self.ink)
                ax.yaxis.label.set_color(self.ink)
                if ax.get_legend():
                    for text in ax.get_legend().get_texts():
                        text.set_color(self.ink)
            canvas.draw_idle()
        self.board.update()
        # refresh generated text; a half-typed field must not stop the switch
        redo = [self.simulate, self.calculate, self.draw_img]
        if self.result:
            redo.insert(0, lambda: self.present(self.result))
        for op in redo:
            try:
                op()
            except ValueError:
                pass
        self.select(self.page)

    def remember(self):
        self.note = self.notes.toPlainText()
        self.title = self.project.text()
        self.opts = [w.text() for w in self.inputs]

    def plot(self):
        fig = Figure(figsize=(5, 3), dpi=100, layout=None, facecolor=self.paper)
        fig.subplots_adjust(left=0.16, right=0.95, top=0.93, bottom=0.18)
        c = FigureCanvasQTAgg(fig)
        c.setMinimumSize(220, 180)
        c.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        toolbar = NavigationToolbar2QT(c, self, coordinates=False)
        toolbar.setLayoutDirection(LTR)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        for act in toolbar.actions():
            words = {
                "Home": "خانه",
                "Back": "قبلی",
                "Forward": "بعدی",
                "Pan": "حرکت",
                "Zoom": "بزرگ‌نمایی",
                "Save": "ذخیره",
            }
            name = act.text()
            if name in words:
                act.setText(self.tr2(name, words[name]))
                act.setIcon(QIcon())
            elif not act.isSeparator():
                act.setVisible(False)
        return fig, box((c, 1), toolbar, vertical=True, name="card", pad=9)

    def axes(self, fig, three=False):
        fig.clear()
        ax = fig.add_subplot(111, projection="3d" if three else None)
        ax.set_facecolor(self.paper)
        ax.tick_params(colors=self.ink, labelsize=9)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_color(self.ink)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(True, alpha=0.18)
        return ax

    def finish(self, ax, x="Time (s)", y="Concentration (M)", legend=True):
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        if legend:
            ax.legend(frameon=False, fontsize=9, labelcolor=self.ink, ncol=2)
        ax.figure.canvas.draw_idle()

    def path(self, fmt, save=False):
        fun = QFileDialog.getSaveFileName if save else QFileDialog.getOpenFileName
        f = fun(self, "KineLens", "", fmt)[0]
        if f and save and not Path(f).suffix:
            f += "." + fmt.split("*.")[1].split(")")[0].split()[0]
        return f

    def export_plot(self, fig):
        f = self.path("SVG (*.svg)", True)
        if f:
            fig.savefig(f, format="svg")

    def analysis_page(self):
        T = self.tr2
        self.inputs = [field(v, w) for v, w in zip(self.opts, [71, 74, 108])]
        for w in self.inputs:
            w.textChanged.connect(self.stale)
        self.edu = QCheckBox(T("Student guide", "راهنمای دانشجو"))
        self.edu.setChecked(True)
        self.grid = combo(["61", "121", "161"])
        self.grid.setCurrentIndex(1)
        self.grid.currentIndexChanged.connect(self.stale)
        self.src = label("", "sub")
        self.spec = combo(
            [
                "A",
                "B",
                "I",
                "C",
                T("Residuals", "باقیمانده‌ها"),
                T("Design scores", "امتیاز آزمایش"),
                T("3D · design", "طرح سه‌بعدی"),
            ]
        )
        self.spec.setCurrentIndex(1)
        self.spec.currentIndexChanged.connect(self.redraw)
        self.fig, plot = self.plot()
        data = box(
            self.btn(T("Import CSV / Excel", "ورود CSV / Excel"), self.import_file),
            self.btn(T("Paste data", "چسباندن داده"), self.paste_data),
            self.btn(T("Example A", "مثال A"), lambda: self.demo(True)),
            self.btn(T("Example A+B", "مثال A+B"), lambda: self.demo(False)),
            self.src,
            None,
            self.edu,
        )
        cost = label(T("Cost A,B,I,C", "هزینه A,B,I,C"))
        cost.setToolTip(
            T("0 excludes a measurement", "صفر یعنی اندازه‌گیری در دسترس نیست")
        )
        controls = box(
            label("A₀ (M)"),
            self.inputs[0],
            label("σ (M)"),
            self.inputs[1],
            cost,
            self.inputs[2],
            None,
            self.btn(T("Analyze", "تحلیل داده"), lambda: self.refresh(True), "go"),
            name="card",
            pad=11,
        )
        self.rank = QTableWidget(3, 3)
        self.rank.setLayoutDirection(LTR)
        self.rank.setHorizontalHeaderLabels(["Model", "P (%)", "RMSE / M"])
        self.rank.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.rank.verticalHeader().hide()
        self.rank.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.rank.setFixedHeight(148)
        self.finding = label("", "h")
        self.finding.setWordWrap(True)
        self.guide = label("", "sub")
        self.guide.setWordWrap(True)
        self.edu.toggled.connect(self.guide.setVisible)
        self.detail = QTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setLayoutDirection(LTR)
        self.detail.setMinimumHeight(75)
        side = box(
            label(T("Model evidence", "وزن مدل‌ها"), "h"),
            self.rank,
            self.finding,
            self.guide,
            (self.detail, 1),
            vertical=True,
            name="card",
            pad=13,
        )
        side.setMinimumWidth(330)
        side.setMaximumWidth(395)
        actions = box(
            self.spec,
            None,
            self.btn("SVG", lambda: self.export_plot(self.fig)),
            self.btn("PDF", lambda: self.export("pdf")),
            self.btn("Python", lambda: self.export("py")),
            self.btn(T("Paper draft", "پیش‌نویس مقاله"), lambda: self.export("md")),
        )
        extra = box(cost, self.inputs[2], label(T("Grid", "شبکه")), self.grid)
        more = QCheckBox(T("Advanced settings", "تنظیمات پیشرفته"))
        more.toggled.connect(extra.setVisible)
        extra.setVisible(False)
        controls.layout().insertWidget(4, more)
        controls.layout().insertWidget(5, extra)
        steps = label(
            T(
                "1) Add data   2) Set initial A and measurement error σ   3) Press Analyze",
                "۱) داده را وارد کن   ۲) غلظت اولیه A و خطای اندازه‌گیری σ را بده   ۳) «تحلیل داده» را بزن",
            ),
            "sub",
        )
        return box(
            steps,
            data,
            controls,
            (box((box(actions, (plot, 1), vertical=True), 3), (side, 2)), 1),
            vertical=True,
        )

    def overview_page(self):
        T = self.tr2
        self.ofig = Figure(layout="constrained")
        self.ocanvas = FigureCanvasQTAgg(self.ofig)
        self.bars = []
        rows = [label(T("Model probability", "احتمال مدل‌ها"), "h")]
        for name in kin.SCHEMES:
            bar = QProgressBar()
            bar.setRange(0, 1000)
            rows += [label(name), bar]
            self.bars.append(bar)
        self.stats = label("", "h")
        self.advice = label("", "sub")
        self.advice.setWordWrap(True)
        return box(
            box(self.ocanvas, vertical=True, name="card", pad=10),
            box(*rows, self.stats, None, vertical=True, name="card", pad=14),
            box(
                label(T("Recommended experiment", "پیشنهاد آزمایش بعدی"), "h"),
                self.advice,
                None,
                self.btn(T("Details", "مشاهده جزئیات"), lambda: self.select(0), "go"),
                vertical=True,
                name="card",
                pad=14,
            ),
        )

    def overview(self, r):
        for bar, f in zip(self.bars, r["fits"]):
            bar.setValue(round(1000 * f["weight"]))
            bar.setFormat(f"{100 * f['weight']:.1f}%")
        best = r["best"]
        self.stats.setText(f"{kin.SCHEMES[best['model']]}\nRMSE  {best['rmse']:.4g}")
        self.advice.setText(
            research.advice("next", r, self.fa) if r["design"] else research.advice("", r, self.fa)
        )
        ax = self.axes(self.ofig)
        x = np.linspace(0, self.t[-1], 300)
        curves = kin.predict(best["model"], x, float(self.opts[0]), *best["params"])
        for j, name in enumerate(kin.SPECIES):
            if name in curves and np.ptp(curves[name]) > 0:
                ax.plot(x, curves[name], color=COL[j], lw=2, label=name)
                if name in self.y:
                    ax.scatter(self.t, self.y[name], s=18, color=COL[j])
        self.finish(ax)
        self.ocanvas.draw_idle()

    def fit_page(self):
        T = self.tr2
        self.fdata = editor.Experiments()
        self.rx = editor.Reactions(changed=self.sync_species)
        self.rx.setPlainText(self.fit_rx)
        self.fdata.setPlainText(self.fit_data)
        self.sync_species()
        steps = QTabWidget()
        steps.addTab(self.rx, T("1. Reactions", "۱. واکنش‌ها"))
        steps.addTab(self.fdata, T("2. Data", "۲. داده‌ها"))
        self.mechanisms = []
        self.fout = QTextEdit()
        self.fout.setReadOnly(True)
        self.fout.setLayoutDirection(LTR)
        self.ffig = Figure(layout="constrained")
        self.fcanvas = FigureCanvasQTAgg(self.ffig)
        left = box(
            (steps, 1),
            box(
                self.btn(T("Fit", "برازش"), lambda: self.run_fit(False), "go"),
                self.btn(T("Compare mechanisms", "مقایسه مکانیسم‌ها"), lambda: self.run_fit(True)),
                self.btn(T("Real data example", "نمونه داده واقعی"), self.real_example),
            ),
            box(
                self.btn(T("Open Excel", "ورود از اکسل"), self.open_excel),
                self.btn(T("Excel template", "ساخت فایل اکسل الگو"), self.save_template),
                self.btn(T("Add to comparison", "افزودن به مقایسه"), self.keep_mechanism),
                None,
            ),
            vertical=True,
            name="card",
            pad=12,
        )
        right = box((self.fcanvas, 2), (self.fout, 1), vertical=True, name="card", pad=10)
        return box((left, 2), (right, 3))

    def sync_species(self):
        try:
            names = [n for e in fitting.reactions(self.rx.toPlainText()) for s in e for n in s]
        except ValueError:
            return
        self.fdata.sync(list(dict.fromkeys(names)))

    def keep_mechanism(self):
        self.mechanisms.append(self.rx.toPlainText())
        self.statusBar().showMessage(self.tr2(f"{len(self.mechanisms)} mechanisms in the list", f"{len(self.mechanisms)} مکانیسم در فهرست مقایسه"), 5000)

    def section_help(self):
        d = QDialog(self)
        d.setWindowTitle("KineLens")
        d.resize(640, 520)
        view = QTextEdit()
        view.setReadOnly(True)
        view.setLayoutDirection(Qt.LayoutDirection.RightToLeft if self.fa else LTR)
        view.setHtml(guide.page(self.page, self.fa))
        layout = QVBoxLayout(d)
        layout.addWidget(view)
        d.exec()

    def compare_tabs(self):
        tabs = QTabWidget()
        tabs.addTab(self.analysis_page(), self.tr2("A/I/B/C (Bayesian)", "سه مسیر اصلی (بیزی)"))
        tabs.addTab(self.any_page(), self.tr2("Any mechanism (BIC)", "همه مکانیسم‌ها (BIC)"))
        return tabs

    def any_page(self):
        T = self.tr2
        rx, data = editor.Reactions(), editor.Experiments()
        rx.changed = lambda: self.guard(lambda: sync())
        out = QTextEdit()
        out.setReadOnly(True)
        out.setLayoutDirection(LTR)
        figure, plot = self.plot()
        self.cmp_list = []

        def sync():
            try:
                names = [n for m in [*self.cmp_list, rx.toPlainText()] if m
                         for e in fitting.reactions(m) for s in e for n in s]
            except ValueError:
                return
            data.sync(list(dict.fromkeys(names)))

        def add():
            fitting.reactions(rx.toPlainText())
            self.cmp_list.append(rx.toPlainText())
            sync()
            out.setPlainText("\n".join(f"M{i}: {m}".replace("\n", self.tr2("; ", " ، ")) for i, m in enumerate(self.cmp_list, 1)))

        def clear():
            self.cmp_list.clear()
            out.clear()

        def take():
            if not self.y:
                raise ValueError("Load data first")
            names = list(self.y)
            rows = ["\t".join(map(str, r)) for r in zip(self.t, *self.y.values())]
            data.setPlainText("\n".join([f"A={self.inputs[0].text()}", "\t".join(["t", *names]), *rows]))

        def show(r):
            out.setPlainText("\n".join(f"{100 * w:5.1f}%  {t}" for w, (t, _) in zip(r["weights"], r["ranking"]))
                             + "\n\n" + r["text"])
            ax = self.axes(figure)
            for i, (x, sim, t, y) in enumerate(r["curves"]):
                for j, (name, v) in enumerate(sim.items()):
                    ax.plot(x, v, color=f"C{j}", ls=["-", "--", ":", "-."][i % 4], label=name if i == 0 else None)
                    if name in y:
                        ax.scatter(t, y[name], s=18, color=f"C{j}")
            self.finish(ax, x="Time", y="Concentration")
            figure.canvas.draw_idle()

        def run():
            text = data.toPlainText()
            mechanisms = list(self.cmp_list)
            if rx.toPlainText() and rx.toPlainText() not in mechanisms:
                mechanisms.append(rx.toPlainText())
            self.dispatch(lambda: fitting.compare(text, mechanisms), show)

        rx.add("->", "A", "B", "")
        data.add()
        sync()
        self.cmp = (rx, data, out, add, run, take)
        left = QTabWidget()
        left.addTab(rx, T("1. Mechanisms", "۱. مکانیسم‌ها"))
        left.addTab(data, T("2. Data", "۲. داده‌ها"))
        return box(
            box(
                (left, 1),
                box(self.btn(T("Add mechanism", "افزودن مکانیسم"), add), self.btn(T("Clear list", "پاک کردن فهرست"), clear),
                    self.btn(T("Use data of first tab", "داده زبانه اول"), take)),
                self.btn(T("Compare", "مقایسه"), run, "go"),
                vertical=True,
            ),
            box((plot, 2), (out, 1), vertical=True),
        )

    def general_page(self):
        self.srx = editor.Reactions(rates=True)
        self.srx.add("->", "A + B", "C", "", "0.5")
        self.sstart, self.stime = field("A=1, B=2", 0), field("10", 80)
        self.sfig, plot = self.plot()

        def run():
            rows = [r for r in self.srx.rows() if r[1] and r[2]]
            ks = [float(v) for r in rows for v in r[4].split()[: 2 if r[0] == "<->" else 1]]
            if any(r[0] == "<->" and len(r[4].split()) != 2 for r in rows):
                raise ValueError(self.tr2("Reversible: write two constants in the k column", "برای واکنش برگشتی دو ثابت با فاصله در ستون k بنویس"))
            t, y = fitting.simulate(self.srx.toPlainText(), ks, [r[5] for r in rows if r[0] == "mm"],
                                    fitting.initial(self.sstart.text()), float(self.stime.text()))
            ax = self.axes(self.sfig)
            for n, v in y.items():
                ax.plot(t, v, label=n)
            self.finish(ax, x="Time", y="Concentration")
            self.sfig.canvas.draw_idle()

        self.srun = run
        return box(
            self.srx,
            box(label(self.tr2("Initial concentrations", "غلظت اولیه")), self.sstart, label(self.tr2("Time", "زمان")), self.stime,
                self.btn(self.tr2("Run", "اجرا"), run, "go")),
            (plot, 1),
            vertical=True,
        )

    def context(self):
        parts = ["Reactions:\n" + self.rx.toPlainText(), "Data:\n" + self.fdata.toPlainText()[:2500],
                 "Fit output:\n" + self.fout.toPlainText()]
        if self.result:
            parts.append("Mechanism comparison:\n" + kin.summary(self.result))
        return "\n\n".join(parts)

    def send_chat(self):
        text = self.prompt.text().strip()
        if not text:
            return
        url, _ = assistant.settings()
        if not assistant.is_local(url) and not self.consent:
            ask = QMessageBox.question(self, "KineLens", self.tr2("Send your question, data and results to the external service?", "سؤال، داده‌ها و نتایج به سرویس بیرونی فرستاده شود؟"))
            if ask != QMessageBox.StandardButton.Yes:
                return
            self.consent = True
        self.history.append({"role": "user", "content": text})
        self.reply.append("\n🧑 " + text)
        self.prompt.clear()
        history, context = list(self.history), self.context()
        self.dispatch(lambda: assistant.chat(history, context), self.answer)

    def answer(self, raw):
        self.history.append({"role": "assistant", "content": raw})
        text, action = assistant.split_action(raw)
        self.reply.append("\n🤖 " + text)
        if action.get("reactions"):
            fitting.reactions(str(action["reactions"]))
            self.rx.setPlainText(str(action["reactions"]))
            self.reply.append(self.tr2("⚙ Reactions set on the Fit page", "⚙ واکنش‌ها در صفحه برازش تنظیم شد"))
        run = action.get("run")
        if run in ("fit", "compare"):
            self.select(7)
            self.run_fit(run == "compare")
        elif run == "simulate":
            self.select(1)

    def open_excel(self):
        path = QFileDialog.getOpenFileName(self, "KineLens", "", "Excel (*.xlsx)")[0]
        if path:
            rx, data = fitting.read_workbook(path)
            self.rx.setPlainText(rx)
            self.fdata.setPlainText(data)

    def save_template(self):
        path = QFileDialog.getSaveFileName(self, "KineLens", "KineLens-template.xlsx", "Excel (*.xlsx)")[0]
        if path:
            fitting.write_template(path)

    def real_example(self):
        folder = Path(__file__).resolve().parents[1] / "examples"
        self.rx.setPlainText((folder / "pinene-reactions.txt").read_text("utf8"))
        self.fdata.setPlainText((folder / "pinene-data.txt").read_text("utf8"))

    def run_fit(self, comparing):
        rx, data = self.rx.toPlainText(), self.fdata.toPlainText()
        self.dispatch(
            lambda: fitting.compare(data, self.mechanisms or [rx]) if comparing else fitting.fit(rx, data),
            self.show_fit,
        )

    def show_fit(self, r):
        self.fout.setPlainText(r["text"])
        ax = self.axes(self.ffig)
        for i, (x, sim, t, y) in enumerate(r["curves"]):
            for j, (name, v) in enumerate(sim.items()):
                color = f"C{j}"
                ax.plot(x, v, color=color, ls=["-", "--", ":", "-."][i % 4], label=name if i == 0 else None)
                if name in y:
                    ax.scatter(t, y[name], s=18, color=color)
        self.finish(ax, x="Time", y="Concentration")
        self.fcanvas.draw_idle()

    def stale(self, *args):
        self.result = None
        self.rank.clearContents()
        self.fig.clear()
        self.fig.canvas.draw_idle()
        self.detail.clear()
        self.finding.setText(self.tr2("Run analysis", "دوباره تحلیل را اجرا کنید"))
        self.guide.clear()

    def config(self):
        self.remember()
        return (
            self.t,
            self.y,
            float(self.opts[0]),
            float(self.opts[1]),
            [float(k) for k in self.opts[2].split(",")],
            int(self.grid.currentText()),
        )

    def refresh(self, background=False):
        self.stale()
        cfg = self.config()
        self.src.setText(self.source[:28] + " · n=" + str(len(self.t)))
        if background:
            self.dispatch(lambda: kin.analyze(*cfg), self.present)
        else:
            self.present(kin.analyze(*cfg))

    def dispatch(self, op, callback):
        if self.worker and self.worker.isRunning():
            return
        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage(self.tr2("Working…", "در حال پردازش…"))
        self.worker = Task(op)
        self.cb = callback
        self.worker.done.connect(self.completed)
        self.worker.start()

    def completed(self, v):
        self.worker.wait()
        self.centralWidget().setEnabled(True)
        self.statusBar().clearMessage()
        if isinstance(v, Exception):
            QMessageBox.warning(self, "KineLens", str(v))
        else:
            self.guard(lambda: self.cb(v))

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            event.ignore()
            self.statusBar().showMessage(self.tr2("A calculation is still running", "محاسبه هنوز در حال اجراست"), 4000)
            return
        if not self.isVisible():
            event.accept()
            return
        answer = self.ask_close()
        if answer == "discard":
            event.accept()
            return
        if answer == "save" and self.guard(self.save):
            event.accept()
            return
        event.ignore()

    def ask_close(self):
        box_ = QMessageBox(self)
        box_.setWindowTitle("KineLens")
        box_.setText(self.tr2("Are you sure you want to close?", "آیا مطمئن هستید که می‌خواهید برنامه را ببندید؟"))
        save = box_.addButton(self.tr2("Save project and close", "ذخیره پروژه و بستن"), QMessageBox.ButtonRole.AcceptRole)
        discard = box_.addButton(self.tr2("Close without saving", "بستن بدون ذخیره"), QMessageBox.ButtonRole.DestructiveRole)
        cancel = box_.addButton(self.tr2("Cancel", "انصراف"), QMessageBox.ButtonRole.RejectRole)
        box_.setDefaultButton(cancel)
        box_.setEscapeButton(cancel)
        box_.exec()
        return {save: "save", discard: "discard"}.get(box_.clickedButton(), "cancel")

    def present(self, r):
        self.result = r
        T = self.tr2
        for i, f in enumerate(r["fits"]):
            for j, text in enumerate(
                [kin.SCHEMES[i], f"{100 * f['weight']:.2f}", f"{f['rmse']:.4g}"]
            ):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.rank.setItem(i, j, cell)
                if j == 1 and f["weight"] > 0.8:
                    cell.setForeground(QColor("#7c5cff"))
        self.finding.setText(
            T("Ambiguous evidence", "تفکیک مدل‌ها قطعی نیست")
            if "ambiguous" in r["flags"]
            else T("Leading model   ", "مدل پیشتاز   ")
            + kin.SCHEMES[r["best"]["model"]]
        )
        guide = research.advice("", r, self.fa)
        if r["design"]:
            guide += "\n" + research.advice("next", r, self.fa)
        self.guide.setText(guide)
        f = r["best"]
        m = f["model"]
        body = []
        if "A-only" in r["flags"]:
            body.append(
                T(
                    "Only total loss rate is identifiable.",
                    "داده‌های A فقط نرخ کل مصرف را تعیین می‌کنند.",
                )
            )
        for key, (lo, mid, hi) in zip(
            ["k_loss (1/s)", "k₂ (1/s)" if m == 1 else "B fraction"],
            f["intervals"][:1] if "A-only" in r["flags"] else f["intervals"],
        ):
            body.append(f"{key}   {mid:.5g}\n95%   [{lo:.5g}, {hi:.5g}]")
        body.append("t½   %.4g s" % r["fingerprint"][1])
        body.append(
            T("Diagnostics", "بررسی داده")
            + "\n"
            + ("\n".join("• " + T(*FLAGS[k]) for k in r["flags"]) or "—")
        )
        body.append(
            T(
                "Model weights depend on priors and σ.",
                "وزن مدل به پیشین و خطای اندازه‌گیری بستگی دارد.",
            )
        )
        self.detail.setPlainText("\n\n".join(body))
        self.redraw()
        self.overview(r)

    def redraw(self, *args):
        if self.result is None:
            return
        r = self.result
        idx = self.spec.currentIndex()
        ax = self.axes(self.fig, idx == 6)
        if idx < 4:
            s = kin.SPECIES[idx]
            x = np.linspace(0, self.t[-1], 301)
            for i, f in enumerate(r["fits"]):
                ax.plot(
                    x if s in self.y else r["times"],
                    kin.predict(i, x, float(self.opts[0]), *f["params"])[s]
                    if s in self.y
                    else f["mean"][idx],
                    color=COL[i],
                    lw=2.3,
                    ls=["-", "--", ":"][i],
                    label=kin.SCHEMES[i],
                )
            if s in self.y:
                ax.scatter(
                    self.t, self.y[s], s=22, c=self.ink, label="Observed " + s, zorder=4
                )
            self.finish(
                ax,
                y="[" + s + "] (M)" + (" · posterior mean" if s not in self.y else ""),
            )
        elif idx == 4:
            for i, (s, v) in enumerate(zip(self.y, r["best"]["residuals"])):
                ax.plot(self.t, v, "o-", color=COL[i], label=s)
            for v in [-3, 3]:
                ax.axhline(v, color="#dc6755", ls="--")
            self.finish(ax, y="(Fit − observation) / σ")
        else:
            for j, row in enumerate(r["score"]):
                if idx == 6:
                    ax.plot(r["times"], [j] * len(row), row, color=COL[j], lw=2)
                else:
                    ax.plot(r["times"], row, label=kin.SPECIES[j], color=COL[j], lw=2)
            if idx == 6:
                ax.set_yticks(range(4), list(kin.SPECIES))
                ax.set_zlabel("Score", color=self.ink)
            self.finish(
                ax, y="Species" if idx == 6 else "Separation / cost", legend=idx != 6
            )

    def demo(self, only):
        self.t, self.y = kin.example(only)
        self.source = "Synthetic " + ("A" if only else "AB") + " · seed 42"
        for w, val in zip(self.inputs, ["1", "0.03", "1,1,2,2"]):
            w.setText(val)
        self.spec.setCurrentIndex(0 if only else 1)
        self.refresh(True)

    def paste_data(self):
        text, ok = QInputDialog.getMultiLineText(
            self,
            "KineLens",
            self.tr2(
                "Copy from Excel and paste. First row: t, A, B (I, C optional)",
                "از اکسل کپی و اینجا بچسبان. ردیف اول: t ,A ,B (ستون‌های I و C اختیاری)",
            ),
            "t\tA\tB\n",
        )
        if not ok:
            return
        rows = [re.split(r"[\t,; ]+", r.strip()) for r in text.splitlines() if r.strip()]
        if len(rows) < 4 or rows[0][0] != "t" or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError(
                self.tr2("Need a t header and 3+ full rows", "سطر عنوان با t و حداقل ۳ ردیف کامل لازم است")
            )
        v = np.array(rows[1:], float)
        t, y = v[:, 0], dict(zip(rows[0][1:], v[:, 1:].T))
        kin.validate(t, y, 1, 1)
        self.t, self.y, self.source = t, y, self.tr2("Pasted data", "داده چسبانده‌شده")
        self.stale()
        self.spec.setCurrentText(next(iter(y)))
        self.refresh(True)

    def import_file(self):
        f = self.path("Data (*.csv *.xlsx)")
        if not f:
            return
        key, t, y = files.read_table(f)
        if key != "t":
            raise ValueError("Header: t,A or t,A,B (optional I,C)")
        kin.validate(t, y, 1, 1)
        self.t, self.y, self.source = t, y, Path(f).name
        self.stale()
        self.spec.setCurrentText(next(iter(y)))
        self.refresh(True)

    def save(self):
        self.remember()
        f = self.path("KineLens (*.kine)", True)
        if f:
            files.write_project(
                f,
                dict(
                    schema=1,
                    title=self.title,
                    note=self.note,
                    edges=self.edges,
                    names=self.names,
                    fit_tables=[self.rx.rows(), self.fdata.state()],
                    compare_tables=[self.cmp_list, self.cmp[0].rows(), self.cmp[1].state()],
                    general=[self.srx.rows(), self.sstart.text(), self.stime.text()],
                    opts=self.opts,
                    grid=self.grid.currentText(),
                    t=self.t.tolist(),
                    y={s: v.tolist() for s, v in self.y.items()},
                    source=self.source,
                    sim=[w.text() for w in self.simopts],
                    extras=[
                        self.extra.currentIndex(),
                        self.evals.text(),
                        self.etext.toPlainText(),
                    ],
                    laboratory=[
                        self.mode.currentIndex(),
                        *[w.text() for w in self.lfields],
                    ],
                ),
            )
            return True
        return False

    def load(self):
        f = self.path("KineLens (*.kine)")
        if not f:
            return
        if Path(f).stat().st_size > 8e6:
            raise ValueError("File too large")
        d = json.loads(Path(f).read_text("utf8"))
        t = np.array(d["t"], float)
        y = {s: np.array(v, float) for s, v in d["y"].items()}
        if (
            d["schema"] != 1
            or len(d["edges"]) > 12
            or d["grid"] not in ["61", "121", "161"]
        ):
            raise ValueError("Invalid project")
        a, s, c = d["opts"]
        sim = d.get("sim", ["12", "1", "300", "42"])
        dur, a0, count, seed = sim
        lab.network(d["edges"], float(dur), float(a0), int(count), int(seed))
        kin.validate(t, y, float(a), float(s))
        if not all(isinstance(d[k], str) for k in ("title", "note", "source")):
            raise ValueError("Invalid metadata")
        for w, v in zip(self.simopts, sim):
            w.setText(str(v))
        self.notes.setPlainText(d["note"])
        self.project.setText(d["title"])
        self.edges = d["edges"]
        self.names = [str(n)[:40] for n in d.get("names", "AIBC")][:4]
        for w, n in zip(self.namew, self.names):
            w.setText(n)
        self.board.update()
        for w, v in zip((self.rx, self.fdata), d.get("fitting", [])):
            w.setPlainText(str(v))
        def fill(table, rows):
            table.table.setRowCount(0)
            for row in rows:
                table.add(*map(str, row))

        if "fit_tables" in d:
            rows, state = d["fit_tables"]
            fill(self.rx, rows)
            self.fdata.restore(state)
        if "compare_tables" in d:
            mechanisms, rows, state = d["compare_tables"]
            self.cmp_list[:] = [str(m) for m in mechanisms]
            fill(self.cmp[0], rows)
            self.cmp[1].restore(state)
        if "general" in d:
            rows, start, time = d["general"]
            self.srx.table.setRowCount(0)
            for row in rows:
                self.srx.add(*map(str, row))
            self.sstart.setText(str(start))
            self.stime.setText(str(time))
        self.scenario = None
        self.t, self.y, self.source = t, y, d["source"]
        self.board.start = None
        self.grid.setCurrentText(d["grid"])
        for w, v in zip(self.inputs, [a, s, c]):
            w.setText(str(v))
        if "extras" in d:
            idx, values, equations = d["extras"]
            self.extra.setCurrentIndex(idx)
            self.set_extra()
            self.evals.setText(values)
            self.etext.setPlainText(equations)
        if "laboratory" in d:
            idx, *values = d["laboratory"]
            self.mode.setCurrentIndex(idx)
            for w, v in zip(self.lfields, values):
                w.setText(v)
            self.guard(self.calculate)
        self.select(0)
        self.simulate()
        self.refresh(True)

    def export(self, kind):
        if not self.result:
            raise ValueError("Run analysis first")
        f = self.path(f"{kind} (*.{kind})", True)
        if not f:
            return
        cfg = self.config()
        r = self.result
        if kind == "py":
            Path(f).write_text(files.script(*cfg), "utf8")
            return
        report = (
            f"KineLens | {self.source}\nn = {len(self.t)} times | measured: {list(self.y)} | A0 = {cfg[2]} M | sigma = {cfg[3]} M\n"
            f"Cost A,B,I,C: {cfg[4]} | grid = {cfg[5]} | time in s\n"
            "Equal scheme priors, independent Gaussian noise, rates log-spaced from\n"
            "0.05/tmax to 50/tmax, branching fraction 0.01 to 0.99. ML curves fitted separately.\n"
            "Weights depend on the three schemes and priors. Check grid sensitivity.\n"
            "Design ranks between-model variance / (noise + within variance) / cost.\n"
            "A alone cannot identify downstream rates or branching.\n\n"
            + kin.summary(r)
        )
        if kind == "md":
            Path(f).write_text(
                "# "
                + self.title
                + "\n\n## Methods and results (draft)\n\n```\n"
                + report
                + "\n```\n\n## Hypothesis to test\n"
                + research.advice("", r, False)
                + "\n\n## Notes\n"
                + self.note
                + "\n\n",
                "utf8",
            )
        else:
            from matplotlib.backends.backend_pdf import PdfPages

            with PdfPages(f) as pdf:
                page = Figure(figsize=(8.27, 11.69))
                page.text(
                    0.075,
                    0.93,
                    "KineLens     /     Model comparison",
                    size=19,
                    color=COL[0],
                )
                page.text(
                    0.075,
                    0.86,
                    report,
                    va="top",
                    fontsize=9.4,
                    linespacing=1.5,
                    wrap=True,
                )
                page.text(0.075, 0.045, "KineLens", size=10)
                pdf.savefig(page)
                pdf.savefig(self.fig, bbox_inches="tight")

    def net_page(self):
        T = self.tr2
        self.board = Board(self)
        self.nfig, plot = self.plot()
        self.simopts = [field(x, 112) for x in ("12", "1", "300", "42")]
        hint = label(
            T(
                "Choose two nodes in order. Set rate to zero to remove a link.",
                "مبدأ و سپس مقصد را انتخاب کن. با نرخ صفر مسیر حذف می‌شود.",
            ),
            "sub",
        )
        hint.setWordWrap(True)
        self.mc = QCheckBox(T("Monte Carlo", "مونت‌کارلو"))
        self.mc.setChecked(True)
        settings = box(
            *[
                box(label(n, "sub"), w, vertical=True)
                for n, w in zip(
                    [
                        T("Time (s)", "زمان (ثانیه)"),
                        T("Initial A (M)", "غلظت اولیه A"),
                        T("Particles", "تعداد ذرات"),
                        T("Seed", "بذر تصادفی"),
                    ],
                    self.simopts,
                )
            ],
            self.mc,
            None,
            self.btn(T("Run", "اجرا"), self.simulate, "go"),
            name="card",
            pad=12,
        )
        self.netmsg = label("", "sub")
        self.presets = combo(
            [
                T(n, p)
                for n, p in zip(
                    NETWORKS,
                    [
                        "مستقیم   ‎A → B",
                        "متوالی   ‎A → I → B",
                        "موازی   ‎A → B, C",
                        "برگشت‌پذیر   ‎A ⇌ B",
                        "چرخه‌ای   ‎A → I → B → A",
                    ],
                )
            ]
        )
        self.presets.setMinimumWidth(255)
        self.presets.setCurrentIndex(
            next((i for i, v in enumerate(NETWORKS.values()) if v == self.edges), -1)
        )
        self.presets.setPlaceholderText(T("Example networks", "نمونه‌های واکنش"))
        self.presets.activated.connect(lambda i: self.guard(lambda: self.preset(i)))
        left = box(
            label(T("Reaction scheme", "انتخاب مسیر واکنش"), "h"),
            self.presets,
            hint,
            label(T("Molecule names", "اسم مولکول‌ها"), "sub"),
            box(*self.name_fields()),
            (self.board, 1),
            self.btn(T("Keep as reference", "ثبت برای مقایسه"), self.pin),
            self.btn(T("Clear links", "حذف همه مسیرها"), self.clear_links),
            vertical=True,
            name="card",
            pad=14,
        )
        self.simulate()
        classic = box(
            settings,
            (box((left, 1), (plot, 2)), 1),
            box(
                self.netmsg,
                None,
                self.btn("CSV", self.net_csv),
                self.btn("SVG", lambda: self.export_plot(self.nfig)),
            ),
            vertical=True,
        )
        tabs = QTabWidget()
        tabs.addTab(self.general_page(), T("All reaction types", "همه نوع واکنش"))
        tabs.addTab(classic, T("A/I/B/C board", "نمای گرافیکی A/I/B/C"))
        return tabs

    def name_fields(self):
        fields = [field(n, 0) for n in self.names]

        def rename(j, text):
            self.names[j] = text.strip()[:40] or "AIBC"[j]
            self.board.update()
            self.guard(self.simulate)

        for j, w in enumerate(fields):
            w.setToolTip("AIBC"[j])
            w.textEdited.connect(lambda text, j=j: rename(j, text))
        self.namew = fields
        return fields

    def preset(self, i):
        self.edges = [list(e) for e in list(NETWORKS.values())[i]]
        self.board.start = None
        self.board.update()
        self.simulate()

    def clear_links(self):
        self.edges = []
        self.board.start = None
        self.board.update()
        self.simulate()

    def pin(self):
        self.simulate()
        self.scenario = self.sim[:2]
        self.simulate()

    def net_csv(self):
        self.simulate()
        f = self.path("CSV (*.csv)", True)
        if f:
            files.save_table(f, self.sim[0], {f"{n} [{k}]" if n != k else k: v for n, k, v in zip(self.names, "AIBC", self.sim[1].T)})

    def simulate(self):
        d, a, n, s = [w.text() for w in self.simopts]
        self.sim = t, y, mc = lab.network(
            self.edges, float(d), float(a), int(n), int(s)
        )
        ax = self.axes(self.nfig)
        for j, key in enumerate("AIBC"):
            ax.plot(t, y[:, j], color=COL[j], lw=2.3, label=self.names[j].replace("$", "\\$").lstrip("_"))
            if self.mc.isChecked():
                ax.step(t, mc[:, j], color=COL[j], alpha=0.5, lw=1)
            if self.scenario:
                ax.plot(
                    self.scenario[0],
                    self.scenario[1][:, j],
                    color=COL[j],
                    ls="--",
                    alpha=0.5,
                )
        self.presets.setCurrentIndex(
            next((i for i, v in enumerate(NETWORKS.values()) if v == self.edges), -1)
        )
        self.presets.setPlaceholderText(self.tr2("Custom network", "شبکه دلخواه"))
        self.netmsg.setText(
            "max |Σc − A₀| = %.2g M" % max(abs(y.sum(axis=1) - float(a)))
            + ("   ·   dashed = reference" if self.scenario else "")
        )
        self.finish(ax)

    def lab_page(self):
        T = self.tr2
        self.lfig, plot = self.plot()
        self.mode = combo(
            [
                T("Equilibrium", "تعادل شیمیایی"),
                T("Nernst potential", "پتانسیل نرنست"),
                "UV–Vis",
                T("Langmuir kinetics", "سینتیک لانگمویر"),
                "Arrhenius",
            ]
        )
        self.lnames = [label("") for _ in range(3)]
        self.lfields = [field("") for _ in range(3)]
        self.lread = label("", "h")
        self.lhint = label("", "sub")
        self.lhint.setWordWrap(True)
        self.uvbtn = self.btn(T("Fit c,Abs file", "برازش فایل c,Abs"), self.fit_uv)
        self.mode.currentIndexChanged.connect(lambda _: self.guard(self.choose_lab))
        self.choose_lab()
        return box(
            box(
                self.mode,
                None,
                self.btn(T("Compounds", "ترکیبات"), self.compounds),
                self.uvbtn,
                self.btn("SVG", lambda: self.export_plot(self.lfig)),
            ),
            box(
                *[box(a, b) for a, b in zip(self.lnames, self.lfields)],
                None,
                self.btn(T("Calculate", "محاسبه"), self.calculate, "go"),
                name="card",
                pad=12,
            ),
            self.lhint,
            (plot, 1),
            self.lread,
            vertical=True,
        )

    def compounds(self):
        d = QDialog(self)
        d.resize(420, 510)
        d.setWindowTitle(self.tr2("Compound library", "فهرست ترکیبات"))
        layout = QVBoxLayout(d)
        query = field("", 0)
        query.setPlaceholderText(self.tr2("Filter formula", "جست‌وجوی فرمول"))
        table = QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(["Formula", "≈ g/mol", "Charge"])
        table.setLayoutDirection(LTR)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        def search(key):
            rows = [
                (s, m, q)
                for s, (m, q) in sorted(COMPOUNDS.items())
                if key.lower() in s.lower()
            ]
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    table.setItem(i, j, QTableWidgetItem(str(v)))

        query.textChanged.connect(search)
        search("")
        layout.addWidget(query)
        layout.addWidget(table)
        d.exec()

    def ai_settings(self):
        d = QDialog(self)
        d.setWindowTitle("KineAI")
        d.setMinimumWidth(520)
        form = QFormLayout(d)
        fields = [
            field(os.getenv("KINELENS_" + key, ""), 0)
            for key in ["URL", "MODEL", "KEY"]
        ]
        fields[0].setPlaceholderText("https://…/v1/chat/completions")
        fields[2].setEchoMode(QLineEdit.EchoMode.Password)
        for key, w in zip(["URL", "Model", "API key"], fields):
            form.addRow(key, w)
        form.addRow(
            label(
                self.tr2(
                    "Session only. Clear key before switching provider.",
                    "فقط برای این نشست. هنگام تغییر سرویس کلید را پاک کن.",
                ),
                "sub",
            )
        )
        fields[0].textEdited.connect(lambda _: fields[2].clear())
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(d.accept)
        buttons.rejected.connect(d.reject)
        form.addRow(buttons)
        if d.exec():
            for key, w in zip(["URL", "MODEL", "KEY"], fields):
                os.environ["KINELENS_" + key] = w.text().strip()

    def choose_lab(self, *args):
        m = self.mode.currentIndex()
        self.uvbtn.setVisible(m == 2)
        names, vals, hint = [
            (
                ["ΔH° kJ/mol", "ΔS° J/mol/K", "T (K)"],
                [-25, -60, 298.15],
                "ΔG° = ΔH° − TΔS°     ·     ln K° = −ΔG° / RT    ·    constant ΔH° and ΔS°",
            ),
            (
                ["E° (V)", "n", "T (K)"],
                [0.34, 2, 298.15],
                "E = E° − RT ln Q / nF    ·    dimensionless activity quotient",
            ),
            (
                ["ε (M⁻¹ cm⁻¹)", "l (cm)", "c max (M)"],
                [1250, 1, 0.001],
                "A = εlc    ·    calibration file columns c,Abs    ·    fixed wavelength",
            ),
            (
                ["K (M⁻¹)", "r max (M/s)", "c max (M)"],
                [15, 0.001, 0.5],
                "r = r_max Kc / (1 + Kc)    ·    single equilibrated adsorption site type",
            ),
            (
                ["A (s⁻¹)", "Ea (kJ/mol)", "T (K)"],
                [1e9, 55, 298.15],
                "k = A exp(−Ea / RT)    ·    first-order model",
            ),
        ][m]
        for a, b, n, v in zip(self.lnames, self.lfields, names, vals):
            a.setText(n)
            b.setText(str(v))
        self.lhint.setText(hint)
        self.calculate()

    def calculate(self):
        x, y, u, v, s = lab.experiment(
            self.mode.currentIndex(), [float(w.text()) for w in self.lfields]
        )
        ax = self.axes(self.lfig)
        ax.plot(x, y, color=COL[0], lw=2.4)
        self.finish(ax, u, v, False)
        self.lread.setText(s)

    def fit_uv(self):
        f = self.path("Data (*.csv *.xlsx)")
        if not f:
            return
        name, c, y = files.read_table(f)
        if name != "c" or "Abs" not in y:
            raise ValueError("c,Abs")
        eps, b, v = lab.uv_fit(c, y["Abs"], float(self.lfields[1].text()))
        ax = self.axes(self.lfig)
        ax.scatter(c, y["Abs"], color=COL[1])
        ax.plot(c, v, color=COL[0])
        self.finish(ax, "c (M)", "Absorbance", False)
        self.lread.setText(f"ε = {eps:.5g} M⁻¹ cm⁻¹    intercept = {b:.5g}")

    def advanced(self):
        T = self.tr2
        self.extra = combo(
            [
                T("Network discovery", "جست‌وجوی مکانیسم"),
                T("Mass action", "واکنش دلخواه"),
                T("Binding equilibrium", "تعادل اتصال"),
                T("Competitive adsorption", "جذب رقابتی"),
                "Butler–Volmer",
                "CV · surface",
                "UV–Vis · 2 peaks",
            ]
        )
        self.efig, chart = self.plot()
        self.etext = QTextEdit()
        self.etext.setLayoutDirection(LTR)
        self.etext.setMaximumHeight(100)
        self.evals = field("", 0)
        self.elabel = label("", "sub")
        self.elabel.setWordWrap(True)
        self.eres = QTextEdit()
        self.eres.setReadOnly(True)
        self.eres.setLayoutDirection(LTR)
        self.extra.currentIndexChanged.connect(self.set_extra)
        self.set_extra()
        side = box(
            self.elabel,
            self.etext,
            self.evals,
            self.btn(T("Calculate", "محاسبه"), self.run_extra, "go"),
            (self.eres, 1),
            vertical=True,
            name="card",
            pad=14,
        )
        return box(
            box(
                self.extra,
                None,
                self.btn("CSV", self.extra_csv),
                self.btn("SVG", lambda: self.export_plot(self.efig)),
            ),
            (box((side, 2), (chart, 3)), 1),
            vertical=True,
        )

    def set_extra(self, *_):
        i = self.extra.currentIndex()
        self.efig.clear()
        self.efig.canvas.draw_idle()
        self.eres.clear()
        self.ecsv = None
        self.etext.setVisible(i == 1)
        self.evals.setVisible(i != 0)
        self.etext.setPlainText("A + B -> C ; 0.8\nC -> D ; 0.2")
        self.evals.setText(
            [
                "",
                "A=1, B=0.8 | 12",
                "1,0.5,5",
                "1,2,0.3,1",
                "0.12,0.001,0.5,298",
                "0.25,0.1,298,1e-9",
                "0.7,0.4,0.01,1",
            ][i]
        )
        self.elabel.setText(
            [
                self.tr2(
                    "Current data • up to 300 times. Compare directed networks by BIC.",
                    "داده‌های صفحه مقایسه، حداکثر ۳۰۰ زمان. ΔBIC کمتر بهتر است. رتبه ناقص یعنی پارامترها مستقل تعیین نمی‌شوند.",
                ),
                self.tr2(
                    "Reaction ; rate (any molecule names, spaces around +). Below: name=concentration | seconds",
                    "هر خط: واکنش ; ثابت سرعت. اسم مولکول دلخواه است (دو طرف + فاصله بگذار). پایین: اسم=غلظت | زمان",
                ),
                "A max (M), B total (M), K (1/M)",
                "A max (M), Ka (1/M), Kb[B], r max (M/s)",
                "η max (V), j₀ (A/m²), α, T (K)",
                "E max (V), scan (V/s), T (K), ΓA (mol)",
                "ε₁c₁, ε₂c₂, baseline, path (cm)",
            ][i]
        )

    def run_extra(self):
        i = self.extra.currentIndex()
        if not i:
            t, y, a, s, *_ = self.config()
            kin.validate(t, y, a, s)
            self.dispatch(lambda: studio.discovery(t, y, a, s), self.present_extra)
        elif i == 1:
            v, d = self.evals.text().split("|")
            src = self.etext.toPlainText()
            self.dispatch(
                lambda: studio.mass(src, studio.initial(v), float(d)), self.present_extra
            )
        else:
            v = [float(x) for x in self.evals.text().split(",")]
            if len(v) != (3 if i == 2 else 4):
                raise ValueError(self.elabel.text())
            self.present_extra(studio.models(i, v + [1.0] if i == 2 else v))

    def present_extra(self, result):
        x, y, msg = result
        i = self.extra.currentIndex()
        self.eres.setPlainText(msg)
        ax = self.axes(self.efig)
        for k, v in y.items():
            ax.plot(x, v, label=k, lw=2)
        u, v = [
            ("t (s)", "M"),
            ("t (s)", "M"),
            ("A total (M)", "M"),
            ("A (M)", "M/s"),
            ("η (V)", "A/m²"),
            ("E − E° (V)", "A"),
            ("nm", "Abs"),
        ][i]
        self.ecsv = x, y, u
        self.finish(ax, u, v)

    def extra_csv(self):
        if self.ecsv:
            f = self.path("CSV (*.csv)", True)
            if f:
                files.save_table(f, *self.ecsv)
        else:
            raise ValueError("Calculate first")

    def digi_page(self):
        T = self.tr2
        self.dfig, plot = self.plot()
        self.dpts = []
        self.img = None
        self.dfig.canvas.mpl_connect("button_press_event", self.clicked)
        self.dmsg = label("", "sub")
        self.logx = QCheckBox("log X")
        self.logy = QCheckBox("log Y")
        self.bounds = [field(x, 70) for x in [0, 10, 0, 1]]
        self.draw_img()
        return box(
            box(
                self.btn(T("Open image", "ورود تصویر"), self.open_img, "go"),
                *[
                    box(label(s), w)
                    for s, w in zip(["x₀", "x₁", "y₀", "y₁"], self.bounds)
                ],
                None,
                self.logx,
                self.logy,
                self.btn(T("Undo", "بازگشت"), self.undo),
                self.btn("CSV", self.save_img),
            ),
            self.dmsg,
            (plot, 1),
            vertical=True,
        )

    def open_img(self):
        f = self.path("Image (*.png *.jpg *.jpeg)")
        if not f:
            return
        from PIL import Image

        with Image.open(f) as im:
            if im.width * im.height > 20000000:
                raise ValueError("20 MP limit")
            self.img = np.asarray(im.convert("RGB"))
        self.dpts = []
        self.draw_img()

    def clicked(self, e):
        if (
            self.img is not None
            and e.inaxes
            and e.button == 1
            and not self.dfig.canvas.toolbar.mode
        ):
            self.dpts.append((e.xdata, e.ydata))
            self.draw_img()

    def draw_img(self):
        ax = self.dfig.subplots() if not self.dfig.axes else self.dfig.axes[0]
        ax.clear()
        ax.axis("off")
        if self.img is not None:
            ax.imshow(self.img)
        if self.dpts:
            ax.scatter(*zip(*self.dpts), c="#fa6832", marker="+", s=80)
        self.dmsg.setText(
            self.tr2(
                "Click bottom-left, top-right, then data points. Count = ",
                "محور بدون چرخش. اول گوشه پایین چپ، بعد بالا راست و سپس نقاط داده را انتخاب کن. تعداد نقاط ",
            )
            + str(max(0, len(self.dpts) - 2))
        )
        self.dfig.canvas.draw_idle()

    def undo(self):
        if self.dpts:
            self.dpts.pop()
            self.draw_img()

    def save_img(self):
        if len(self.dpts) < 3:
            raise ValueError("Pick at least 3 points")
        x, X, y, Y = [float(w.text()) for w in self.bounds]
        p = np.array(self.dpts)
        if np.any(p[0] == p[1]) or X == x or Y == y:
            raise ValueError("Degenerate axes")
        r = (p[2:] - p[0]) / (p[1] - p[0])
        v = r.copy()
        for j, (lo, hi, log) in enumerate([(x, X, self.logx), (y, Y, self.logy)]):
            if log.isChecked() and min(lo, hi) <= 0:
                raise ValueError("Log axis requires positive bounds")
            v[:, j] = (
                lo * (hi / lo) ** r[:, j]
                if log.isChecked()
                else lo + (hi - lo) * r[:, j]
            )
        f = self.path("CSV (*.csv)", True)
        if f:
            files.save_table(f, v[:, 0], {"y": v[:, 1]}, "x")

    def ai_page(self):
        T = self.tr2
        self.prompt = field("", 0)
        self.prompt.setPlaceholderText(T("Ask and press Enter", "بنویس و Enter بزن"))
        self.prompt.returnPressed.connect(lambda: self.guard(self.send_chat))
        self.reply = QTextEdit()
        self.reply.setReadOnly(True)
        for m in self.history:
            self.reply.append(m["content"])
        return box(
            box(
                label("KineAI", "header"),
                None,
                self.btn(T("Model settings", "تنظیمات مدل"), self.ai_settings),
                self.btn(T("Read PDF", "خواندن PDF"), self.read_pdf),
                self.btn("Crossref ↗", lambda: self.online(False)),
                self.btn(T("Add to notes", "افزودن به دفترچه"), self.add_note),
            ),
            (self.reply, 1),
            box((self.prompt, 1), self.btn(T("Send", "ارسال"), self.send_chat, "go")),
            vertical=True,
            name="card",
            pad=18,
        )

    def local_ai(self):
        text = self.prompt.text().strip().lower()
        if "مونت" in text or "simulate" in text or "شبیه" in text:
            self.select(1)
            self.mc.setChecked(True)
            self.simulate()
            return
        if "باقیمانده" in text or "residual" in text:
            self.select(0)
            self.spec.setCurrentIndex(4)
            return
        if self.result is None:
            raise ValueError("Run analysis first")
        self.reply.setPlainText(
            research.advice(self.prompt.text(), self.result, self.fa)
            + "\n\n"
            + kin.summary(self.result)
        )

    def add_note(self):
        self.notes.setPlainText(
            self.notes.toPlainText() + "\n" + self.reply.toPlainText()
        )
        self.select(6)

    def online(self, ai):
        s = self.prompt.text().strip()
        if not s:
            return
        provider = (
            os.getenv("KINELENS_URL", "Set KINELENS_URL and KINELENS_MODEL")
            if ai
            else "api.crossref.org"
        )
        if (
            QMessageBox.question(
                self, self.tr2("Send text?", "ارسال متن؟"), provider + "\n" + s
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.dispatch(
                lambda: research.ask(s) if ai else research.papers(s),
                self.reply.setPlainText,
            )

    def read_pdf(self):
        f = self.path("PDF (*.pdf)")
        if f:
            self.dispatch(lambda: research.extract(f), self.reply.setPlainText)
