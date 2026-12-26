"""Language switch. Every translated pair is recorded so the window can be re-labelled
in place, which keeps all data, tables and plots."""
from PySide6.QtWidgets import (
    QAbstractButton, QComboBox, QLabel, QLineEdit, QTabWidget, QTableWidget, QTextEdit, QWidget,
)
from PySide6.QtGui import QAction

FA = True
TO_EN, TO_FA = {}, {}


def record(fa, en):
    if isinstance(fa, str):
        if fa != en:
            TO_EN[fa], TO_FA[en] = en, fa
    elif isinstance(fa, (list, tuple)):
        for a, b in zip(fa, en):
            record(a, b)


def t(fa, en):
    record(fa, en)
    return fa if FA else en


def translate(window):
    table = TO_FA if FA else TO_EN
    tr = lambda s: table.get(s, s)
    for w in [window, *window.findChildren(QWidget)]:
        if isinstance(w, (QLabel, QAbstractButton)):
            w.setText(tr(w.text()))
        if isinstance(w, (QLineEdit, QTextEdit)):
            w.setPlaceholderText(tr(w.placeholderText()))
        if w.toolTip():
            w.setToolTip(tr(w.toolTip()))
        if isinstance(w, QComboBox):
            for i in range(w.count()):
                w.setItemText(i, tr(w.itemText(i)))
        if isinstance(w, QTabWidget):
            for i in range(w.count()):
                w.setTabText(i, tr(w.tabText(i)))
        if isinstance(w, QTableWidget):
            for c in range(w.columnCount()):
                head = w.horizontalHeaderItem(c)
                if head:
                    head.setText(tr(head.text()))
    for action in window.findChildren(QAction):
        action.setText(tr(action.text()))
