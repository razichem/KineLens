import csv, json, re, shutil
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants


def read_table(path):
    path = Path(path)
    if path.stat().st_size > 8_000_000:
        raise ValueError("8 MB limit")
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        from zipfile import ZipFile

        with ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > 40_000_000:
                raise ValueError("Large workbook")
        book = load_workbook(path, data_only=True, read_only=True)
        try:
            sheet = book.active
            if (sheet.max_column or 0) > 12 or (sheet.max_row or 0) > 5001:
                raise ValueError("Large sheet")
            rows = [r for r in sheet.values if any(c is not None for c in r)]
        finally:
            book.close()
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f) if r]
    if not 4 <= len(rows) <= 5001:
        raise ValueError("3–5000 data rows")
    keys = [str(k).strip() for k in rows[0]]
    if len(set(keys)) != len(keys) or len(keys) < 2:
        raise ValueError("Duplicate or missing column")
    v = np.asarray(rows[1:], float)
    if v.shape[1] != len(keys) or not np.isfinite(v).all():
        raise ValueError("Check columns")
    return keys[0], v[:, 0], dict(zip(keys[1:], v[:, 1:].T))


def save_table(path, t, y, axis="t"):
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow([axis, *y])
        out.writerows(zip(t, *y.values()))


def write_project(path, project):
    import tempfile, os

    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=path.parent, delete=False
    ) as f:
        json.dump(project, f, ensure_ascii=False, allow_nan=False, indent=2)
    os.replace(f.name, path)


def script(t, y, a0, sigma, costs, grid):
    return f"""# Run from the KineLens directory or with it on PYTHONPATH.
from kinelens.inference import analyze, summary
t = {t.tolist()!r}
data = { {s: v.tolist() for s, v in y.items()}!r}
result = analyze(t, data, a0={a0!r}, sigma={sigma!r}, costs={list(costs)!r}, grid={grid})
print(summary(result))
"""
