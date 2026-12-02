"""Assemble the copy-paste single-file edition from app.py, i18n.py and ui_theme.py.

Usage:  python tools/build_single_file.py
Writes: single_file/app.py
"""
from __future__ import annotations

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "single_file" / "app.py"


def strip_module_head(text: str) -> str:
    """Drop the module docstring and every ``import`` statement at the top."""
    tree = ast.parse(text)
    lines = text.splitlines()
    drop: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom) or (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            drop.update(range(node.lineno - 1, node.end_lineno))
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def main() -> None:
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    i18n = (ROOT / "i18n.py").read_text(encoding="utf-8")
    ui = (ROOT / "ui_theme.py").read_text(encoding="utf-8")
    css = (ROOT / "assets" / "theme.css").read_text(encoding="utf-8").rstrip()

    assert '"""' not in css, "theme.css must not contain triple quotes"

    # The application imports the two helper modules; inside one file that is not needed.
    app_body = re.sub(
        r"from i18n import LANGUAGES, is_rtl, t\nfrom ui_theme import \([^)]*\)\n",
        "",
        app,
        count=1,
    )
    assert "from i18n import" not in app_body and "from ui_theme import" not in app_body

    # ui_theme reads assets/theme.css at run time; embed the stylesheet instead.
    ui_body = strip_module_head(ui)
    ui_body = ui_body.replace(
        '    css_path = APP_ROOT / "assets" / "theme.css"\n'
        '    base_css = _sanitize_style(css_path.read_text(encoding="utf-8"))\n',
        "    base_css = _sanitize_style(THEME_CSS)\n",
    )
    assert "css_path.read_text" not in ui_body
    assert "API_ROOT" not in ui_body

    i18n_body = strip_module_head(i18n)
    app_body = strip_module_head(app_body)

    banner = '''"""
Sirte Reservoir Atlas — single-file edition.
Copy this whole file, save it as app.py, and run:  streamlit run app.py
Interface, theme, translations and hover help are all embedded below.
"""

import base64
import re
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import curve_fit
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.io as pio

APP_ROOT = Path(__file__).resolve().parent
'''

    parts = [
        banner,
        "\nTHEME_CSS = r\"\"\"" + css + "\"\"\"\n",
        "\n# ============================================================\n"
        "# LABELS AND HOVER HELP  (التسميات وشرح التلميحات)\n"
        "# ============================================================\n" + i18n_body,
        "\n# ============================================================\n"
        "# UI COMPONENTS  (مكوّنات الواجهة)\n"
        "# ============================================================\n" + ui_body,
        "\n# ============================================================\n"
        "# APPLICATION  (التطبيق)\n"
        "# ============================================================\n" + app_body,
    ]
    out = "\n".join(parts).rstrip() + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(out, encoding="utf-8")
    compile(out, str(OUT), "exec")
    print(f"wrote {OUT.relative_to(ROOT)}  ({len(out):,} chars, {out.count(chr(10)):,} lines)")


if __name__ == "__main__":
    main()
