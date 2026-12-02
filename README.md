# Sirte Reservoir Atlas

Integrated reservoir-engineering, petrophysics, and production-intelligence
workspace built with Streamlit.

## Interface

The visual system lives in two places:

- `assets/theme.css` — application shell, brand hero, KPI cards, tabs, forms,
  plot surfaces, and responsive rules.
- `ui_theme.py` — reusable Python components (`render_hero`, `section_header`,
  `metric_card`, `empty_state`, `plotly_chart`, …) plus the shared Plotly
  template, so every chart inherits the same palette and typography.

Streamlit's own palette is set in `.streamlit/config.toml`; keep it aligned with
the CSS custom properties at the top of `assets/theme.css`.

## Workspaces

| # | Workspace | Purpose |
|---|-----------|---------|
| 01 | Data QC | Production surveillance, shut-in detection, rate-ratio outliers |
| 02 | Petrophysics | Log interpretation, net pay, crossplots, ML electrofacies |
| 03 | Decline Curve | Arps history matching and economic EUR forecast |
| 04 | Monte Carlo | Probabilistic OOIP (P90/P50/P10) |
| 05 | PVT Studio | Standing black-oil and gas correlations |
| 06 | RelPerm | Corey curves and ECLIPSE SWOF export |
| 07 | RE Toolkit | Eleven inflow, material-balance and fluid calculators |

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

`petrolib`, `lasio`, and `scikit-learn` are only required for the petrophysics
workspace; the rest of the application runs without them.

## Language, appearance and guidance

The header of the sidebar carries three controls:

| Control | What it does |
|---|---|
| Language | Switches every label, alert and chart title between English and Arabic, and flips the layout to right-to-left with Cairo typography. |
| Appearance | Repaints the interface and all charts in night or day mode. |
| Hover help | Adds a short explanation card under the pointer for each input, action and export. |

All copy lives in `i18n.py` as `{"key": ("English", "العربية")}` pairs, together
with the short explanations used by the hover help. `app.py` reads them through
the local `tr()` alias, so adding a language or editing a sentence never touches
the analysis code.

### How the rich panels are drawn

The hero, section headings, KPI cards, empty states and footer are complete HTML
fragments (gradients, chips, icon slots). They are written with
`ui_theme.html_block()`, which calls `st.html()`, never `st.markdown(...,
unsafe_allow_html=True)`. That distinction matters: Streamlit parses a Markdown
body *before* injecting it, and any line inside a multi-line HTML fragment that
is indented by four spaces or more is read as a Markdown code block — which is
how raw `<svg>`/`<div/>` text ended up rendered inside a grey box.

`st.html()` also sanitises the fragment, and its DOMPurify profile allows HTML
but not SVG, so inline icons are dropped (and can leave an empty `<svg>`
placeholder). Icons are therefore painted with CSS masks (`.sr-icon-*` in
`assets/theme.css`, coloured with `currentColor`) and no fragment carries
`<svg>` markup.

### Rebuilding the single-file edition

```bash
python tools/build_single_file.py   # regenerates single_file/app.py
```

The script embeds `assets/theme.css`, `i18n.py` and `ui_theme.py` into
`single_file/app.py`; run it after any change to those files so the copy-paste
version stays identical to the multi-file app.
