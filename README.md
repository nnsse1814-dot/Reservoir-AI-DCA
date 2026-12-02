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
