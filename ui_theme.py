"""Visual theme and reusable UI components for the Sirte Reservoir Atlas."""

from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from i18n import doc_attr, is_rtl, t


APP_ROOT = Path(__file__).resolve().parent
THEME_SLOT = "sr-theme-style"


def _sanitize_style(css: str) -> str:
    """Drop characters that would close the style element early."""
    return css.replace("</style", "<\\/style")


def html_block(body: str) -> None:
    """Render a complete HTML fragment without sending it through Markdown.

    ``st.markdown`` parses its body as Markdown first. Streamlit dedents the
    text, so any wrapped line that is indented by four spaces or more becomes a
    Markdown code block: the browser then shows the markup as grey text with
    literal ``<svg>`` tags. ``st.html`` sanitises and injects the same fragment
    as real HTML, so every component below uses it instead.
    """
    st.html(body)


def load_theme(theme: str = "dark") -> None:
    """Inject the stylesheet for the selected appearance."""
    theme = "light" if theme == "light" else "dark"
    css_path = APP_ROOT / "assets" / "theme.css"
    base_css = _sanitize_style(css_path.read_text(encoding="utf-8"))
    st.html(f'<style id="{THEME_SLOT}">{base_css}</style>')
    st.html(
        f'<div class="sr-theme-scope" data-theme="{theme}"></div>'
        + SCOPE_SCRIPT.replace("__THEME__", theme),
        unsafe_allow_javascript=True,
    )


def doc_kwargs(text: str | None) -> dict:
    """Return widget keyword arguments that attach a hover explanation."""
    return {"help": text} if text else {}


def add_help(target, text: str) -> None:
    """Attach a hover explanation card to an already rendered widget."""
    if not text:
        return
    try:
        html_block(f'<span class="sr-help-anchor" data-doc="{doc_attr(text, "en")}"></span>')
    except Exception:
        pass


def render_help_hint(lang: str = "en") -> None:
    """Show a hint telling new users that hovering reveals explanations."""
    html_block(
        f"""
        <div class="sr-hint">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
                 stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <circle cx="12" cy="12" r="9"></circle>
                <path d="M12 17h.01M9.8 9a2.2 2.2 0 1 1 3.2 2c-.7.4-1 1-1 1.8"></path>
            </svg>
            <span>{escape(t("ui.help_hint", lang))}</span>
        </div>
        """,
    )


def set_document_state(lang: str, theme: str) -> None:
    """Set page direction, language and appearance on the document root."""
    theme = "light" if theme == "light" else "dark"
    direction = "rtl" if is_rtl(lang) else "ltr"
    st.html(
        "<script>"
        "(function(){"
        "var d=document.documentElement,"
        f"t='{theme}',l='{escape(lang)}',r='{direction}';"
        "d.setAttribute('data-sr-theme',t);"
        "d.setAttribute('data-sr-lang',l);"
        "d.setAttribute('lang',l);"
        "d.setAttribute('dir',r);"
        "})();"
        "</script>",
        unsafe_allow_javascript=True,
    )
    st.html(HOVER_HELP_SCRIPT, unsafe_allow_javascript=True)



SCOPE_SCRIPT = """
<script>
(function(){
  // Walk out of the markdown element's sandbox and brand the document root.
  var d = document;
  try {
    var w = window;
    while (w && w !== w.parent && !w.document.documentElement.hasAttribute('data-sr-app')) {
      w = w.parent;
    }
    if (w && w.document) { d = w.document; }
  } catch (e) {}
  var html = d.documentElement;
  html.setAttribute('data-sr-app', '1');
  html.setAttribute('data-sr-theme', '__THEME__');
})();
</script>
"""


def _logo_markup(logo_b64: str, css_class: str, size: int) -> str:
    if logo_b64:
        return (
            f'<img src="data:image/png;base64,{logo_b64}" '
            f'width="{size}" height="{size}" alt="Sirte Oil Company">'
        )
    return '<span class="sr-logo-fallback" aria-hidden="true">◆</span>'


HOVER_HELP_SCRIPT = """
<script>
(function(){
  // Reach the real app document: st.html is inserted inside a sandbox iframe.
  let doc = document;
  try {
    let w = window;
    while (w && w !== w.parent) {
      try {
        const candidate = w.parent.document;
        if (candidate && candidate.querySelector('[data-testid="stAppViewContainer"]')) {
          doc = candidate;
          break;
        }
      } catch (e) {}
      w = w.parent;
    }
  } catch (e) {}

  const root = doc.documentElement;
  if (root.dataset.srHelpBound === "1") { return; }
  root.dataset.srHelpBound = "1";

  const card = doc.createElement("div");
  card.className = "sr-tip";
  card.setAttribute("role", "tooltip");
  doc.body.appendChild(card);

  let current = null;
  let timer = null;

  function hide(){
    card.classList.remove("sr-tip-on");
    current = null;
    clearTimeout(timer);
  }

  function show(el){
    const text = el.getAttribute("data-doc");
    if (!text) { return; }
    card.textContent = text;
    card.classList.add("sr-tip-on");
    const r = el.getBoundingClientRect();
    const gap = 10;
    const vw = (doc.defaultView || window).innerWidth;
    const vh = (doc.defaultView || window).innerHeight;
    const cw = card.offsetWidth;
    const ch = card.offsetHeight;
    let left = r.left + r.width / 2 - cw / 2;
    left = Math.max(12, Math.min(left, vw - cw - 12));
    let top = r.top - ch - gap;
    if (top < 12) { top = r.bottom + gap; }
    if (top + ch > vh - 12) { top = Math.max(12, r.top - ch - gap); }
    card.style.left = left + "px";
    card.style.top = top + "px";
    card.dataset.side = (top < r.top) ? "above" : "below";
  }

  doc.addEventListener("mouseover", function(ev){
    const el = ev.target.closest ? ev.target.closest("[data-doc]") : null;
    if (!el || el === current) { return; }
    current = el;
    clearTimeout(timer);
    timer = setTimeout(function(){ show(el); }, 220);
  }, true);

  doc.addEventListener("mouseout", function(ev){
    const el = ev.target.closest ? ev.target.closest("[data-doc]") : null;
    if (el && el === current) { hide(); }
  }, true);

  doc.addEventListener("scroll", hide, true);
  (doc.defaultView || window).addEventListener("resize", hide);
})();
</script>
"""


def render_hero(logo_b64: str, report_tag: str, lang: str = "en") -> None:
    """Render the branded application header."""
    project = escape(report_tag or t("app.project_data", lang))
    html_block(
        f"""
        <section class="sr-hero">
            <div class="sr-hero-main">
                <div class="sr-brand-lockup">
                    <div class="sr-logo-frame">{_logo_markup(logo_b64, "hero", 53)}</div>
                    <div>
                        <div class="sr-eyebrow"><span class="sr-status-dot"></span>{escape(t("app.brand", lang))}</div>
                        <h1>{escape(t("app.headline_1", lang))} <span>{escape(t("app.headline_2", lang))}</span></h1>
                        <p class="sr-hero-subtitle">{escape(t("app.subtitle", lang))}</p>
                    </div>
                </div>
                <div class="sr-hero-side">
                    <div class="sr-version-badge">{escape(t("app.release", lang))} <strong>V2.1</strong></div>
                    <div class="sr-online-badge"><i></i>{escape(t("app.ready", lang))}</div>
                </div>
            </div>
            <div class="sr-hero-footer">
                <div class="sr-hero-stats">
                    <div class="sr-hero-stat"><strong>07</strong><span>{escape(t("app.stat_workspaces", lang))}</span></div>
                    <div class="sr-hero-stat"><strong>11</strong><span>{escape(t("app.stat_tools", lang))}</span></div>
                    <div class="sr-hero-stat"><strong>AI</strong><span>{escape(t("app.stat_ai", lang))}</span></div>
                </div>
                <div class="sr-hero-project">{escape(t("app.active_project", lang))} <b>{project}</b></div>
            </div>
        </section>
        """,
    )


def render_sidebar_brand(logo_b64: str, lang: str = "en") -> None:
    """Render a compact brand lockup at the top of the sidebar."""
    st.sidebar.html(
        f"""
        <div class="sr-sidebar-brand">
            <div class="sr-sidebar-brand-logo">{_logo_markup(logo_b64, "sidebar", 35)}</div>
            <div class="sr-sidebar-brand-copy">
                <strong>SIRTE</strong>
                <span>{escape(t("app.brand", lang))} · V2.1</span>
            </div>
        </div>
        <div class="sr-sidebar-heading">
            <span>{escape(t("ui.sidebar_project", lang))}</span>
            <span class="sr-sidebar-ready"><i></i>{escape(t("ui.ready", lang))}</span>
        </div>
        """,
    )


def section_header(index: str, eyebrow: str, title: str, description: str, report_tag: str, lang: str = "en") -> None:
    """Render a consistent heading for each engineering workspace."""
    html_block(
        f"""
        <div class="sr-section-heading">
            <div class="sr-section-copy">
                <div class="sr-section-eyebrow">{escape(index)} · {escape(eyebrow)}</div>
                <h2>{escape(title)}</h2>
                <p>{escape(description)}</p>
            </div>
            <div class="sr-project-chip" title="{doc_attr(report_tag or t("app.project_data", lang), lang)}">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
                    <path d="M3 7.5 12 3l9 4.5-9 4.5-9-4.5Z"></path>
                    <path d="m3 12 9 4.5 9-4.5M3 16.5 12 21l9-4.5"></path>
                </svg>
                {escape(report_tag or t("app.project_data", lang))}
            </div>
        </div>
        """,
    )


def subsection_title(title: str) -> None:
    html_block(f'<div class="sr-subsection-title">{escape(title)}</div>')


def input_group(label: str) -> None:
    """Render a compact divider label above a cluster of inputs."""
    html_block(f'<div class="sr-input-group">{escape(label)}</div>')


def metric_card(title: str, value: str, unit: str = "", accent: str = "#5b8cff") -> str:
    """Return a polished KPI card."""
    return f"""
    <div class="sr-metric-card" style="--sr-card-accent: {accent};">
        <div class="sr-metric-head">
            <span class="sr-metric-label">{escape(str(title))}</span>
            <span class="sr-metric-dot"></span>
        </div>
        <div class="sr-metric-value">{escape(str(value))}<span>{escape(str(unit))}</span></div>
    </div>
    """


def top_metric_pvt(title: str, value: str, unit: str = "") -> str:
    """Return a PVT KPI card using the same visual language as other metrics."""
    return metric_card(title, value, unit, "#fbbf24")


_EMPTY_ICONS = {
    "database": """
        <ellipse cx="12" cy="5" rx="8" ry="3"></ellipse>
        <path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"></path>
        <path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"></path>
    """,
    "log": """
        <path d="M4 19V5M20 19V5M4 7h16M4 17h16"></path>
        <path d="m7 15 3-6 3 8 3-10 2 5"></path>
    """,
    "decline": """
        <path d="M3 4v16h18"></path>
        <path d="m6 8 4 3 4-1 5 7"></path>
        <path d="M16 17h3v-3"></path>
    """,
}


def empty_state(
    icon: str,
    kicker: str,
    title: str,
    description: str,
    steps: tuple[str, ...] = (),
) -> None:
    """Render a helpful, designed no-data state."""
    steps_html = ""
    if steps:
        items = []
        for index, step in enumerate(steps, start=1):
            items.append(f'<span class="sr-empty-step"><b>{index:02d}</b>{escape(step)}</span>')
            if index < len(steps):
                items.append('<span class="sr-step-arrow">→</span>')
        steps_html = f'<div class="sr-empty-steps">{"".join(items)}</div>'

    html_block(
        f"""
        <div class="sr-empty-state">
            <div class="sr-empty-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"
                     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    {_EMPTY_ICONS.get(icon, _EMPTY_ICONS["database"])}
                </svg>
            </div>
            <div class="sr-empty-kicker">{escape(kicker)}</div>
            <h3>{escape(title)}</h3>
            <p>{escape(description)}</p>
            {steps_html}
        </div>
        """,
    )


def render_footer(logo_b64: str, lang: str = "en") -> None:
    """Render the application footer."""
    logo = _logo_markup(logo_b64, "footer", 19)
    html_block(
        f"""
        <footer class="sr-footer">
            <div class="sr-footer-brand">
                {logo}
                <span>Sirte Oil Company <b>·</b> {escape(t("app.footer_dept", lang))}</span>
            </div>
            <div class="sr-footer-meta">
                {escape(t("app.footer_credit", lang))}
            </div>
        </footer>
        """,
    )


def configure_plot_theme(theme: str = "dark") -> None:
    """Register a shared Plotly theme aligned with the application palette."""
    light = theme == "light"
    if light:
        grid, zero, line, tick = (
            "rgba(15, 23, 42, 0.08)",
            "rgba(15, 23, 42, 0.14)",
            "rgba(15, 23, 42, 0.20)",
            "rgba(15, 23, 42, 0.34)",
        )
        tick_color, title_color, text_color = "#64748b", "#475569", "#475569"
        legend_bg, legend_border = "rgba(255, 255, 255, 0.78)", "rgba(15, 23, 42, 0.12)"
        hover_bg, hover_border = "#ffffff", "rgba(15, 23, 42, 0.16)"
    else:
        grid, zero, line, tick = (
            "rgba(148, 163, 184, 0.10)",
            "rgba(148, 163, 184, 0.16)",
            "rgba(148, 163, 184, 0.24)",
            "rgba(148, 163, 184, 0.30)",
        )
        tick_color, title_color, text_color = "#778ba4", "#96a8bd", "#96a8bd"
        legend_bg, legend_border = "rgba(10, 20, 34, 0.65)", "rgba(148, 163, 184, 0.14)"
        hover_bg, hover_border = "#14243a", "rgba(148, 163, 184, 0.28)"

    axis = dict(
        gridcolor=grid,
        zerolinecolor=zero,
        linecolor=line,
        tickcolor=tick,
        tickfont=dict(size=10, color=tick_color),
        title=dict(font=dict(size=11, color=title_color)),
        showgrid=True,
        zeroline=False,
        showline=False,
        ticks="outside",
        ticklen=4,
    )
    template = go.layout.Template(
        layout=go.Layout(
            colorway=["#4f7fe8", "#10a37f", "#c98a12", "#e05263", "#8b63e0", "#0d9bb5", "#d24b9e"],
            font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", size=11, color=text_color),
            title=dict(
                font=dict(family="Inter, sans-serif", size=15, color="#0f172a" if light else "#e5edf7"),
                x=0.02,
                xanchor="left",
                y=0.97,
                yanchor="top",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=58, r=30, t=68, b=52),
            hovermode="closest",
            hoverlabel=dict(
                bgcolor=hover_bg,
                bordercolor=hover_border,
                font=dict(family="Inter, sans-serif", size=11, color="#0f172a" if light else "#edf3fb"),
            ),
            legend=dict(
                bgcolor=legend_bg,
                bordercolor=legend_border,
                borderwidth=1,
                font=dict(size=10, color=text_color),
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1,
            ),
            xaxis=axis,
            yaxis=axis,
            modebar=dict(
                bgcolor="rgba(0,0,0,0)",
                color="#64748b" if light else "#647890",
                activecolor="#2f6fe0" if light else "#8fb5ff",
            ),
        )
    )
    pio.templates["sirte"] = template
    pio.templates.default = "sirte"


PLOT_CONFIG = {
    "displaylogo": False,
    "displayModeBar": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"filename": "sirte_reservoir_plot", "scale": 2},
}


def plotly_chart(fig, **kwargs) -> None:
    """Render Plotly charts with consistent defaults and a cleaner toolbar."""
    kwargs.pop("theme", None)
    kwargs.pop("use_container_width", None)
    kwargs.setdefault("width", "stretch")
    if kwargs.get("help"):
        fig.update_layout(title=dict(subtitle=dict(text=kwargs["help"])))
    fig.update_layout(template="sirte")
    st.plotly_chart(fig, config=PLOT_CONFIG, theme=None, **kwargs)
