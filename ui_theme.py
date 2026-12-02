"""Visual theme and reusable UI components for the Sirte Reservoir Atlas."""

from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st


APP_ROOT = Path(__file__).resolve().parent


def load_theme() -> None:
    """Load the application stylesheet."""
    css_path = APP_ROOT / "assets" / "theme.css"
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _logo_markup(logo_b64: str, css_class: str, size: int) -> str:
    if logo_b64:
        return (
            f'<img src="data:image/png;base64,{logo_b64}" '
            f'width="{size}" height="{size}" alt="Sirte Oil Company">'
        )
    return '<span class="sr-logo-fallback" aria-hidden="true">◆</span>'


def render_hero(logo_b64: str, report_tag: str) -> None:
    """Render the branded application header."""
    project = escape(report_tag or "Project Data")
    st.markdown(
        f"""
        <section class="sr-hero">
            <div class="sr-hero-main">
                <div class="sr-brand-lockup">
                    <div class="sr-logo-frame">{_logo_markup(logo_b64, "hero", 53)}</div>
                    <div>
                        <div class="sr-eyebrow"><span class="sr-status-dot"></span>Sirte Oil Company · Reservoir Atlas</div>
                        <h1>Sirte Reservoir <span>Platform</span></h1>
                        <p class="sr-hero-subtitle">Integrated reservoir engineering, petrophysics &amp; production intelligence</p>
                    </div>
                </div>
                <div class="sr-hero-side">
                    <div class="sr-version-badge">Atlas release <strong>V2.0</strong></div>
                    <div class="sr-online-badge"><i></i>Workspace ready</div>
                </div>
            </div>
            <div class="sr-hero-footer">
                <div class="sr-hero-stats">
                    <div class="sr-hero-stat"><strong>07</strong><span>Workspaces</span></div>
                    <div class="sr-hero-stat"><strong>11</strong><span>RE tools</span></div>
                    <div class="sr-hero-stat"><strong>AI</strong><span>Assisted analysis</span></div>
                </div>
                <div class="sr-hero-project">Active project <b>{project}</b></div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand(logo_b64: str) -> None:
    """Render a compact brand lockup at the top of the sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="sr-sidebar-brand">
            <div class="sr-sidebar-brand-logo">{_logo_markup(logo_b64, "sidebar", 35)}</div>
            <div class="sr-sidebar-brand-copy">
                <strong>SIRTE</strong>
                <span>Reservoir Atlas · V2.0</span>
            </div>
        </div>
        <div class="sr-sidebar-heading">
            <span>Project explorer</span>
            <span class="sr-sidebar-ready"><i></i>Ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(index: str, eyebrow: str, title: str, description: str, report_tag: str) -> None:
    """Render a consistent heading for each engineering workspace."""
    st.markdown(
        f"""
        <div class="sr-section-heading">
            <div class="sr-section-copy">
                <div class="sr-section-eyebrow">{escape(index)} · {escape(eyebrow)}</div>
                <h2>{escape(title)}</h2>
                <p>{escape(description)}</p>
            </div>
            <div class="sr-project-chip" title="{escape(report_tag or 'Project Data')}">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
                    <path d="M3 7.5 12 3l9 4.5-9 4.5-9-4.5Z"></path>
                    <path d="m3 12 9 4.5 9-4.5M3 16.5 12 21l9-4.5"></path>
                </svg>
                {escape(report_tag or "Project Data")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def subsection_title(title: str) -> None:
    st.markdown(f'<div class="sr-subsection-title">{escape(title)}</div>', unsafe_allow_html=True)


def input_group(label: str) -> None:
    """Render a compact divider label above a cluster of inputs."""
    st.markdown(f'<div class="sr-input-group">{escape(label)}</div>', unsafe_allow_html=True)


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

    st.markdown(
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
        unsafe_allow_html=True,
    )


def render_footer(logo_b64: str) -> None:
    """Render the application footer."""
    logo = _logo_markup(logo_b64, "footer", 19)
    st.markdown(
        f"""
        <footer class="sr-footer">
            <div class="sr-footer-brand">
                {logo}
                <span>Sirte Oil Company <b>·</b> Reservoir Engineering</span>
            </div>
            <div class="sr-footer-meta">
                Powered by <b>Nasr Balash</b><span>|</span>Engineering review by <b>Mohsen Ali</b>
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def configure_plot_theme() -> None:
    """Register a shared Plotly theme aligned with the application palette."""
    axis = dict(
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(148, 163, 184, 0.16)",
        linecolor="rgba(148, 163, 184, 0.24)",
        tickcolor="rgba(148, 163, 184, 0.30)",
        tickfont=dict(size=10, color="#778ba4"),
        title=dict(font=dict(size=11, color="#96a8bd")),
        showgrid=True,
        zeroline=False,
        showline=False,
        ticks="outside",
        ticklen=4,
    )
    template = go.layout.Template(
        layout=go.Layout(
            colorway=["#6d9cff", "#34d399", "#fbbf24", "#fb7185", "#a78bfa", "#22d3ee", "#f472b6"],
            font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", size=11, color="#96a8bd"),
            title=dict(
                font=dict(family="Inter, sans-serif", size=15, color="#e5edf7"),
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
                bgcolor="#14243a",
                bordercolor="rgba(148, 163, 184, 0.28)",
                font=dict(family="Inter, sans-serif", size=11, color="#edf3fb"),
            ),
            legend=dict(
                bgcolor="rgba(10, 20, 34, 0.65)",
                bordercolor="rgba(148, 163, 184, 0.14)",
                borderwidth=1,
                font=dict(size=10, color="#a7b7ca"),
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1,
            ),
            xaxis=axis,
            yaxis=axis,
            modebar=dict(bgcolor="rgba(0,0,0,0)", color="#647890", activecolor="#8fb5ff"),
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
    fig.update_layout(template="sirte")
    st.plotly_chart(fig, config=PLOT_CONFIG, theme=None, **kwargs)