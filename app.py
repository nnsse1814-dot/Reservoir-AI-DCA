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


THEME_CSS = r"""@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&family=Cairo:wght@400;500;600;700&display=swap');

/* ================= Design tokens ================= */
/* Night theme is the default; the day theme overrides every colour below. */
:root,
html[data-sr-theme="dark"],
.sr-theme-scope[data-theme="dark"] {
    --sr-bg: #070d17;
    --sr-bg-deep: #060b13;
    --sr-bg-soft: #0a1321;
    --sr-surface: rgba(14, 25, 42, 0.88);
    --sr-surface-solid: #0e192a;
    --sr-surface-raised: #122137;
    --sr-surface-deep: #14243a;
    --sr-border: rgba(148, 163, 184, 0.14);
    --sr-border-strong: rgba(148, 163, 184, 0.24);

    --sr-text: #edf3fb;
    --sr-text-soft: #c2cede;
    --sr-muted: #8494aa;
    --sr-muted-dim: #647890;

    --sr-blue: #5b8cff;
    --sr-blue-bright: #79a5ff;
    --sr-blue-soft: #8fb0e8;
    --sr-blue-deep: #4275e8;
    --sr-cyan: #2dd4bf;
    --sr-cyan-deep: #14b8a6;
    --sr-green: #34d399;
    --sr-amber: #fbbf24;
    --sr-amber-soft: #f5cf72;
    --sr-amber-dim: #b49c5f;
    --sr-red: #fb7185;
    --sr-violet: #a78bfa;

    --sr-white: #ffffff;
    --sr-black: #000000;
    --sr-overlay-faint: rgba(255, 255, 255, 0.02);
    --sr-overlay-soft: rgba(255, 255, 255, 0.05);
    --sr-overlay-strong: rgba(255, 255, 255, 0.16);
    --sr-tint: rgba(148, 163, 184, 0.12);
    --sr-tint-strong: rgba(148, 163, 184, 0.34);

    --sr-shadow: 0 18px 50px rgba(0, 0, 0, 0.24);
    --sr-shadow-soft: 0 10px 26px rgba(0, 0, 0, 0.16);

    --sr-canvas: radial-gradient(ellipse 70% 42% at 8% -8%, rgba(66, 116, 218, 0.16), transparent 68%),
        radial-gradient(ellipse 48% 36% at 96% 4%, rgba(45, 212, 191, 0.07), transparent 70%),
        linear-gradient(180deg, #080f1b 0%, #070d17 42%, #060b13 100%);
    --sr-header-bg: rgba(7, 13, 23, 0.72);
    --sr-sidebar-bg: radial-gradient(ellipse 100% 32% at 0% 0%, rgba(70, 119, 218, 0.12), transparent 72%),
        linear-gradient(180deg, #0a1423 0%, #080f1b 100%);
    --sr-hero-bg: linear-gradient(118deg, rgba(18, 36, 61, 0.97) 0%, rgba(11, 24, 42, 0.97) 56%, rgba(8, 20, 34, 0.98) 100%);
    --sr-hero-grid: rgba(121, 165, 255, 0.12);
    --sr-card-bg: linear-gradient(140deg, rgba(19, 35, 57, 0.94), rgba(11, 22, 38, 0.94));
    --sr-panel-bg: linear-gradient(145deg, rgba(16, 29, 48, 0.78), rgba(11, 21, 36, 0.74));
    --sr-input-bg: rgba(11, 22, 38, 0.85);
    --sr-input-bg-hover: rgba(15, 28, 47, 0.95);
    --sr-input-bg-focus: #0d1a2c;
    --sr-tabbar-bg: rgba(9, 17, 29, 0.9);
    --sr-tab-bg: linear-gradient(180deg, rgba(91, 140, 255, 0.2), rgba(91, 140, 255, 0.11));
    --sr-tab-bg-hover: rgba(121, 165, 255, 0.07);
    --sr-chip-bg: rgba(10, 20, 34, 0.42);
    --sr-primary-bg: linear-gradient(180deg, #5b8cff 0%, #4275e8 100%);
    --sr-primary-bg-hover: linear-gradient(180deg, #6b98ff 0%, #4c7ff0 100%);
    --sr-primary-bg-active: linear-gradient(180deg, #2dd4bf 0%, #14b8a6 100%);
    --sr-logo-plate: #f4f7fc;
    --sr-chart-bg: linear-gradient(150deg, rgba(17, 31, 51, 0.72), rgba(10, 19, 33, 0.62));
    --sr-empty-bg: radial-gradient(ellipse 60% 90% at 50% 0%, rgba(91, 140, 255, 0.07), transparent 75%),
        rgba(12, 23, 39, 0.56);
}

:root {
    --sr-radius-sm: 10px;
    --sr-radius-md: 14px;
    --sr-radius-lg: 20px;
}

/* ================= Day theme ================= */
html[data-sr-theme="light"],
.sr-theme-scope[data-theme="light"] {
    --sr-bg: #f2f6fb;
    --sr-bg-soft: #eef3fa;
    --sr-bg-deep: #e3eaf4;
    --sr-surface: rgba(255, 255, 255, 0.9);
    --sr-surface-solid: #ffffff;
    --sr-surface-raised: #f7f9fd;
    --sr-surface-deep: #eaf0f8;
    --sr-border: rgba(15, 23, 42, 0.10);
    --sr-border-strong: rgba(15, 23, 42, 0.18);

    --sr-text: #0f172a;
    --sr-text-soft: #334155;
    --sr-muted: #64748b;
    --sr-muted-dim: #8494a8;

    --sr-blue: #2f6fe0;
    --sr-blue-bright: #1f5bd0;
    --sr-blue-soft: #4a76bd;
    --sr-blue-deep: #1e4fa8;
    --sr-cyan: #0d9488;
    --sr-cyan-deep: #0f766e;
    --sr-green: #0f9d6a;
    --sr-amber: #b7791f;
    --sr-amber-soft: #c98a12;
    --sr-amber-dim: #a1741c;
    --sr-red: #d6455a;
    --sr-violet: #7c5cd6;

    --sr-white: #ffffff;
    --sr-black: #0b1220;
    --sr-overlay-faint: rgba(15, 23, 42, 0.03);
    --sr-overlay-soft: rgba(15, 23, 42, 0.06);
    --sr-overlay-strong: rgba(15, 23, 42, 0.12);
    --sr-tint: rgba(15, 23, 42, 0.07);
    --sr-tint-strong: rgba(15, 23, 42, 0.16);

    --sr-shadow: 0 16px 40px rgba(15, 23, 42, 0.10);
    --sr-shadow-soft: 0 8px 22px rgba(15, 23, 42, 0.07);

    --sr-canvas: radial-gradient(ellipse 65% 40% at 6% -6%, rgba(47, 111, 224, 0.10), transparent 68%),
        radial-gradient(ellipse 50% 34% at 98% 2%, rgba(13, 148, 136, 0.08), transparent 70%),
        linear-gradient(180deg, #f8fafd 0%, #eef3fa 46%, #e9eff7 100%);
    --sr-header-bg: rgba(248, 250, 253, 0.82);
    --sr-sidebar-bg: linear-gradient(180deg, #f6f9fd 0%, #edf2f9 100%);
    --sr-hero-bg: linear-gradient(118deg, #ffffff 0%, #f5f8fd 58%, #eef4fc 100%);
    --sr-hero-grid: rgba(47, 111, 224, 0.10);
    --sr-card-bg: linear-gradient(140deg, #ffffff, #f7fafd);
    --sr-panel-bg: linear-gradient(145deg, #ffffff, #f7fafd);
    --sr-input-bg: #ffffff;
    --sr-input-bg-hover: #f8fafe;
    --sr-input-bg-focus: #ffffff;
    --sr-tabbar-bg: rgba(255, 255, 255, 0.88);
    --sr-tab-bg: linear-gradient(180deg, rgba(47, 111, 224, 0.14), rgba(47, 111, 224, 0.07));
    --sr-tab-bg-hover: rgba(47, 111, 224, 0.07);
    --sr-chip-bg: rgba(47, 111, 224, 0.06);
    --sr-primary-bg: linear-gradient(180deg, #2f6fe0 0%, #1e5ccb 100%);
    --sr-primary-bg-hover: linear-gradient(180deg, #3f7ceb 0%, #2765d6 100%);
    --sr-primary-bg-active: linear-gradient(180deg, #0d9488 0%, #0f766e 100%);
    --sr-logo-plate: #ffffff;
    --sr-chart-bg: linear-gradient(150deg, rgba(255, 255, 255, 0.92), rgba(246, 249, 253, 0.9));
    --sr-empty-bg: radial-gradient(ellipse 60% 90% at 50% 0%, rgba(47, 111, 224, 0.06), transparent 75%),
        rgba(255, 255, 255, 0.72);
}

html,
body,
[class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

html {
    scroll-behavior: smooth;
}

body {
    background: var(--sr-bg);
}

::selection {
    color: var(--sr-white);
    background: rgba(91, 140, 255, 0.45);
}

/* ---------- Application canvas ---------- */
[data-testid="stAppViewContainer"] {
    background: var(--sr-canvas);
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    height: 3.25rem;
    background: var(--sr-header-bg);
    border-bottom: 1px solid rgba(148, 163, 184, 0.07);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
}

[data-testid="stToolbar"] {
    color: var(--sr-muted);
}

.main .block-container,
[data-testid="stMainBlockContainer"] {
    width: 100%;
    max-width: 1580px;
    padding: 1.65rem 2.35rem 4.5rem;
}

[data-testid="stMain"] {
    color: var(--sr-text);
}

h1, h2, h3, h4, h5, h6,
p,
label,
.stMarkdown {
    color: var(--sr-text);
}

h1, h2, h3, h4, h5, h6 {
    letter-spacing: -0.025em;
}

[data-testid="stHeading"] {
    letter-spacing: -0.025em;
}

/* ---------- Hero ---------- */
.sr-hero {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    margin-bottom: 1.4rem;
    padding: 1.7rem 1.85rem 0;
    background: var(--sr-hero-bg);
    border: 1px solid var(--sr-border-strong);
    border-radius: 22px;
    box-shadow: var(--sr-shadow), inset 0 1px 0 var(--sr-overlay-soft);
}

.sr-hero::before {
    position: absolute;
    z-index: -1;
    inset: 0;
    content: "";
    opacity: 0.22;
    background-image:
        linear-gradient(rgba(121, 165, 255, 0.12) 1px, transparent 1px),
        linear-gradient(90deg, rgba(121, 165, 255, 0.12) 1px, transparent 1px);
    background-size: 34px 34px;
    mask-image: linear-gradient(90deg, transparent 10%, var(--sr-black) 100%);
    -webkit-mask-image: linear-gradient(90deg, transparent 10%, var(--sr-black) 100%);
}

.sr-hero::after {
    position: absolute;
    z-index: -1;
    top: -150px;
    right: -70px;
    width: 430px;
    height: 430px;
    content: "";
    background: radial-gradient(circle, rgba(74, 132, 255, 0.2) 0%, rgba(45, 212, 191, 0.045) 46%, transparent 72%);
    pointer-events: none;
}

.sr-hero-main {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 24px;
}

.sr-brand-lockup {
    display: flex;
    align-items: center;
    min-width: 0;
    gap: 18px;
}

.sr-logo-frame {
    display: grid;
    flex: 0 0 auto;
    width: 68px;
    height: 68px;
    place-items: center;
    background: linear-gradient(145deg, var(--sr-white), var(--sr-text));
    border: 1px solid var(--sr-overlay-strong);
    border-radius: 18px;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28), inset 0 1px 0 var(--sr-white);
}

.sr-logo-frame img {
    display: block;
    width: 53px;
    height: 53px;
    object-fit: contain;
}

.sr-logo-fallback {
    color: var(--sr-blue-deep);
    font-size: 32px;
}

.sr-eyebrow {
    display: flex;
    align-items: center;
    margin-bottom: 7px;
    color: var(--sr-blue-bright);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.17em;
    line-height: 1.4;
    text-transform: uppercase;
}

.sr-status-dot {
    display: inline-block;
    flex: 0 0 auto;
    width: 7px;
    height: 7px;
    margin-right: 8px;
    background: var(--sr-green);
    border-radius: 999px;
    box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.11), 0 0 14px rgba(52, 211, 153, 0.5);
}

.sr-hero h1 {
    margin: 0;
    color: var(--sr-text);
    font-size: clamp(26px, 2.6vw, 37px);
    font-weight: 750;
    letter-spacing: -0.045em;
    line-height: 1.16;
}

.sr-hero h1 span {
    color: var(--sr-blue-bright);
    font-weight: 500;
}

.sr-hero-subtitle {
    margin: 9px 0 0;
    color: var(--sr-muted);
    font-size: 13.5px;
    font-weight: 400;
    letter-spacing: 0;
    line-height: 1.65;
}

.sr-hero-side {
    display: flex;
    flex: 0 0 auto;
    align-items: flex-end;
    flex-direction: column;
    gap: 10px;
    padding-top: 4px;
}

.sr-version-badge,
.sr-online-badge,
.sr-project-chip {
    display: inline-flex;
    align-items: center;
    white-space: nowrap;
    border: 1px solid var(--sr-border);
    border-radius: 999px;
}

.sr-version-badge {
    gap: 9px;
    padding: 7px 12px;
    color: var(--sr-text-soft);
    background: rgba(8, 17, 30, 0.48);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.sr-version-badge strong {
    color: var(--sr-text);
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
}

.sr-online-badge {
    gap: 7px;
    padding: 6px 11px;
    color: var(--sr-muted);
    background: rgba(52, 211, 153, 0.055);
    border-color: rgba(52, 211, 153, 0.15);
    font-size: 11px;
}

.sr-online-badge i {
    width: 6px;
    height: 6px;
    background: var(--sr-green);
    border-radius: 50%;
}

.sr-hero-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    margin-top: 1.5rem;
    padding: 0.95rem 0 1rem;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
}

.sr-hero-stats {
    display: flex;
    align-items: center;
    gap: 0;
}

.sr-hero-stat {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 24px;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

.sr-hero-stat:first-child {
    padding-left: 0;
}

.sr-hero-stat:last-child {
    border-right: 0;
}

.sr-hero-stat strong {
    color: var(--sr-text);
    font-family: 'JetBrains Mono', monospace;
    font-size: 16px;
    font-weight: 600;
}

.sr-hero-stat span {
    color: var(--sr-muted);
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.015em;
}

.sr-hero-project {
    overflow: hidden;
    color: var(--sr-muted);
    font-size: 11px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.sr-hero-project b {
    margin-left: 5px;
    color: var(--sr-text);
    font-weight: 600;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--sr-sidebar-bg);
    border-right: 1px solid var(--sr-border);
    box-shadow: 12px 0 40px rgba(0, 0, 0, 0.12);
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.15rem 1rem 2rem;
}

[data-testid="stSidebar"] [data-testid="stImage"] {
    margin-bottom: 0.5rem;
}

[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label {
    color: var(--sr-text-soft);
}

.sr-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 5px 20px;
    border-bottom: 1px solid var(--sr-border);
}

.sr-sidebar-brand-logo {
    display: grid;
    flex: 0 0 auto;
    width: 45px;
    height: 45px;
    place-items: center;
    background: var(--sr-white);
    border-radius: 12px;
    box-shadow: 0 7px 20px rgba(0, 0, 0, 0.23);
}

.sr-sidebar-brand-logo img {
    width: 35px;
    height: 35px;
    object-fit: contain;
}

.sr-sidebar-brand-copy {
    min-width: 0;
    line-height: 1.25;
}

.sr-sidebar-brand-copy strong {
    display: block;
    color: var(--sr-text);
    font-size: 13px;
    font-weight: 750;
    letter-spacing: 0.075em;
}

.sr-sidebar-brand-copy span {
    display: block;
    margin-top: 4px;
    color: var(--sr-muted-dim);
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 0.035em;
}

.sr-sidebar-heading {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 21px 5px 12px;
}

.sr-sidebar-heading > span:first-child {
    color: var(--sr-muted-dim);
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.17em;
    text-transform: uppercase;
}

.sr-sidebar-ready {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    color: var(--sr-muted-dim);
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.sr-sidebar-ready i {
    width: 5px;
    height: 5px;
    background: var(--sr-green);
    border-radius: 50%;
}

[data-testid="stSidebar"] [data-testid="stExpander"] {
    margin-bottom: 9px;
    background: var(--sr-surface);
    border: 1px solid var(--sr-border);
    border-radius: 12px;
    box-shadow: none;
}

[data-testid="stSidebar"] [data-testid="stExpander"] details {
    border: 0;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    min-height: 44px;
    padding: 10px 12px;
    color: var(--sr-text-soft);
    border-radius: 11px;
    font-size: 12px;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    color: var(--sr-white);
    background: rgba(91, 140, 255, 0.055);
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: var(--sr-muted-dim);
}

[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
    padding: 2px 12px 14px;
}

.sr-sidebar-section-label {
    margin: 9px 0 8px;
    color: var(--sr-muted);
    font-size: 10.5px;
    font-weight: 650;
    letter-spacing: 0.035em;
    text-transform: uppercase;
}

.sr-sidebar-divider {
    height: 1px;
    margin: 15px 0;
    background: var(--sr-border);
}

.sr-cutoff {
    position: relative;
    overflow: hidden;
    margin-top: 12px;
    padding: 12px 13px;
    background: linear-gradient(110deg, rgba(251, 191, 36, 0.09), rgba(251, 191, 36, 0.035));
    border: 1px solid rgba(251, 191, 36, 0.17);
    border-radius: 11px;
}

.sr-cutoff span {
    display: block;
    margin-bottom: 4px;
    color: var(--sr-amber-dim);
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.sr-cutoff strong {
    color: var(--sr-amber-soft);
    font-family: 'JetBrains Mono', monospace;
    font-size: 18px;
    font-weight: 600;
}

.sr-cutoff small {
    margin-left: 4px;
    color: var(--sr-amber-dim);
    font-size: 10px;
}

.sr-sidebar-foot {
    margin: 20px 5px 0;
    padding: 15px 5px 0;
    color: var(--sr-muted-dim);
    border-top: 1px solid var(--sr-border);
    font-size: 9.5px;
    line-height: 1.7;
    letter-spacing: 0.04em;
    text-align: center;
    text-transform: uppercase;
}

/* ---------- Input groups ---------- */
.sr-input-group {
    margin: 18px 0 4px;
    padding-bottom: 7px;
    color: var(--sr-blue-soft);
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.sr-input-group:first-child {
    margin-top: 2px;
}

/* ---------- Plotly card surfaces and toolbar ---------- */
[data-testid="stPlotlyChart"] {
    background: var(--sr-chart-bg);
    border: 1px solid var(--sr-border);
    border-radius: var(--sr-radius-md);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.15), inset 0 1px 0 var(--sr-overlay-faint);
    padding: 6px 8px 2px;
    overflow: hidden;
}

[data-testid="stPlotlyChart"] .modebar {
    opacity: 0.32;
    transition: opacity 160ms ease;
}

[data-testid="stPlotlyChart"]:hover .modebar {
    opacity: 1;
}

/* ---------- Toolbar and header polish ---------- */
[data-testid="stDecoration"] {
    height: 2px;
    background: linear-gradient(90deg, var(--sr-cyan), var(--sr-blue) 48%, var(--sr-violet));
}

[data-testid="stMainBlockContainer"] > div:first-child {
    gap: 0.35rem;
}

/* ---------- Alerts ---------- */
[data-testid="stAlert"] {
    border-radius: 11px;
}

/* ---------- Code and help ---------- */
code {
    padding: 2px 6px;
    color: var(--sr-blue-bright);
    background: rgba(91, 140, 255, 0.1);
    border: 1px solid rgba(121, 165, 255, 0.16);
    border-radius: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.86em;
}

[data-testid="stTooltipContent"] {
    color: var(--sr-text);
    background: var(--sr-surface-deep);
    border: 1px solid var(--sr-border-strong);
    border-radius: 8px;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.32);
    font-size: 11px;
}

/* ---------- Tabs and section headings ---------- */
.stTabs [role="tablist"] {
    position: sticky;
    z-index: 50;
    top: 3.25rem;
    gap: 4px;
    padding: 6px;
    background: var(--sr-tabbar-bg);
    border: 1px solid var(--sr-border);
    border-radius: 13px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.16);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
}

.stTabs [role="tab"] {
    height: auto;
    padding: 10px 15px;
    color: var(--sr-muted);
    background: transparent;
    border: 0;
    border-radius: 9px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: -0.01em;
    transition: color 160ms ease, background 160ms ease, box-shadow 160ms ease;
}

.stTabs [role="tab"]:hover {
    color: var(--sr-text);
    background: var(--sr-tab-bg-hover);
}

.stTabs [role="tab"][aria-selected="true"] {
    color: var(--sr-text);
    background: var(--sr-tab-bg);
    box-shadow: inset 0 0 0 1px rgba(121, 165, 255, 0.2), 0 4px 14px rgba(28, 65, 134, 0.16);
}

.stTabs [role="tablist"] [data-baseweb="tab-highlight"] {
    display: none;
}

.stTabs [role="tablist"] [data-baseweb="tab-border"] {
    display: none;
}

.stTabs [data-testid="stTabPanel"] {
    padding-top: 0.4rem;
}

.sr-section-heading {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 24px;
    margin: 1.55rem 0 1.2rem;
    padding-bottom: 1.05rem;
    border-bottom: 1px solid var(--sr-border);
}

.sr-section-copy {
    min-width: 0;
}

.sr-section-eyebrow {
    margin-bottom: 7px;
    color: var(--sr-blue-soft);
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}

.sr-section-heading h2 {
    margin: 0;
    color: var(--sr-text);
    font-size: 22px;
    font-weight: 680;
    letter-spacing: -0.035em;
    line-height: 1.3;
}

.sr-section-heading p {
    max-width: 760px;
    margin: 7px 0 0;
    color: var(--sr-muted);
    font-size: 12.5px;
    line-height: 1.65;
}

.sr-project-chip {
    flex: 0 1 auto;
    max-width: 390px;
    gap: 8px;
    margin-bottom: 3px;
    padding: 8px 12px;
    overflow: hidden;
    color: var(--sr-muted);
    background: rgba(16, 30, 49, 0.7);
    font-size: 10.5px;
    font-weight: 500;
    text-overflow: ellipsis;
}

.sr-project-chip .sr-icon {
    width: 13px;
    height: 13px;
    color: var(--sr-blue-soft);
}

.sr-subsection-title {
    display: flex;
    align-items: center;
    gap: 9px;
    margin: 1.15rem 0 0.8rem;
    color: var(--sr-text);
    font-size: 13px;
    font-weight: 650;
    letter-spacing: -0.01em;
}

.sr-subsection-title::before {
    width: 3px;
    height: 15px;
    content: "";
    background: linear-gradient(180deg, var(--sr-blue-bright), var(--sr-blue-deep));
    border-radius: 999px;
    box-shadow: 0 0 12px rgba(91, 140, 255, 0.3);
}

/* ---------- Inputs and buttons ---------- */
[data-testid="stWidgetLabel"] p {
    color: var(--sr-muted);
    font-size: 11px;
    font-weight: 550;
    letter-spacing: 0.005em;
}

.stTextInput input,
.stNumberInput input {
    min-height: 41px;
    color: var(--sr-text);
    caret-color: var(--sr-blue-bright);
    background: var(--sr-input-bg);
    border: 1px solid var(--sr-border-strong);
    border-radius: var(--sr-radius-sm);
    font-size: 12px;
    transition: border-color 160ms ease, box-shadow 160ms ease, background 160ms ease;
}

.stTextInput input:hover,
.stNumberInput input:hover {
    background: var(--sr-input-bg-hover);
    border-color: var(--sr-tint-strong);
}

.stTextInput input:focus,
.stNumberInput input:focus {
    background: var(--sr-surface-deep);
    border-color: rgba(121, 165, 255, 0.72);
    box-shadow: 0 0 0 3px rgba(91, 140, 255, 0.11);
}

.stTextInput input::placeholder {
    color: var(--sr-muted-dim);
}

[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] div[role="combobox"] {
    min-height: 41px;
    color: #e2eaf5;
    background: rgba(11, 22, 38, 0.88);
    border: 1px solid var(--sr-border-strong);
    border-radius: var(--sr-radius-sm);
    font-size: 12px;
    transition: border-color 160ms ease, box-shadow 160ms ease;
}

[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stSelectbox"] div[role="combobox"]:hover {
    border-color: var(--sr-tint-strong);
}

[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div,
[data-testid="stSelectbox"] div[role="combobox"]:focus-within {
    border-color: rgba(121, 165, 255, 0.72);
    box-shadow: 0 0 0 3px rgba(91, 140, 255, 0.1);
}

[data-testid="stSelectboxVirtualDropdown"] {
    border: 1px solid var(--sr-border-strong);
    border-radius: 11px;
    box-shadow: 0 18px 45px rgba(0, 0, 0, 0.38);
    overflow: hidden;
}

[data-testid="stSelectboxVirtualDropdown"] li {
    font-size: 12px;
}

.stNumberInput button {
    color: var(--sr-muted-dim);
    background: var(--sr-surface-deep);
    border-color: var(--sr-border);
}

.stNumberInput button:hover {
    color: var(--sr-white);
    background: var(--sr-surface-deep);
}

.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    min-height: 42px;
    padding: 0.62rem 1.05rem;
    color: var(--sr-white);
    background: var(--sr-primary-bg);
    border: 1px solid rgba(151, 181, 255, 0.24);
    border-radius: 10px;
    box-shadow: 0 6px 18px rgba(40, 88, 183, 0.2), inset 0 1px 0 var(--sr-overlay-soft);
    font-size: 11.5px;
    font-weight: 650;
    letter-spacing: -0.005em;
    transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease, border-color 160ms ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    color: var(--sr-white);
    background: var(--sr-primary-bg-hover);
    border-color: rgba(174, 198, 255, 0.42);
    box-shadow: 0 9px 25px rgba(40, 88, 183, 0.3), inset 0 1px 0 var(--sr-overlay-strong);
    transform: translateY(-1px);
}

.stButton > button:active,
.stDownloadButton > button:active {
    box-shadow: 0 3px 10px rgba(40, 88, 183, 0.2);
    transform: translateY(0);
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
    outline: 2px solid var(--sr-blue-bright);
    outline-offset: 2px;
}

.stButton > button {
    width: 100%;
}

[data-testid="stSidebar"] .stDownloadButton > button {
    width: 100%;
    min-height: 36px;
    padding: 0.48rem 0.7rem;
    color: var(--sr-text-soft);
    background: var(--sr-surface-deep);
    border: 1px solid var(--sr-border-strong);
    box-shadow: none;
    font-size: 10.5px;
    font-weight: 550;
}

[data-testid="stSidebar"] .stDownloadButton > button:hover {
    color: #edf4fd;
    background: var(--sr-surface-raised);
    border-color: var(--sr-border-strong);
    box-shadow: none;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    margin-bottom: 5px;
}

[data-testid="stFileUploaderDropzone"] {
    padding: 15px 12px;
    background: var(--sr-chip-bg);
    border: 1px dashed rgba(128, 153, 185, 0.3);
    border-radius: 11px;
    transition: background 160ms ease, border-color 160ms ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(91, 140, 255, 0.045);
    border-color: rgba(121, 165, 255, 0.5);
}

[data-testid="stFileUploaderDropzone"] * {
    color: var(--sr-muted);
    font-size: 10.5px;
}

[data-testid="stFileUploaderDropzone"] button {
    color: var(--sr-text-soft);
    background: var(--sr-surface-deep);
    border: 1px solid var(--sr-border-strong);
    border-radius: 8px;
    font-size: 10.5px;
}

[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderDropzoneInstructions"] + div {
    color: var(--sr-text-soft);
    background: var(--sr-surface-deep);
    border-radius: 9px;
}

/* Sliders */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: var(--sr-blue-bright);
    border-color: var(--sr-blue-bright);
    box-shadow: 0 0 0 4px rgba(91, 140, 255, 0.12);
}

[data-testid="stSlider"] [data-testid="stTickBar"] {
    color: var(--sr-muted-dim);
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(16, 29, 48, 0.76), rgba(11, 21, 36, 0.72));
    border: 1px solid var(--sr-border);
    border-radius: var(--sr-radius-md);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12), inset 0 1px 0 var(--sr-overlay-faint);
}

[data-testid="stExpander"] {
    background: var(--sr-panel-bg);
    border: 1px solid var(--sr-border);
    border-radius: 12px;
    box-shadow: 0 7px 22px rgba(0, 0, 0, 0.1);
}

[data-testid="stExpander"] details {
    border: 0;
}

[data-testid="stExpander"] summary {
    min-height: 49px;
    padding: 12px 15px;
    color: var(--sr-text-soft);
    border-radius: 11px;
    font-size: 12px;
    font-weight: 600;
}

[data-testid="stExpander"] summary:hover {
    color: var(--sr-white);
    background: rgba(91, 140, 255, 0.035);
}

[data-testid="stExpanderDetails"] {
    padding: 4px 16px 18px;
}

/* ---------- Metrics ---------- */
.sr-metric-card {
    position: relative;
    min-height: 112px;
    margin-bottom: 14px;
    padding: 17px 18px 15px;
    overflow: hidden;
    background: var(--sr-card-bg);
    border: 1px solid var(--sr-border);
    border-radius: 14px;
    box-shadow: 0 9px 24px rgba(0, 0, 0, 0.13), inset 0 1px 0 var(--sr-overlay-faint);
    transition: border-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
}

.sr-metric-card::before {
    position: absolute;
    top: 0;
    right: 0;
    left: 0;
    height: 2px;
    content: "";
    opacity: 0.9;
    background: linear-gradient(90deg, var(--sr-card-accent), transparent 78%);
}

.sr-metric-card::after {
    position: absolute;
    right: -40px;
    bottom: -70px;
    width: 150px;
    height: 150px;
    content: "";
    background: radial-gradient(circle, color-mix(in srgb, var(--sr-card-accent) 10%, transparent), transparent 70%);
    pointer-events: none;
}

.sr-metric-card:hover {
    border-color: rgba(148, 163, 184, 0.27);
    box-shadow: 0 13px 30px rgba(0, 0, 0, 0.19);
    transform: translateY(-2px);
}

.sr-metric-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}

.sr-metric-label {
    overflow: hidden;
    color: var(--sr-muted);
    font-size: 9.5px;
    font-weight: 650;
    letter-spacing: 0.095em;
    text-overflow: ellipsis;
    text-transform: uppercase;
    white-space: nowrap;
}

.sr-metric-dot {
    flex: 0 0 auto;
    width: 7px;
    height: 7px;
    background: var(--sr-card-accent);
    border-radius: 50%;
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--sr-card-accent) 10%, transparent);
}

.sr-metric-value {
    margin-top: 14px;
    overflow-wrap: anywhere;
    color: var(--sr-text);
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(21px, 2vw, 27px);
    font-weight: 600;
    letter-spacing: -0.055em;
    line-height: 1.1;
}

.sr-metric-value span {
    margin-left: 4px;
    color: var(--sr-muted);
    font-family: 'Inter', sans-serif;
    font-size: 10px;
    font-weight: 550;
    letter-spacing: 0;
}

/* ---------- Empty states ---------- */
.sr-empty-state {
    position: relative;
    margin: 1.65rem auto 1rem;
    padding: 42px 28px 36px;
    overflow: hidden;
    text-align: center;
    background: var(--sr-empty-bg);
    border: 1px dashed var(--sr-border-strong);
    border-radius: 17px;
}

.sr-empty-icon {
    display: grid;
    width: 52px;
    height: 52px;
    margin: 0 auto 16px;
    place-items: center;
    color: var(--sr-blue-bright);
    background: linear-gradient(145deg, rgba(91, 140, 255, 0.14), rgba(91, 140, 255, 0.055));
    border: 1px solid rgba(121, 165, 255, 0.19);
    border-radius: 15px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
}

.sr-empty-icon .sr-icon {
    width: 23px;
    height: 23px;
}

.sr-empty-kicker {
    margin-bottom: 7px;
    color: var(--sr-blue-soft);
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.sr-empty-state h3 {
    margin: 0;
    color: var(--sr-text);
    font-size: 18px;
    font-weight: 630;
    letter-spacing: -0.025em;
}

.sr-empty-state p {
    max-width: 500px;
    margin: 9px auto 0;
    color: var(--sr-muted);
    font-size: 12px;
    line-height: 1.7;
}

.sr-empty-steps {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 8px;
    margin-top: 21px;
}

.sr-empty-step {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 10px;
    color: var(--sr-muted);
    background: rgba(18, 33, 53, 0.75);
    border: 1px solid var(--sr-border);
    border-radius: 8px;
    font-size: 10px;
    font-weight: 500;
}

.sr-empty-step b {
    display: grid;
    width: 17px;
    height: 17px;
    place-items: center;
    color: var(--sr-blue-bright);
    background: rgba(91, 140, 255, 0.12);
    border-radius: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 8px;
}

.sr-step-arrow {
    color: var(--sr-muted-dim);
    font-size: 11px;
}

/* ---------- Alerts, data and plots ---------- */
[data-testid="stAlert"] {
    color: var(--sr-text-soft);
    background: rgba(17, 31, 50, 0.8);
    border: 1px solid var(--sr-border-strong);
    border-radius: 11px;
    box-shadow: none;
}

[data-testid="stAlert"] p {
    color: inherit;
    font-size: 12px;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    overflow: hidden;
    border: 1px solid var(--sr-border);
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.1);
}

[data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
    border: 0;
}

[data-testid="stPlotlyChart"] {
    padding: 6px;
    background: var(--sr-chart-bg);
    border: 1px solid var(--sr-border);
    border-radius: 14px;
}

[data-testid="stPlotlyChart"] > div {
    border-radius: 11px;
}

[data-testid="stDownloadButton"] {
    margin: 3px 0 10px;
}

hr {
    border-color: var(--sr-border);
}

/* ---------- Footer ---------- */
.sr-footer {
    position: relative;
    margin-top: 3.2rem;
    padding: 27px 10px 8px;
    border-top: 1px solid var(--sr-border);
    text-align: center;
}

.sr-footer-brand {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    color: var(--sr-muted);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.sr-footer-brand img {
    width: 19px;
    height: 19px;
    object-fit: contain;
}

.sr-footer-brand b {
    color: var(--sr-blue-bright);
    font-weight: 700;
}

.sr-footer-meta {
    margin-top: 9px;
    color: var(--sr-muted-dim);
    font-size: 10px;
    line-height: 1.7;
}

.sr-footer-meta span {
    margin: 0 8px;
    color: var(--sr-muted-dim);
}

/* ---------- Scrollbars, responsiveness and motion ---------- */
::-webkit-scrollbar {
    width: 9px;
    height: 9px;
}

::-webkit-scrollbar-track {
    background: var(--sr-bg);
}

::-webkit-scrollbar-thumb {
    background: var(--sr-muted-dim);
    border: 2px solid var(--sr-bg);
    border-radius: 999px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--sr-muted-dim);
}

@media (max-width: 1100px) {
    .main .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-right: 1.4rem;
        padding-left: 1.4rem;
    }

    .sr-hero-stat {
        padding: 0 15px;
    }

    .sr-hero-project {
        display: none;
    }

    .stTabs [role="tab"] {
        padding: 9px 11px;
        font-size: 11px;
    }
}

@media (max-width: 760px) {
    .main .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 0.9rem 0.8rem 3rem;
    }

    [data-testid="stHeader"] {
        background: var(--sr-header-bg);
    }

    .sr-hero {
        padding: 1.2rem 1.1rem 0;
        border-radius: 17px;
    }

    .sr-logo-frame {
        width: 53px;
        height: 53px;
        border-radius: 14px;
    }

    .sr-logo-frame img {
        width: 41px;
        height: 41px;
    }

    .sr-brand-lockup {
        gap: 12px;
    }

    .sr-hero h1 {
        font-size: 24px;
    }

    .sr-hero-subtitle {
        font-size: 11.5px;
    }

    .sr-hero-side {
        display: none;
    }

    .sr-hero-footer {
        margin-top: 1.15rem;
    }

    .sr-hero-stat {
        padding: 0 11px;
    }

    .sr-hero-stat strong {
        font-size: 13px;
    }

    .sr-hero-stat span {
        font-size: 9px;
    }

    .stTabs [role="tablist"] {
        top: 3.25rem;
        gap: 2px;
        padding: 4px;
        overflow-x: auto;
    }

    .stTabs [role="tab"] {
        flex: 0 0 auto;
        padding: 8px 10px;
        font-size: 10.5px;
    }

    .sr-section-heading {
        align-items: flex-start;
        flex-direction: column;
        gap: 10px;
        margin-top: 1.2rem;
    }

    .sr-section-heading h2 {
        font-size: 19px;
    }

    .sr-project-chip {
        max-width: 100%;
    }

    .sr-empty-state {
        padding: 32px 18px 27px;
    }

    .sr-step-arrow {
        display: none;
    }

    .sr-metric-card {
        min-height: 100px;
        padding: 15px;
    }
}

@media (prefers-reduced-motion: reduce) {
    html {
        scroll-behavior: auto;
    }

    *,
    *::before,
    *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }
}

/* ---------- Primary action emphasis ---------- */
.sr-button-slot {
    height: 27px;
}

[data-testid="stButton"] > button {
    letter-spacing: 0.005em;
}

[data-testid="stBaseButton-primary"] {
    background: linear-gradient(180deg, var(--sr-cyan) 0%, var(--sr-cyan-deep) 100%);
    border-color: rgba(153, 246, 228, 0.34);
    box-shadow: 0 7px 20px rgba(13, 148, 136, 0.24), inset 0 1px 0 var(--sr-overlay-strong);
    color: var(--sr-white);
}

/* ---------- Section titles inside cards ---------- */
[data-testid="stMarkdown"] strong {
    color: var(--sr-text);
}

/* ================= Language, theme and hover help ================= */
.sr-theme-scope {
    display: none;
}

.sr-tip {
    position: fixed;
    z-index: 2147483000;
    max-width: 300px;
    padding: 10px 13px;
    color: var(--sr-text);
    background: var(--sr-surface-solid);
    border: 1px solid var(--sr-border-strong);
    border-radius: 10px;
    box-shadow: var(--sr-shadow);
    font-size: 11.5px;
    font-weight: 450;
    line-height: 1.6;
    letter-spacing: 0;
    text-align: start;
    direction: inherit;
    opacity: 0;
    visibility: hidden;
    transform: translateY(4px);
    transition: opacity 140ms ease, transform 140ms ease, visibility 140ms ease;
    pointer-events: none;
}

.sr-tip.sr-tip-on {
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
}

.sr-tip::after {
    position: absolute;
    left: var(--sr-tip-arrow, 50%);
    width: 8px;
    height: 8px;
    content: "";
    background: var(--sr-surface-solid);
    border: 1px solid var(--sr-border-strong);
    transform: translateX(-50%) rotate(45deg);
}

.sr-tip[data-side="above"]::after {
    bottom: -5px;
    border-top: 0;
    border-left: 0;
}

.sr-tip[data-side="below"]::after {
    top: -5px;
    border-right: 0;
    border-bottom: 0;
}

[data-doc] {
    cursor: help;
}

/* Sidebar controls panel */
.sr-controls {
    display: grid;
    gap: 8px;
    margin: 2px 5px 18px;
    padding: 13px;
    background: var(--sr-card-bg);
    border: 1px solid var(--sr-border);
    border-radius: 13px;
    box-shadow: var(--sr-shadow-soft);
}

.sr-controls-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: var(--sr-muted);
    font-family: 'JetBrains Mono', monospace;
    font-size: 8.5px;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.sr-controls-title i {
    width: 5px;
    height: 5px;
    background: var(--sr-cyan);
    border-radius: 50%;
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--sr-cyan) 16%, transparent);
}

[data-testid="stSidebar"] [data-testid="stToggle"],
[data-testid="stSidebar"] [data-testid="stCheckbox"] {
    margin-bottom: 2px;
}

[data-testid="stSidebar"] [data-testid="stToggle"] label p,
[data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
    color: var(--sr-text-soft);
    font-size: 11.5px;
    font-weight: 550;
}

/* Help hint banner */
.sr-hint {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 1rem;
    padding: 10px 14px;
    color: var(--sr-text-soft);
    background: color-mix(in srgb, var(--sr-blue) 7%, transparent);
    border: 1px solid color-mix(in srgb, var(--sr-blue) 18%, transparent);
    border-radius: 11px;
    font-size: 11.5px;
    line-height: 1.5;
}

.sr-hint .sr-icon {
    width: 16px;
    height: 16px;
    color: var(--sr-blue-bright);
}

.sr-hint b {
    color: var(--sr-text);
    font-weight: 650;
}

/* ================= Right-to-left layout ================= */
html[dir="rtl"] body,
html[dir="rtl"] .stMarkdown,
html[dir="rtl"] [data-testid="stWidgetLabel"],
html[dir="rtl"] [data-testid="stExpander"] summary,
html[dir="rtl"] [data-testid="stAlert"] {
    direction: rtl;
    text-align: right;
}

html[dir="rtl"] .sr-hero,
html[dir="rtl"] .sr-section-heading,
html[dir="rtl"] .sr-empty-state,
html[dir="rtl"] .sr-footer,
html[dir="rtl"] .sr-metric-card,
html[dir="rtl"] .sr-input-group,
html[dir="rtl"] .sr-subsection-title,
html[dir="rtl"] .sr-hint {
    direction: rtl;
    text-align: right;
}

html[dir="rtl"] .sr-brand-lockup,
html[dir="rtl"] .sr-footer-brand,
html[dir="rtl"] .sr-sidebar-brand,
html[dir="rtl"] .sr-empty-step,
html[dir="rtl"] .sr-project-chip,
html[dir="rtl"] .sr-online-badge {
    flex-direction: row-reverse;
}

html[dir="rtl"] .sr-section-heading,
html[dir="rtl"] .sr-hero-main,
html[dir="rtl"] .sr-hero-footer {
    flex-direction: row-reverse;
}

html[dir="rtl"] .sr-subsection-title::before {
    order: 1;
}

html[dir="rtl"] .sr-metric-head {
    flex-direction: row-reverse;
}

html[dir="rtl"] .sr-metric-value {
    direction: ltr;
    text-align: right;
}

html[dir="rtl"] .sr-step-arrow {
    transform: scaleX(-1);
}

html[dir="rtl"] [data-testid="stSidebar"] > div:first-child {
    direction: rtl;
}

html[dir="rtl"] .sr-sidebar-heading,
html[dir="rtl"] .sr-controls-title {
    flex-direction: row-reverse;
}

html[dir="rtl"] .sr-tip {
    text-align: right;
}

html[dir="rtl"] .stTabs [role="tablist"] {
    flex-direction: row-reverse;
}

/* ================= Day-theme fine tuning ================= */
html[data-sr-theme="light"] .sr-hero::before {
    opacity: 0.5;
}

html[data-sr-theme="light"] .sr-hero h1 span {
    background: linear-gradient(100deg, var(--sr-blue) 10%, var(--sr-cyan) 90%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

html[data-sr-theme="light"] .sr-metric-card,
html[data-sr-theme="light"] .sr-hero,
html[data-sr-theme="light"] [data-testid="stExpander"] {
    box-shadow: var(--sr-shadow-soft);
}

html[data-sr-theme="light"] .sr-status-dot {
    box-shadow: 0 0 0 4px rgba(15, 157, 106, 0.14);
}

html[data-sr-theme="light"] .sr-logo-frame img,
html[data-sr-theme="light"] .sr-sidebar-brand-logo img,
html[data-sr-theme="light"] .sr-footer img {
    filter: none;
}

html[dir="rtl"] .sr-tip {
    font-family: 'Inter', 'Segoe UI', Tahoma, sans-serif;
}

/* Arabic typography */
html[dir="rtl"] body,
html[dir="rtl"] .stMarkdown,
html[dir="rtl"] p,
html[dir="rtl"] h1,
html[dir="rtl"] h2,
html[dir="rtl"] h3,
html[dir="rtl"] h4,
html[dir="rtl"] label,
html[dir="rtl"] button {
    font-family: 'Cairo', 'Tajawal', 'Segoe UI', Tahoma, 'Inter', sans-serif;
}

html[dir="rtl"] .sr-eyebrow,
html[dir="rtl"] .sr-section-eyebrow,
html[dir="rtl"] .sr-metric-label,
html[dir="rtl"] .sr-hero-stat span,
html[dir="rtl"] .sr-controls-title,
html[dir="rtl"] .sr-sidebar-heading > span:first-child {
    font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
    letter-spacing: 0;
}
/* ---------- Toggles and segmented controls ---------- */
[data-testid="stToggle"] [data-baseweb="checkbox"] div[role="checkbox"],
[data-testid="stToggle"] [role="switch"] {
    background: color-mix(in srgb, var(--sr-blue) 32%, transparent);
}

[data-testid="stToggle"] [role="switch"][aria-checked="true"] {
    background: var(--sr-primary-bg-active);
    border-color: transparent;
}

[data-testid="stRadio"] > div {
    gap: 6px;
}

[data-testid="stRadio"] label {
    padding: 5px 9px;
    background: var(--sr-surface-deep);
    border: 1px solid var(--sr-border);
    border-radius: 8px;
    transition: background 140ms ease, border-color 140ms ease;
}

[data-testid="stRadio"] label:hover {
    border-color: var(--sr-border-strong);
}

[data-testid="stRadio"] label:has(input:checked) {
    background: color-mix(in srgb, var(--sr-blue) 16%, transparent);
    border-color: color-mix(in srgb, var(--sr-blue) 42%, transparent);
}

[data-testid="stRadio"] label p {
    color: var(--sr-text-soft);
    font-size: 11px;
    font-weight: 600;
}

[data-testid="stRadio"] label:has(input:checked) p {
    color: var(--sr-text);
}
/* ---------- Native chrome icons follow the palette ---------- */
[data-testid="stHeader"] svg,
[data-testid="stToolbar"] svg,
[data-testid="stMainMenu"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg {
    color: var(--sr-text-soft);
    fill: currentColor;
}

[data-testid="stHeader"] button:hover,
[data-testid="stToolbar"] button:hover {
    background: var(--sr-overlay-soft);
    color: var(--sr-text);
}

/* Data grids keep a readable contrast in both appearances */
html[data-sr-theme="light"] [data-testid="stDataFrame"],
html[data-sr-theme="light"] [data-testid="stDataFrameResizable"] {
    filter: invert(0.92) hue-rotate(180deg);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--sr-border);
    border-radius: var(--sr-radius-sm);
    overflow: hidden;
}

/* ================= Icons ================= */
/* If an icon is written as inline <svg> inside an HTML fragment, Streamlit's
   sanitiser drops it (DOMPurify runs with an HTML-only profile) and a broken
   <svg> placeholder can be left behind. Every icon below is therefore a CSS
   mask painted with the current text colour: no markup to sanitise, no
   missing glyph, and one colour token per theme. */
.sr-icon {
    display: inline-block;
    flex: 0 0 auto;
    width: 1em;
    height: 1em;
    background-color: currentColor;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}

.sr-icon-info {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 17h.01M9.8 9a2.2 2.2 0 1 1 3.2 2c-.7.4-1 1-1 1.8'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 17h.01M9.8 9a2.2 2.2 0 1 1 3.2 2c-.7.4-1 1-1 1.8'/%3E%3C/svg%3E");
}

.sr-icon-database {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cellipse cx='12' cy='5' rx='8' ry='3'/%3E%3Cpath d='M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cellipse cx='12' cy='5' rx='8' ry='3'/%3E%3Cpath d='M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6'/%3E%3C/svg%3E");
}

.sr-icon-log {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 19V5M20 19V5M4 7h16M4 17h16M7 15l3-6 3 8 3-10 2 5'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 19V5M20 19V5M4 7h16M4 17h16M7 15l3-6 3 8 3-10 2 5'/%3E%3C/svg%3E");
}

.sr-icon-decline {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 4v16h18M6 8l4 3 4-1 5 7M16 17h3v-3'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 4v16h18M6 8l4 3 4-1 5 7M16 17h3v-3'/%3E%3C/svg%3E");
}

.sr-icon-layer {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7.5 12 3l9 4.5-9 4.5-9-4.5ZM3 12l9 4.5 9-4.5M3 16.5 12 21l9-4.5'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7.5 12 3l9 4.5-9 4.5-9-4.5ZM3 12l9 4.5 9-4.5M3 16.5 12 21l9-4.5'/%3E%3C/svg%3E");
}"""


# ============================================================
# LABELS AND HOVER HELP  (التسميات وشرح التلميحات)
# ============================================================




LANGUAGES = {"en": "English", "ar": "العربية"}

# Every string the interface can show, in both languages.
STRINGS: dict[str, tuple[str, str]] = {
    # ---------- Global chrome ----------
    "app.title": ("Reservoir Atlas", "أطلس المكامن"),
    "app.brand": ("Sirte Oil Company · Reservoir Atlas", "شركة سرت للنفط · أطلس المكامن"),
    "app.headline_1": ("Sirte Reservoir", "منصة مكامن سرت"),
    "app.headline_2": ("Platform", "المتكاملة"),
"app.subtitle": ("Integrated reservoir engineering, petrophysics & production intelligence", "هندسة المكامن وفيزياء الصخور وتحليل الإنتاج في منصة متكاملة"),
    "app.release": ("Atlas release", "إصدار الأطلس"),
"app.ready": ("Workspace ready", "النظام جاهز"),
"app.stat_workspaces": ("Workspaces", "بيئات عمل"),
"app.stat_tools": ("RE tools", "أدوات مكامن"),
"app.stat_ai": ("AI analysis", "تحليل ذكي"),
    "app.active_project": ("Active project", "المشروع الحالي"),
    "app.project_data": ("Project data", "بيانات المشروع"),
    "app.footer_dept": ("Reservoir Engineering Department", "دائرة هندسة المكامن"),
    "app.footer_credit": (
        "Powered by Nasr Balash · Engineering review by Mohsen Ali",
        "تطوير نصر بلاش · مراجعة هندسية محسن علي",
    ),
    "app.field": ("Field", "الحقل"),
    "app.well": ("Well", "البئر"),

    # ---------- Interface controls ----------
    "ui.language": ("Language", "اللغة"),
    "ui.theme": ("Appearance", "المظهر"),
    "ui.theme_dark": ("Night", "ليلي"),
    "ui.theme_light": ("Day", "نهاري"),
"ui.help_on": ("Hover help", "تلميحات الشرح"),
"ui.help_hint": ("Hover over any control to read a short explanation.", "مرّر المؤشر فوق أي عنصر لعرض شرح موجز لوظيفته."),
    "ui.help_badge": ("Hover help", "لمحة سريعة"),
    "ui.dismiss": ("Hide tip", "إخفاء"),
    "ui.sidebar_project": ("Project explorer", "مستكشف المشروع"),
    "ui.ready": ("Ready", "جاهز"),

    # ---------- Sidebar ----------
    "side.project": ("01   Project setup", "01   إعداد المشروع"),
    "side.data": ("02   Data upload", "02   رفع البيانات"),
    "side.economics": ("03   Economics", "03   الاقتصاديات"),
    "side.field_name": ("Field name", "اسم الحقل"),
    "side.field_ph": ("e.g. Raguba", "مثال: راغوبة"),
    "side.well_name": ("Well name", "اسم البئر"),
    "side.well_ph": ("e.g. A-12", "مثال: A-12"),
    "side.production_group": ("A · Production data (OFM)", "أ · بيانات الإنتاج (OFM)"),
"side.log_group": ("B · Well log data", "ب · بيانات تسجيل البئر"),
    "side.production_template": ("Production template", "قالب بيانات الإنتاج"),
"side.log_template": ("Well log template", "قالب تسجيل البئر"),
"side.upload_production": ("Upload production file", "تحميل ملف الإنتاج"),
"side.upload_log": ("Upload well log file", "تحميل ملف تسجيل البئر"),
    "side.oil_price": ("Oil price ($/bbl)", "سعر النفط ($/برميل)"),
"side.opex": ("Well OPEX ($/month)", "نفقات التشغيل الشهرية ($/شهر)"),
    "side.economic_limit": ("Economic limit", "الحد الاقتصادي"),
    "side.footer_dept": ("Reservoir Engineering Department", "دائرة هندسة المكامن"),

    # ---------- Workspace names ----------
"ws.qc": ("Data QC", "فحص جودة البيانات"),
"ws.petro": ("Petrophysics", "فيزياء الصخور"),
"ws.dca": ("Decline Curve", "اضمحلال الإنتاج"),
    "ws.mc": ("Monte Carlo", "مونتي كارلو"),
"ws.pvt": ("PVT Studio", "خصائص الموائع"),
    "ws.relperm": ("RelPerm", "النفاذية النسبية"),
"ws.toolkit": ("RE Toolkit", "حاسبات المكامن"),

    # ---------- Workspace 01: QC ----------
    "qc.eyebrow": ("Data quality", "جودة البيانات"),
"qc.title": ("Production data QC & surveillance", "مراقبة الإنتاج وفحص جودة البيانات"),
"qc.desc": ("Map production columns, validate operating days, and detect rate and ratio anomalies before analysis.", "اربط أعمدة بيانات الإنتاج، وتحقّق من أيام التشغيل، واكشف القيم الشاذة في المعدلات والنسب قبل التحليل."),
    "qc.sub_mapping": ("1 · Map OFM data columns", "1 · ربط أعمدة بيانات OFM"),
    "qc.col_date": ("Date", "التاريخ"),
    "qc.col_hrs": ("On-stream hours (optional)", "ساعات التشغيل (اختياري)"),
    "qc.col_oil": ("Oil rate", "معدل النفط"),
    "qc.col_water": ("Water rate (optional)", "معدل الماء (اختياري)"),
    "qc.col_gas": ("Gas rate (optional)", "معدل الغاز (اختياري)"),
    "qc.run": ("Run QC & diagnostics", "تشغيل الفحص والتشخيص"),
    "qc.kpi_calendar": ("Calendar days", "الأيام التقويمية"),
"qc.kpi_shutin": ("Shut-in days", "أيام التوقف"),
"qc.kpi_errors": ("Filtered errors", "قيم مستبعدة"),
"qc.kpi_valid": ("Valid days", "أيام إنتاج فعّالة"),
"qc.empty_kicker": ("Production workspace", "بيئة الإنتاج"),
    "qc.empty_title": ("Start with your production data", "ابدأ ببيانات الإنتاج"),
"qc.empty_body": ("Upload an OFM export to validate daily rates, identify shut-ins, and generate a complete surveillance dashboard.", "حمّل ملفًا مُصدَّرًا من OFM للتحقق من المعدلات اليومية، وتحديد فترات التوقف، وإنتاج لوحة مراقبة متكاملة."),
    "qc.step1": ("Add project details", "أدخل بيانات المشروع"),
"qc.step2": ("Upload production file", "حمّل ملف الإنتاج"),
    "qc.step3": ("Run QC diagnostics", "شغّل الفحص"),
    "qc.err_mandatory": (
        "Select a valid date and oil-rate column first.",
        "اختر عمود التاريخ وعمود معدل النفط أولاً.",
    ),
    "qc.err_conflict": (
        "A column is mapped to more than one variable. Review the mapping.",
        "أحد الأعمدة مربوط بأكثر من متغير. راجع الربط.",
    ),
    "qc.err_duplicate": (
        "Duplicate column mapping detected.",
        "تم كشف ربط مكرر لأحد الأعمدة.",
    ),
    "qc.err_empty": (
        "No valid production days remain after filtering.",
        "لم تبقَ أيام إنتاج صالحة بعد التصفية.",
    ),

    # ---------- Workspace 02: Petrophysics ----------
"petro.eyebrow": ("Formation evaluation", "تقييم التكوينات"),
"petro.title": ("Advanced petrophysics & log intelligence", "فيزياء صخور متقدمة وتحليل ذكي لتسجيلات الآبار"),
"petro.desc": ("Interpret well logs, quantify net pay, explore lithology crossplots, and apply machine-learning facies analysis.", "فسّر تسجيلات الآبار، واحسب السماكة الصافية المنتجة، واستكشف المخططات التقاطعية للصخارية، وطبّق تحليل السحنات بالتعلم الآلي."),
    "petro.sub_mapping": ("1 · Curve mapping", "1 · ربط المنحنيات"),
    "petro.col_depth": ("Depth *", "العمق *"),
"petro.col_gr": ("Gamma Ray *", "أشعة غاما *"),
    "petro.col_rt": ("Resistivity *", "المقاومية *"),
"petro.col_rhob": ("Density (RHOB)", "الكثافة الكلية (RHOB)"),
"petro.col_nphi": ("Neutron (NPHI)", "مسامية النيوترون (NPHI)"),
"petro.col_dt": ("Sonic (DT)", "زمن العبور الصوتي (DT)"),
"petro.header_expander": ("Well header & curve metadata", "بيانات رأس البئر ووصف المنحنيات"),
"petro.params_expander": ("02   Petrophysical parameters, Archie constants & net-pay cut-offs", "02   معاملات فيزياء الصخور وثوابت آرتشي وحدود قطع الصافي المنتج"),
    "petro.run": ("Run comprehensive evaluation", "تشغيل التقييم الشامل"),
"petro.tab_eval": ("Formation evaluation & 5-track log", "تقييم التكوينات وسجل المسارات الخمسة"),
"petro.tab_xplot": ("Lithology crossplots", "المخططات التقاطعية للصخارية"),
    "petro.tab_ml": ("Machine learning", "التعلم الآلي"),
"petro.zone": ("Target zone depth interval", "المقطع العمقي المستهدف"),
"petro.summary": ("Reservoir & net-pay summary", "ملخص المكمن والسماكة الصافية المنتجة"),
"petro.track": ("5-track composite petrophysical log", "السجل المركب ذو المسارات الخمسة"),
"petro.xplot": ("Petrophysical crossplots · lithology & fluid identification", "مخططات تقاطعية · الصخارية وتحديد الموائع"),
"petro.ml": ("Machine-learning suite · prediction & electrofacies", "حزمة التعلم الآلي · التنبؤ والسحنات الكهربائية"),
"petro.empty_kicker": ("Petrophysics workspace", "بيئة فيزياء الصخور"),
"petro.empty_title": ("Load a well log to begin", "حمّل تسجيل بئر للبدء"),
"petro.empty_body": ("Upload LAS, CSV, or Excel log data to map curves, evaluate reservoir quality, and generate a five-track interpretation.", "ارفع بيانات تسجيل بصيغة LAS أو CSV أو Excel لربط المنحنيات، وتقييم جودة المكمن، وإنتاج تفسير من خمسة مسارات."),
"petro.step1": ("Upload well log", "ارفع تسجيل البئر"),
    "petro.step2": ("Map required curves", "اربط المنحنيات المطلوبة"),
"petro.step3": ("Run evaluation", "شغّل التقييم"),
    "petro.kpi_gross": ("Gross thickness", "السماكة الكلية"),
"petro.kpi_netres": ("Net reservoir", "صافي المكمن"),
    "petro.kpi_netpay": ("Net pay", "الصافي المنتج"),
"petro.kpi_ntg": ("Net-to-gross", "نسبة الصافي إلى الكلي"),
    "petro.kpi_poro": ("Pay avg porosity", "متوسط مسامية الصافي"),
    "petro.kpi_sw": ("Pay avg Sw", "متوسط تشبع الماء"),
"petro.download": ("Download interpreted log results", "تنزيل نتائج التفسير البتروفيزيائي"),

    # ---------- Workspace 03: DCA ----------
"dca.eyebrow": ("Production forecasting", "توقعات الإنتاج"),
"dca.title": ("AI decline-curve analysis", "تحليل اضمحلال الإنتاج بالذكاء الاصطناعي"),
"dca.desc": ("Fit an Arps decline model to production history, forecast future rates, and estimate economic recoverable volume.", "وفّق نموذج آربس للاضمحلال على تاريخ الإنتاج، وتوقّع المعدلات المستقبلية، وقدّر الاحتياطي الاقتصادي القابل للاستخراج."),
    "dca.time_col": ("Time / date column", "عمود الزمن / التاريخ"),
"dca.rate_col": ("Oil rate column (STB/D)", "عمود معدل النفط (STB/D)"),
    "dca.scale": ("Y-axis scale", "مقياس المحور الرأسي"),
    "dca.run": ("Run history matching & forecast", "تشغيل المطابقة والتوقع"),
"dca.kpi_qi": ("Initial rate (qi)", "المعدل الابتدائي qi"),
"dca.kpi_b": ("Decline (b-factor)", "معامل الاضمحلال b"),
"dca.kpi_di": ("Decline rate (di)", "معدل الاضمحلال di"),
"dca.kpi_eur": ("Economic EUR", "الاحتياطي الاقتصادي (EUR)"),
"dca.empty_kicker": ("Forecasting workspace", "بيئة التنبؤ بالإنتاج"),
    "dca.empty_title": ("Build a forecast from production history", "ابنِ توقعًا من تاريخ الإنتاج"),
"dca.empty_body": ("Upload time-series production data to run history matching and project the economic life of the well.", "ارفع بيانات إنتاج زمنية لإجراء مطابقة تاريخ الإنتاج وتقدير العمر الاقتصادي للبئر."),
    "dca.step1": ("Upload production data", "ارفع بيانات الإنتاج"),
    "dca.step2": ("Select rate column", "اختر عمود المعدل"),
    "dca.step3": ("Run forecast", "شغّل التوقع"),
    "dca.err_converge": ("The model did not converge. Check the data range.", "لم يتقارب النموذج. راجع مدى البيانات."),
    "dca.err_insufficient": ("Not enough valid production data.", "بيانات الإنتاج الصالحة غير كافية."),
    "dca.err_unreadable": ("The production file could not be read.", "تعذّرت قراءة ملف الإنتاج."),

    # ---------- Workspace 04: Monte Carlo ----------
"mc.eyebrow": ("Probabilistic volumetrics", "تقدير الحجوم الاحتمالي"),
"mc.title": ("Monte Carlo OOIP assessment", "تقدير النفط الأصلي في الموقع بطريقة مونتي كارلو"),
"mc.desc": ("Combine uncertainty ranges for reservoir properties and quantify proven, probable, and possible oil in place.", "اجمع مجالات عدم اليقين لخصائص المكمن وقدّر النفط الأصلي في الموقع بمستويات الاحتياطي المؤكد والمحتمل والممكن."),
    "mc.area": ("Area (acres)", "المساحة (فدان)"),
    "mc.thickness": ("Net pay thickness (ft)", "سماكة الصافي المنتج (قدم)"),
    "mc.porosity": ("Porosity (%)", "المسامية (%)"),
    "mc.sw": ("Water saturation, Sw (%)", "تشبع الماء Sw (%)"),
    "mc.boi": ("Formation volume factor, Boi", "معامل حجم التكوين Boi"),
"mc.min": ("Min", "الحد الأدنى"),
"mc.ml": ("Most likely", "القيمة الأرجح"),
"mc.max": ("Max", "الحد الأقصى"),
    "mc.run": ("Run Monte Carlo simulation", "تشغيل محاكاة مونتي كارلو"),
    "mc.p90": ("P90 (proven)", "P90 (مؤكد)"),
    "mc.p50": ("P50 (probable)", "P50 (محتمل)"),
"mc.p10": ("P10 (possible)", "P10 (ممكن)"),
"mc.err_order": ("Each minimum must be ≤ most likely ≤ maximum.", "يجب أن يكون الحد الأدنى ≤ الأرجح ≤ الأقصى لكل متغير."),

    # ---------- Workspace 05: PVT ----------
    "pvt.eyebrow": ("Fluid properties", "خصائص الموائع"),
"pvt.title": ("PVT correlation studio", "استوديو خصائص الموائع (PVT)"),
"pvt.desc": ("Calculate black-oil and gas properties against pressure with Standing correlations. Inputs update every chart and table.", "احسب خصائص النفط الأسود والغاز بدلالة الضغط باستخدام علاقات ستاندنج. تتحدّث كل الرسوم والجداول مع كل إدخال."),
"pvt.group_reservoir": ("Reservoir", "المكمن"),
    "pvt.group_oil": ("Oil", "النفط"),
    "pvt.group_gas": ("Gas & water", "الغاز والماء"),
"pvt.p_res": ("Reservoir pressure (psi)", "ضغط المكمن (psi)"),
"pvt.t_res": ("Reservoir temperature (°F)", "حرارة المكمن (°F)"),
    "pvt.api": ("Oil gravity (°API)", "كثافة النفط (°API)"),
"pvt.rsi": ("Initial GOR, Rsi (scf/STB)", "نسبة الغاز المذاب الابتدائية Rsi (scf/STB)"),
"pvt.yg": ("Gas gravity (air = 1)", "الثقل النوعي للغاز (الهواء = 1)"),
    "pvt.co2": ("CO₂ (%)", "ثاني أكسيد الكربون (%)"),
    "pvt.n2": ("N₂ (%)", "النيتروجين (%)"),
    "pvt.h2s": ("H₂S (ppm)", "كبريتيد الهيدروجين (ppm)"),
"pvt.water_cut": ("Water cut (%)", "نسبة الماء المنتج (%)"),
"pvt.kpi_pb": ("Bubble point, Pb (psi)", "ضغط نقطة الفقاعة Pb (psi)"),
    "pvt.kpi_bo": ("Bo at Pb (bbl/STB)", "معامل الحجم Bo عند Pb"),
    "pvt.kpi_mu": ("Oil viscosity at Pb (cP)", "لزوجة النفط عند Pb (cP)"),
"pvt.kpi_z": ("z at reservoir pressure", "معامل الانضغاطية z عند ضغط المكمن"),
    "pvt.sub_oil": ("Oil properties", "خصائص النفط"),
    "pvt.sub_gas": ("Gas properties", "خصائص الغاز"),
    "pvt.sub_table": ("Results table", "جدول النتائج"),
"pvt.download": ("Download PVT CSV", "تنزيل جدول PVT (CSV)"),
    "pvt.download_help": (
        "Download the PVT table for reservoir simulation",
        "تنزيل جدول PVT لاستخدامه في محاكاة المكمن",
    ),

    # ---------- Workspace 06: RelPerm ----------
    "relperm.eyebrow": ("Rock-fluid properties", "خصائص الصخر والمائع"),
"relperm.title": ("Corey relative permeability", "النفاذية النسبية وفق نموذج كوري"),
"relperm.desc": ("Generate drainage relative-permeability curves and export a simulation-ready ECLIPSE SWOF table.", "أنشئ منحنيات النفاذية النسبية للصرف، وصدّر جدول SWOF جاهزًا لمحاكي ECLIPSE."),
"relperm.swc": ("Connate water, Swc", "الماء الكوناتي Swc"),
    "relperm.sor": ("Residual oil, Sorw", "النفط المتبقي Sorw"),
"relperm.nw": ("Water exponent, nw", "أس منحنى الماء nw"),
"relperm.no": ("Oil exponent, no", "أس منحنى النفط no"),
    "relperm.swof": ("ECLIPSE SWOF table", "جدول SWOF لإكليبس"),
"relperm.download": ("Download SWOF CSV", "تنزيل جدول SWOF (CSV)"),
"relperm.download_help": ("Download the SWOF table for reservoir simulation", "تنزيل جدول SWOF لاستخدامه في محاكاة المكمن"),
    "relperm.err": (
        "Swc + Sorw must stay below 1.0.",
        "يجب أن يكون Swc + Sorw أقل من 1.0.",
    ),

    # ---------- Workspace 07: Toolkit ----------
"tk.eyebrow": ("Engineering utilities", "حاسبات هندسية"),
"tk.title": ("Reservoir engineering toolkit", "حزمة حاسبات هندسة المكامن"),
    "tk.desc": (
        "A focused collection of inflow, material-balance, well-test, and fluid-property calculators.",
        "مجموعة مركّزة من حاسبات التدفق الداخل، وموازنة المواد، واختبار الآبار، وخصائص الموائع.",
    ),
"tk.t1": ("Two-phase IPR · Vogel", "منحنى IPR ثنائي الطور · فوغل"),
    "tk.t2": ("Horizontal well productivity · Joshi", "إنتاجية البئر الأفقي · جوشي"),
"tk.t3": ("Nodal analysis · IPR/VLP", "التحليل العقدي · IPR/VLP"),
    "tk.t4": ("Water coning · critical rate", "مخروط الماء · المعدل الحرج"),
    "tk.t5": ("Gas material balance · P/Z", "موازنة مواد الغاز · P/Z"),
"tk.t6": ("Horner build-up test", "اختبار استرجاع الضغط · هورنر"),
    "tk.t7": ("Fractional flow · waterflood", "التدفق الجزئي · الإغراق المائي"),
    "tk.t8": ("Radial flow · Darcy", "التدفق الشعاعي · دارسي"),
"tk.t9": ("Productivity index & AOF", "معامل الإنتاجية والتدفق المفتوح المطلق (AOF)"),
"tk.t10": ("Gas initially in place", "الغاز الأصلي في الموقع (GIIP)"),
"tk.t11": ("API ↔ specific gravity", "التحويل بين °API والثقل النوعي"),

    # ---------- Help content ----------
    "help.project": (
        "Name the field and well so every result, chart and export carries the correct label.",
        "اكتب اسم الحقل والبئر ليظهران على كل نتيجة ورسم وتقرير تُصدّره.",
    ),
"help.upload_production": ("Daily production table (OFM export): date, on-stream hours, oil, water and gas rates. CSV or Excel.", "جدول إنتاج يومي (تصدير OFM): التاريخ، ساعات التشغيل، معدلات النفط والماء والغاز. بصيغة CSV أو Excel."),
"help.upload_log": ("Well log curves (LAS, CSV or Excel): depth, gamma ray, resistivity, and optional density, neutron and sonic.", "منحنيات تسجيل البئر (LAS أو CSV أو Excel): العمق، أشعة غاما، المقاومية، واختياريًا الكثافة والنيوترون والصوتي."),
"help.economics": ("Oil price and monthly operating cost set the economic limit that ends the forecast life.", "سعر النفط ونفقات التشغيل الشهرية يحددان الحد الاقتصادي الذي ينتهي عنده العمر الاقتصادي للتوقع."),
    "help.qc_date": ("Column holding the production date. Required.", "العمود الذي يحمل تاريخ الإنتاج. مطلوب."),
    "help.qc_hours": (
        "Hours the well actually flowed. Left blank, every day is assumed to be 24 hours.",
        "عدد الساعات التي أنتج فيها البئر فعلًا. إن تُرك فارغًا يُفترض 24 ساعة لكل يوم.",
    ),
    "help.qc_oil": ("Oil rate column, normalized to a full day using on-stream hours.", "عمود معدل النفط، يُعاد تنسيبه إلى يوم كامل بحسب ساعات التشغيل."),
"help.qc_water": ("Optional water rate, used for water cut and WOR.", "معدل الماء اختياريًا، يُستخدم لحساب نسبة الماء ونسبة الماء إلى النفط (WOR)."),
"help.qc_gas": ("Optional gas rate, used for the gas-oil ratio.", "معدل الغاز اختياريًا، يُستخدم لحساب نسبة الغاز إلى النفط (GOR)."),
    "help.qc_run": (
        "Filters shut-ins, negative and partial days, then draws the surveillance dashboard.",
        "يستبعد أيام الإغلاق والقيم السالبة والأيام الجزئية، ثم يرسم لوحة المراقبة.",
    ),
    "help.petro_depth": ("Depth column in feet or metres; must increase downward.", "عمود العمق بالقدم أو المتر؛ يجب أن يتزايد مع العمق."),
"help.petro_gr": ("Gamma ray, used for shale volume and lithology.", "أشعة غاما، تُستخدم لحساب حجم السجيل وتحديد الصخارية."),
    "help.petro_rt": ("Deep resistivity, used for water saturation with Archie.", "المقاومية العميقة، تُستخدم لتشبع الماء بمعادلة آرتشي."),
    "help.petro_rhob": ("Bulk density log, used for density porosity.", "جس الكثافة الحجمية، يُستخدم لمسامية الكثافة."),
    "help.petro_nphi": ("Neutron porosity log, combined with density for lithology.", "جس مسامية النيوترون، يُدمج مع الكثافة لتحديد الصخارية."),
    "help.petro_dt": ("Sonic transit time, used for the Wyllie porosity.", "زمن عبور الموجة الصوتية، يُستخدم لمسامية ويلي."),
"help.petro_params": ("Archie constants and cut-offs decide which intervals count as net reservoir and net pay.", "ثوابت آرتشي وحدود القطع تحدد المقاطع التي تُحتسب صافي مكمن وصافي منتج."),
"help.petro_run": ("Computes Vshale, porosity, Sw, net pay and the five-track log.", "يحسب حجم السجيل والمسامية وتشبع الماء والسماكة الصافية المنتجة والسجل ذا المسارات الخمسة."),
    "help.petro_zone": ("Restrict the evaluation to the interval of interest.", "احصر التقييم في المقطع محل الاهتمام."),
    "help.dca_time": ("Column with the production date or time step.", "العمود الذي يحمل تاريخ الإنتاج أو رقم الخطوة الزمنية."),
    "help.dca_rate": ("Oil rate column used to fit the decline.", "عمود معدل النفط المستخدم في توفيق منحنى الانحدار."),
    "help.dca_scale": ("Log scale makes the exponential tail easier to judge.", "المقياس اللوغاريتمي يسهّل الحكم على ذيل الانحدار."),
"help.dca_run": ("Fits the Arps model and projects rates to the economic limit.", "يوفّق نموذج آربس ويُسقط المعدلات حتى الوصول إلى الحد الاقتصادي."),
    "help.mc_input": (
        "Triangular distribution described by a minimum, a most-likely and a maximum value.",
        "توزيع مثلثي يوصف بقيمة دنيا وأرجح وقصوى.",
    ),
    "help.mc_run": ("Draws 10,000 cases and reports P90, P50 and P10 oil in place.", "ينفّذ 10,000 حالة ويعرض P90 وP50 وP10 للنفط في الموقع."),
    "help.pvt_p_res": ("Current reservoir pressure; sets the z-factor and the pressure range.", "ضغط الخزان الحالي؛ يحدد معامل z ومدى الضغط."),
    "help.pvt_t_res": ("Reservoir temperature in °F; drives bubble point and viscosity.", "حرارة الخزان بالفهرنهايت؛ تؤثر على ضغط الفقاعة واللزوجة."),
    "help.pvt_api": ("Oil gravity in °API; lower API means heavier oil.", "كثافة النفط بـ API؛ القيمة الأقل تعني نفطًا أثقل."),
    "help.pvt_rsi": ("Solution gas-oil ratio at the initial pressure.", "نسبة الغاز المذاب إلى النفط عند الضغط الابتدائي."),
    "help.pvt_yg": ("Gas specific gravity relative to air (= 1.0).", "الكثافة النوعية للغاز مقارنة بالهواء (= 1.0)."),
    "help.pvt_water_cut": ("Produced water percentage, used for the composite fluid properties.", "نسبة الماء المنتج، تُستخدم لخصائص المائع المركّب."),
    "help.relperm_swc": ("Water saturation held in the pores at irreducible conditions.", "تشبع الماء المحتجز في المسام عند الحالة غير القابلة للتصريف."),
    "help.relperm_sor": ("Oil left behind after waterflooding.", "النفط المتبقي بعد الإغراق المائي."),
"help.relperm_nw": ("Corey exponent shaping the water curve; higher is more oil-wet.", "أس كوري الذي يحدد شكل منحنى الماء؛ كلما زاد زاد ميل الصخر للنفط."),
    "help.relperm_no": ("Corey exponent shaping the oil curve.", "أس كوري الذي يحدد شكل منحنى النفط."),
    "help.tk_vogel": ("Predicts inflow for a solution-gas-drive well below bubble point.", "يتوقع التدفق الداخل لبئر بدفع الغاز المذاب تحت ضغط الفقاعة."),
    "help.tk_joshi": ("Steady-state productivity of a horizontal well.", "الإنتاجية المستقرة لبئر أفقي."),
    "help.tk_nodal": ("Finds the operating point where inflow meets outflow.", "يحدد نقطة التشغيل التي يتقاطع فيها التدفق الداخل مع الخارج."),
    "help.tk_cone": ("Rate below which water coning is avoided.", "المعدل الذي تحته لا يتكوّن مخروط ماء."),
    "help.tk_pz": ("Straight-line P/Z plot to estimate original gas in place.", "مخطط P/Z الخطي لتقدير الغاز الأصلي في الموقع."),
    "help.tk_horner": ("Build-up analysis to derive permeability and skin.", "تحليل بناء الضغط لاستخراج النفاذية وعامل القشرة."),
    "help.tk_fw": ("Water-cut trend versus saturation for a waterflood.", "اتجاه نسبة الماء مقابل التشبع في الإغراق المائي."),
    "help.tk_darcy": ("Radial steady-state inflow with skin.", "التدفق الشعاعي المستقر مع عامل القشرة."),
    "help.tk_pi": ("Productivity index and absolute open flow from one test point.", "معامل الإنتاجية والتدفق المفتوح المطلق من نقطة اختبار واحدة."),
    "help.tk_giip": ("Volumetric gas initially in place from area, thickness and Bgi.", "الغاز الأصلي الحجمي من المساحة والسماكة ومعامل Bgi."),
    "help.tk_api": ("Converts between API gravity and specific gravity.", "يحوّل بين كثافة API والكثافة النوعية."),
    "help.language": ("Switch the whole interface between Arabic and English.", "بدّل واجهة التطبيق بالكامل بين العربية والإنجليزية."),
    "help.theme": ("Switch between the night and day appearance.", "بدّل المظهر بين الليلي والنهاري."),
    "help.help_toggle": ("Show a short hover card for every control.", "أظهر بطاقة شرح مختصرة عند المرور على أي عنصر."),

    # ---------- Added labels (v2.1) ----------
    "title": ("Sirte Reservoir Atlas", "أطلس مكامن سرت"),
    "petro.err_zone": ("The selected depth interval has no valid data.", "المقطع المحدد لا يحتوي بيانات صالحة."),
"petro.info_porosity": ("No porosity log found; porosity is estimated from a clean-sand baseline.", "لا يوجد تسجيل مسامية؛ تُقدَّر المسامية من خط أساس للحجر الرملي النظيف."),
    "petro.info_xplot": (
        "Map both density (RHOB) and neutron (NPHI) to unlock the neutron-density crossplot.",
        "اربط الكثافة (RHOB) والنيوترون (NPHI) لفتح مخطط النيوترون-كثافة.",
    ),
"petro.ml1": ("01 · Synthetic log prediction · Random Forest", "01 · التنبؤ بالتسجيل الصناعي · الغابة العشوائية"),
"petro.ml2": ("02 · Electrofacies clustering · K-Means", "02 · تصنيف السحنات الكهربائية · K-Means"),
"petro.ml_target": ("Target curve to predict / fill gaps", "المنحنى المستهدف للتنبؤ أو سدّ الفجوات"),
"petro.ml_train": ("Train model & predict curve", "تدريب النموذج والتنبؤ بالمنحنى"),
    "petro.ml_ok": ("Model trained. Training accuracy", "تم تدريب النموذج. دقة التدريب"),
    "petro.ml_rows": ("Not enough overlapping valid rows to train the model.", "الصفوف الصالحة المتداخلة غير كافية لتدريب النموذج."),
"petro.ml_curves": ("Map at least two valid curves to use log prediction.", "اربط منحنيين صالحين على الأقل لاستخدام التنبؤ بالتسجيل."),
    "petro.facies_n": ("Number of electrofacies (clusters)", "عدد السحنات الكهربائية (العناقيد)"),
    "petro.facies_run": ("Classify electrofacies", "صنّف السحنات"),
    "petro.facies_ok": ("Classified {n} depth points into {k} electrofacies.", "صُنّفت {n} نقطة عمق إلى {k} سحنة كهربائية."),
    "petro.facies_rows": ("Not enough depth points for clustering.", "نقاط العمق غير كافية للتجميع."),
"petro.map_warn": ("Map depth, gamma ray and resistivity first.", "اربط العمق وأشعة غاما والمقاومية أولًا."),
    "help.petro_ml_target": (
        "Curve the model will learn to predict, using the other curves as inputs.",
        "المنحنى الذي سيتعلم النموذج التنبؤ به باستخدام المنحنيات الأخرى كمدخلات.",
    ),
    "help.petro_ml_train": (
        "Trains a Random Forest on the overlapping intervals and fills the gaps.",
        "يدرّب غابة عشوائية على المقاطع المتداخلة ويملأ الفراغات.",
    ),
    "help.petro_facies_n": (
        "How many electrofacies groups the clustering should look for.",
        "عدد مجموعات السحنات التي يبحث عنها التجميع.",
    ),
    "help.petro_facies_run": (
        "Groups depth points with similar log response into electrofacies.",
        "يجمع نقاط العمق المتشابهة في استجابة الجس إلى سحنات كهربائية.",
    ),
"help.petro_rho_ma": ("Grain density: 2.65 sandstone, 2.71 limestone, 2.87 dolomite.", "كثافة الحبيبات: 2.65 للحجر الرملي، 2.71 للحجر الجيري، 2.87 للدولومايت."),
    "help.petro_rho_fl": ("Density of the fluid filling the pores, usually 1.0 for water.", "كثافة المائع في المسام، عادة 1.0 للماء."),
    "help.petro_rw": ("Resistivity of the formation water at reservoir temperature.", "مقاومية ماء التكوين عند حرارة الخزان."),
"help.petro_archie": ("Archie parameters: a is tortuosity, m cementation, n saturation. Defaults suit clean sandstone.", "ثوابت آرتشي: a معامل التعوج، m أس التلاحم، n أس التشبع. القيم الافتراضية مناسبة للحجر الرملي النظيف."),
"help.petro_cutoffs": ("Intervals outside these cut-offs are excluded from net reservoir and net pay.", "تُستبعد المقاطع الخارجة عن حدود القطع هذه من صافي المكمن والصافي المنتج."),
    "petro.err_requirements": (
        "Petrophysics libraries are missing. Install `petrolib`, `lasio` and `scikit-learn` from requirements.txt.",
        "مكتبات البتروفيزياء غير مثبّتة. ثبّت `petrolib` و`lasio` و`scikit-learn` من ملف المتطلبات.",
    ),

    # ---------- Toolkit labels ----------
"tk.pr": ("Reservoir pressure, Pr (psi)", "ضغط المكمن Pr (psi)"),
"tk.pr_psi": ("Reservoir pressure (psi)", "ضغط المكمن (psi)"),
"tk.pb": ("Bubble point, Pb (psi)", "ضغط نقطة الفقاعة Pb (psi)"),
    "tk.test_rate": ("Test rate (STB/D)", "معدل الاختبار (برميل/يوم)"),
"tk.pwf": ("Test Pwf (psi)", "ضغط قاع البئر أثناء الاختبار (psi)"),
    "tk.fbhp": ("Flowing bottom-hole pressure (psi)", "ضغط قاع البئر المتدفق (psi)"),
    "tk.pwf_bh": ("Bottom-hole pressure (psi)", "ضغط قاع البئر (psi)"),
    "tk.kh": ("Horizontal permeability (md)", "النفاذية الأفقية (md)"),
    "tk.kv": ("Vertical permeability (md)", "النفاذية الرأسية (md)"),
    "tk.perm": ("Permeability (md)", "النفاذية (md)"),
"tk.height": ("Reservoir height (ft)", "سماكة المكمن (قدم)"),
"tk.h_length": ("Horizontal length (ft)", "الطول الأفقي للبئر (قدم)"),
    "tk.re": ("Drainage radius (ft)", "نصف قطر الصرف (قدم)"),
    "tk.rw": ("Wellbore radius (ft)", "نصف قطر البئر (قدم)"),
    "tk.visc": ("Viscosity (cP)", "اللزوجة (cP)"),
"tk.drawdown": ("Drawdown dP (psi)", "انخفاض الضغط dP (psi)"),
    "tk.pi": ("Productivity index, J", "معامل الإنتاجية J"),
    "tk.thp": ("Tubing head pressure (psi)", "ضغط رأس الأنابيب (psi)"),
    "tk.tvd": ("True vertical depth (ft)", "العمق الرأسي الحقيقي (قدم)"),
    "tk.oil_thick": ("Oil column thickness (ft)", "سماكة عمود النفط (قدم)"),
    "tk.perf": ("Perforated interval (ft)", "المقطع المثقّب (قدم)"),
    "tk.drho": ("Density difference (g/cc)", "فرق الكثافة (g/cc)"),
    "tk.rate": ("Flow rate (STB/D)", "معدل التدفق (برميل/يوم)"),
    "tk.bo": ("Formation volume factor, Bo", "معامل حجم التكوين Bo"),
    "tk.bo_rb": ("Bo (rb/STB)", "Bo (rb/STB)"),
"tk.net_pay": ("Net pay (ft)", "السماكة الصافية المنتجة (قدم)"),
"tk.slope": ("Horner slope m (psi/cycle)", "ميل خط هورنر m (psi/دورة)"),
    "tk.p1hr": ("Pressure at 1 hour (psi)", "الضغط عند ساعة واحدة (psi)"),
    "tk.mu_oil": ("Oil viscosity (cP)", "لزوجة النفط (cP)"),
    "tk.mu_water": ("Water viscosity (cP)", "لزوجة الماء (cP)"),
"tk.skin": ("Skin factor", "معامل القشرة (Skin)"),
    "tk.area": ("Area (acres)", "المساحة (فدان)"),
    "tk.thick_ft": ("Thickness (ft)", "السماكة (قدم)"),
    "tk.poro": ("Porosity (%)", "المسامية (%)"),
    "tk.sw": ("Water saturation (%)", "تشبع الماء (%)"),
    "tk.bgi": ("Bgi (rcf/scf)", "Bgi (rcf/scf)"),
    "tk.api": ("Oil gravity (°API)", "كثافة النفط (°API)"),
"tk.run_vogel": ("Generate IPR curve", "إنشاء منحنى IPR"),
    "tk.run_joshi": ("Calculate flow rates", "احسب معدلات التدفق"),
"tk.run_nodal": ("Plot nodal analysis", "إنشاء التحليل العقدي"),
    "tk.run_cone": ("Calculate critical rate", "احسب المعدل الحرج"),
    "tk.run_pz": ("Calculate OGIP", "احسب الغاز الأصلي"),
    "tk.run_horner": ("Calculate permeability", "احسب النفاذية"),
    "tk.run_fw": ("Plot fractional flow", "ارسم التدفق الجزئي"),
    "tk.run_darcy": ("Calculate flow rate", "احسب معدل التدفق"),
    "tk.run_pi": ("Calculate PI", "احسب معامل الإنتاجية"),
    "tk.run_giip": ("Calculate GIIP", "احسب الغاز الأصلي"),
    "tk.qh": ("Horizontal rate", "المعدل الأفقي"),
    "tk.qv": ("Vertical rate", "المعدل الرأسي"),
    "tk.multiplier": ("Productivity multiplier", "مضاعف الإنتاجية"),
    "tk.cone_result": (
        "Critical oil rate for {tag}: {q} STB/D",
        "المعدل الحرج للنفط في {tag}: {q} برميل/يوم",
    ),
    "tk.err_data": ("Check the table values and try again.", "راجع قيم الجدول وحاول مرة أخرى."),
    "dca.per_month": ("/mo", "/شهر"),

    # ---------- Petrophysics parameters ----------
"petro.vsh_method": ("Vshale method", "طريقة حساب حجم السجيل (Vsh)"),
    "petro.por_method": ("Porosity method", "طريقة حساب المسامية"),
"petro.rho_ma": ("Matrix density (g/cc)", "كثافة الحبيبات (g/cc)"),
"petro.rho_fl": ("Fluid density (g/cc)", "كثافة المائع المسامي (g/cc)"),
"petro.rw": ("Water resistivity, Rw (ohm.m)", "مقاومية ماء التكوين Rw (ohm·m)"),
    "petro.archie_a": ("Tortuosity factor, a", "معامل التعوج a"),
"petro.archie_m": ("Cementation exponent, m", "أس التلاحم m"),
    "petro.archie_n": ("Saturation exponent, n", "أس التشبع n"),
"petro.cut_vsh": ("Max Vshale cut-off", "حد القطع الأعلى لحجم السجيل"),
"petro.cut_poro": ("Min porosity cut-off", "حد القطع الأدنى للمسامية"),
"petro.cut_sw": ("Max Sw cut-off", "حد القطع الأعلى لتشبع الماء"),
}


def t(key: str, lang: str = "en") -> str:
    """Return the label for ``key`` in the selected language."""
    pair = STRINGS.get(key)
    if pair is None:
        return key
    return pair[1] if lang == "ar" else pair[0]


def is_rtl(lang: str) -> bool:
    return lang == "ar"


def doc_attr(text: str, lang: str) -> str:
    """Escape a tooltip for use inside a ``data-doc`` attribute."""
    return escape(text, quote=True)

# ============================================================
# UI COMPONENTS  (مكوّنات الواجهة)
# ============================================================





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
    literal ``<svg>`` tags. ``st.html`` injects the fragment as real HTML.

    Its sanitiser runs an HTML-only DOMPurify profile, which drops inline SVG
    elements. Icons are therefore painted with CSS masks (``.sr-icon-*``) and
    never travel through markup. Keep fragments free of ``<svg>`` children.
    """
    st.html(body)


def load_theme(theme: str = "dark") -> None:
    """Inject the stylesheet for the selected appearance."""
    theme = "light" if theme == "light" else "dark"
    base_css = _sanitize_style(THEME_CSS)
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
            <i class="sr-icon sr-icon-info" aria-hidden="true"></i>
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
                <i class="sr-icon sr-icon-layer" aria-hidden="true"></i>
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
    "database": "sr-icon-database",
    "log": "sr-icon-log",
    "decline": "sr-icon-decline",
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
            <div class="sr-empty-icon"><i class="sr-icon {_EMPTY_ICONS.get(icon, _EMPTY_ICONS["database"])}" aria-hidden="true"></i></div>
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

# ============================================================
# APPLICATION  (التطبيق)
# ============================================================



# محاولة استيراد مكتبات البتروفيزياء
try:
    from petrolib.workflow import Quanti
    import lasio
    PETROLIB_AVAILABLE = True
except ImportError:
    PETROLIB_AVAILABLE = False

# ================= 1. PAGE CONFIG & ADVANCED UI/UX =================
st.set_page_config(
    page_title="Sirte Reservoir Atlas",
    page_icon=str(APP_ROOT / "logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

if "sr_lang" not in st.session_state:
    st.session_state.sr_lang = "en"
if "sr_theme" not in st.session_state:
    st.session_state.sr_theme = "dark"

lang = st.session_state.sr_lang
theme = st.session_state.sr_theme
rtl = is_rtl(lang)

load_theme(theme)
configure_plot_theme(theme)
set_document_state(lang, theme)


def tr(key: str) -> str:
    """Short alias for the bilingual label lookup."""
    return t(key, lang)


def chart_label(en: str, ar: str) -> str:
    """Return an axis, legend or title label for the active language."""
    return ar if lang == "ar" else en


def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""


logo_b64 = get_base64_image(APP_ROOT / "logo.png")


def format_plot_pvt(fig, title, y_title):
    fig.update_layout(
        title=title,
        xaxis_title=chart_label("Pressure · psi", "الضغط · psi"),
        yaxis_title=y_title,
        height=320,
        margin=dict(l=54, r=22, t=64, b=46),
        showlegend=False,
    )
    return fig


def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

# ================= 2. SMART DATA READERS =================
def smart_read_ofm(uploaded_file):
    try:
        uploaded_file.seek(0)
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
            
        df.dropna(how='all', inplace=True)
        df.dropna(how='all', axis=1, inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        header_idx = -1
        for i in range(min(15, len(df))):
            row_vals = [str(val).lower() for val in df.iloc[i].values]
            if any(key in val for val in row_vals for key in ['date', 'oil', 'rate', 'qo', 'time', 'stb']):
                header_idx = i
                break
                
        if header_idx != -1:
            df.columns = df.iloc[header_idx]
            df = df.iloc[header_idx+1:]
            df.reset_index(drop=True, inplace=True)
            
        df = df.loc[:, df.columns.notna()]
        return df
    except Exception:
        return None

def read_log_data(uploaded_file):
    """دالة قراءة بيانات البئر تدعم ملفات LAS، CSV، و Excel"""
    try:
        uploaded_file.seek(0)
        file_name = uploaded_file.name.lower()
        if file_name.endswith('.las'):
            bytes_data = uploaded_file.read().decode('utf-8', errors='replace')
            las = lasio.read(bytes_data)
            df = las.df()
            df.reset_index(inplace=True)
            return df
        elif file_name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        elif file_name.endswith(('.xls', '.xlsx')):
            return pd.read_excel(uploaded_file)
        else:
            return None
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

# ================= 3. DATA QC & SURVEILLANCE FUNCTIONS =================
def hampel_filter(series, window=15, k=4.0):
    med = series.rolling(window, center=True, min_periods=5).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=5).median()
    sigma = 1.4826 * mad.clip(lower=series.abs().median() * 0.01)
    return (series - med).abs() > k * sigma

def perform_data_qc(df, date_col, hrs_col, oil_col, water_col, gas_col, min_hrs=2, max_hrs=24):
    df = df.copy()
    for col in [hrs_col, oil_col, water_col, gas_col]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col).set_index(date_col, drop=False)
    
    total_days = len(df)
    df['shut_in'] = df[hrs_col] == 0
    df['partial_lt_min'] = (df[hrs_col] > 0) & (df[hrs_col] < min_hrs)
    df['hrs_gt_24'] = df[hrs_col] > max_hrs
    df['neg_volume'] = (df[[oil_col, water_col, gas_col]] < 0).any(axis=1)
    
    valid_mask = ((df[hrs_col] > min_hrs) & (df[oil_col] > 0) & ~df['neg_volume'])
    df_valid = df[valid_mask].copy()
    
    qc_summary = {
        'Total Calendar Days': total_days,
        'Shut-in Days': df['shut_in'].sum(),
        'Partial Days (< 2 hrs)': df['partial_lt_min'].sum(),
        'Negative Volumes': df['neg_volume'].sum(),
        'Valid Producing Days': len(df_valid)
    }
    return df_valid, qc_summary

def calculate_surveillance_metrics(df, hrs_col, oil_col, water_col, gas_col, roll_window='30D'):
    p = df.copy()
    h = p[hrs_col].clip(upper=24)
    p['q_o'] = p[oil_col] / h * 24
    p['q_w'] = p[water_col] / h * 24
    p['q_g'] = p[gas_col] / h * 24
    p['WC'] = p['q_w'] / (p['q_o'] + p['q_w'].replace(0, 1e-9))
    p['WOR'] = p['q_w'] / p['q_o'].replace(0, 1e-9)
    p['GOR'] = p['q_g'] / p['q_o'].replace(0, 1e-9)
    p['Np'] = p[oil_col].cumsum()
    p['out_GOR'] = hampel_filter(p['GOR'])
    p['out_WC'] = hampel_filter(p['WC'])
    sm = p[['q_o', 'q_w', 'WC', 'WOR', 'GOR']].rolling(roll_window, center=True, min_periods=5).median()
    return p, sm

def create_surveillance_dashboard(p, sm):
    fig = make_subplots(
        rows=2, cols=2, 
        subplot_titles=(chart_label("Oil Rate (Normalized)", "معدل النفط (مطبَّع)"), chart_label("Water Cut & WOR", "نسبة الماء ونسبة WOR"), chart_label("Gas Oil Ratio (GOR)", "نسبة الغاز إلى النفط (GOR)"), chart_label("Cumulative Oil (Np)", "النفط التراكمي (Np)")),
        vertical_spacing=0.15, horizontal_spacing=0.1,
        specs=[[{"secondary_y": False}, {"secondary_y": True}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(go.Scatter(x=p.index, y=p['q_o'], mode='markers', name=chart_label('Daily Oil', 'النفط اليومي'), marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['q_o'], mode='lines', name=chart_label('Oil Trend (30d)', 'اتجاه النفط (30 يومًا)'), line=dict(color='#3DCD6F', width=2)), row=1, col=1)
    fig.update_yaxes(type="log", title_text=chart_label("Oil Rate (STB/D)", "معدل النفط (bbl/d)"), row=1, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['WC']*100, mode='markers', name=chart_label('Daily WC', 'نسبة الماء اليومية'), marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WC']*100, mode='lines', name=chart_label('WC Trend (30d)', 'اتجاه نسبة الماء (30 يومًا)'), line=dict(color='#60a5fa', width=2)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WOR'], mode='lines', name=chart_label('WOR Trend', 'اتجاه WOR'), line=dict(color='#FF2FB0', width=1.5, dash='dash')), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text=chart_label("Water Cut (%)", "نسبة الماء (%)"), range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text=chart_label("WOR (bbl/STB)", "نسبة الماء إلى النفط (bbl/STB)"), range=[-2, 2], row=1, col=2, secondary_y=True)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['GOR'], mode='markers', name=chart_label('Daily GOR', 'نسبة الغاز إلى النفط اليومية'), marker=dict(color='gray', size=4, opacity=0.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['GOR'], mode='lines', name=chart_label('GOR Trend (30d)', 'اتجاه GOR (30 يومًا)'), line=dict(color='#FFA500', width=2)), row=2, col=1)
    outliers = p[p['out_GOR']]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers['GOR'], mode='markers', name=chart_label('GOR Outliers', 'قيم GOR الشاذة'), marker=dict(color='#fb7185', symbol='x', size=6)), row=2, col=1)
    fig.update_yaxes(title_text=chart_label("GOR (scf/STB)", "نسبة الغاز إلى النفط (scf/STB)"), row=2, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['Np'], mode='lines', name=chart_label('Cumulative Oil', 'النفط التراكمي'), line=dict(color='#6d9cff', width=2), fill='tozeroy'), row=2, col=2)
    fig.update_yaxes(title_text=chart_label("Np (STB)", "الإنتاج التراكمي (STB)"), row=2, col=2)
    
    fig.update_layout(height=700, template='sirte', hovermode='x unified', title_text=chart_label("Performance Diagnostics", "تشخيص أداء الإنتاج"), showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# ================= 4. HEADER & SIDEBAR =================
render_sidebar_brand(logo_b64, lang)

with st.sidebar.container():
    html_block('<div class="sr-controls"><div class="sr-controls-title"><span>'
                + tr("ui.language") + ' · ' + tr("ui.theme") + '</span><i></i></div></div>')
    ctrl_lang, ctrl_theme = st.columns(2)
    lang_key = ctrl_lang.radio(
        tr("ui.language"), list(LANGUAGES.keys()),
        format_func=lambda code: LANGUAGES[code],
        index=list(LANGUAGES).index(lang),
        horizontal=True, key="ctrl_lang", **doc_kwargs(t("help.language", lang)),
    )
    theme_key = ctrl_theme.radio(
        tr("ui.theme"), ["dark", "light"],
        format_func=lambda mode: tr("ui.theme_dark") if mode == "dark" else tr("ui.theme_light"),
        index=0 if theme == "dark" else 1,
        horizontal=True, key="ctrl_theme", **doc_kwargs(t("help.theme", lang)),
    )
    help_on = st.sidebar.toggle(
        tr("ui.help_on"), value=st.session_state.get("sr_help", True),
        key="ctrl_help", **doc_kwargs(t("help.help_toggle", lang)),
    )

if lang_key != lang or theme_key != theme or help_on != st.session_state.get("sr_help", True):
    st.session_state.sr_lang = lang_key
    st.session_state.sr_theme = theme_key
    st.session_state.sr_help = help_on
    st.rerun()

with st.sidebar.expander(tr("side.project"), expanded=True):
    field_name = st.text_input(tr("side.field_name"), value="", placeholder=tr("side.field_ph"))
    well_name = st.text_input(tr("side.well_name"), value="", placeholder=tr("side.well_ph"))
    
    report_tag = (
        f"{tr('app.field')}: {field_name} · {tr('app.well')}: {well_name}"
        if field_name and well_name
        else f"{field_name}{well_name}"
        if field_name or well_name
        else tr("app.project_data")
    )

@st.cache_data
def get_template_csv():
    df_temp = pd.DataFrame({
        "Date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "On-Stream Hrs": [24, 24, 24],
        "Oil Rate (STB/D)": [1500.0, 1485.5, 1470.0],
        "Water Rate (STB/D)": [200.0, 210.0, 215.0],
        "Gas Rate (Mscf/D)": [500.0, 495.0, 490.0]
    })
    return df_temp.to_csv(index=False).encode('utf-8')

@st.cache_data
def get_log_template_csv():
    df_temp = pd.DataFrame({
        "DEPTH": [3000.0, 3000.5, 3001.0],
        "GR": [45.2, 46.1, 44.8],
        "RT": [10.5, 11.2, 10.8],
        "RHOB": [2.25, 2.26, 2.24],
        "NPHI": [0.15, 0.14, 0.16]
    })
    return df_temp.to_csv(index=False).encode('utf-8')
    
with st.sidebar.expander(tr("side.data"), expanded=True):
    html_block(f"<div class=\"sr-sidebar-section-label\">{tr('side.production_group')}</div>")
    st.download_button(
        label=tr("side.production_template"), data=get_template_csv(),
        file_name="Production_Template.csv", mime="text/csv",
        **doc_kwargs(t("help.upload_production", lang)),
    )
    prod_file = st.file_uploader(
        tr("side.upload_production"), type=['csv', 'xlsx'], key="prod_upload",
        **doc_kwargs(t("help.upload_production", lang)),
    )
    
    html_block("<div class=\"sr-sidebar-divider\"></div>")
    html_block(f"<div class=\"sr-sidebar-section-label\">{tr('side.log_group')}</div>")
    st.download_button(
        label=tr("side.log_template"), data=get_log_template_csv(),
        file_name="WellLog_Template.csv", mime="text/csv",
        **doc_kwargs(t("help.upload_log", lang)),
    )
    log_file = st.file_uploader(
        tr("side.upload_log"), type=['las', 'csv', 'xlsx'], key="log_upload",
        **doc_kwargs(t("help.upload_log", lang)),
    )

with st.sidebar.expander(tr("side.economics"), expanded=False):
    oil_price = st.number_input(tr("side.oil_price"), value=65.0, **doc_kwargs(t("help.economics", lang)))
    opex_monthly = st.number_input(tr("side.opex"), value=15000.0, **doc_kwargs(t("help.economics", lang)))
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    html_block(
        f"<div class=\"sr-cutoff\"><span>{tr('side.economic_limit')}</span>"
        f"<strong>{economic_limit:.1f}</strong><small>STB/D</small></div>",
    )

st.sidebar.html(
    f"<div class=\"sr-sidebar-foot\">Sirte Oil Company<br>{tr('side.footer_dept')}</div>",
)

# TABS CONFIGURATION (7 TABS)
render_hero(logo_b64, report_tag, lang)
if st.session_state.get("sr_help", True):
    render_help_hint(lang)

tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "01  " + tr("ws.qc"),
    "02  " + tr("ws.petro"),
    "03  " + tr("ws.dca"),
    "04  " + tr("ws.mc"),
    "05  " + tr("ws.pvt"),
    "06  " + tr("ws.relperm"),
    "07  " + tr("ws.toolkit"),
])

# ================= TAB QC =================
with tab_qc:
    section_header(
        "01", tr("qc.eyebrow"),
        tr("qc.title"),
        tr("qc.desc"),
        report_tag, lang,
    )
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None and not df_qc.empty:
            subsection_title(tr("qc.sub_mapping"))
            
            cols = ["None"] + list(df_qc.columns)
            t_idx, h_idx, o_idx, w_idx, g_idx = 0, 0, 0, 0, 0
            
            for i, col in enumerate(df_qc.columns, start=1):
                c_str = str(col).lower()
                if t_idx == 0 and any(x in c_str for x in ['date', 'time', 'month', 'year']): t_idx = i
                elif h_idx == 0 and any(x in c_str for x in ['hour', 'hrs', 'on_stream', 'uptime', 'days']): h_idx = i
                elif o_idx == 0 and any(x in c_str for x in ['oil', 'qo', 'bbl', 'stb']): o_idx = i
                elif w_idx == 0 and any(x in c_str for x in ['water', 'qw', 'wat']): w_idx = i
                elif g_idx == 0 and any(x in c_str for x in ['gas', 'qg', 'mcf']): g_idx = i

            c1, c2, c3 = st.columns(3, gap="medium")
            date_col = c1.selectbox(tr("qc.col_date"), cols, index=t_idx, key="qc_date",
                                    **doc_kwargs(t("help.qc_date", lang)))
            hrs_col = c2.selectbox(tr("qc.col_hrs"), cols, index=h_idx, key="qc_hrs",
                                   **doc_kwargs(t("help.qc_hours", lang)))
            oil_col = c3.selectbox(tr("qc.col_oil"), cols, index=o_idx, key="qc_oil",
                                   **doc_kwargs(t("help.qc_oil", lang)))
            c4, c5, c6 = st.columns(3, gap="medium")
            water_col = c4.selectbox(tr("qc.col_water"), cols, index=w_idx, key="qc_wat",
                                     **doc_kwargs(t("help.qc_water", lang)))
            gas_col = c5.selectbox(tr("qc.col_gas"), cols, index=g_idx, key="qc_gas",
                                   **doc_kwargs(t("help.qc_gas", lang)))
            action_col = c6
            with action_col:
                html_block("<div class='sr-button-slot'></div>")
                run_qc = st.button(tr("qc.run"), key="run_qc", type="primary",
                                   **doc_kwargs(t("help.qc_run", lang)))
            
            if run_qc:
                mapped_vars = [col for col in [hrs_col, oil_col, water_col, gas_col] if col != "None"]
                if date_col == "None" or oil_col == "None":
                    st.error(tr("qc.err_mandatory"))
                elif date_col in mapped_vars:
                    st.error(f"{tr('qc.err_conflict')} ({date_col})")
                elif len(mapped_vars) != len(set(mapped_vars)):
                    st.error(tr("qc.err_duplicate"))
                else:
                    try:
                        df_process = df_qc.copy()
                        if hrs_col == "None":
                            df_process['Assumed_Hrs'] = 24
                            hrs_col = 'Assumed_Hrs'
                        if water_col == "None":
                            df_process['Assumed_Water'] = 0
                            water_col = 'Assumed_Water'
                        if gas_col == "None":
                            df_process['Assumed_Gas'] = 0
                            gas_col = 'Assumed_Gas'

                        df_valid, qc_audit = perform_data_qc(df_process, date_col, hrs_col, oil_col, water_col, gas_col)
                        
                        m1, m2, m3, m4 = st.columns(4)
                        m1.html(metric_card(tr("qc.kpi_calendar"), f"{qc_audit['Total Calendar Days']:,}", "", "#8b949e"))
                        m2.html(metric_card(tr("qc.kpi_shutin"), f"{qc_audit['Shut-in Days']:,}", "", "#fb7185"))
                        m3.html(metric_card(tr("qc.kpi_errors"), f"{qc_audit['Negative Volumes'] + qc_audit['Partial Days (< 2 hrs)']:,}", "", "#fbbf24"))
                        m4.html(metric_card(tr("qc.kpi_valid"), f"{qc_audit['Valid Producing Days']:,}", "", "#34d399"))
                        
                        if not df_valid.empty:
                            p_data, sm_data = calculate_surveillance_metrics(df_valid, hrs_col, oil_col, water_col, gas_col)
                            fig_dashboard = create_surveillance_dashboard(p_data, sm_data)
                            plotly_chart(fig_dashboard)
                        else:
                            st.error(tr("qc.err_empty"))
                    except Exception as e:
                        st.error(f"{e}")
    else:
        empty_state(
            "database", tr("qc.empty_kicker"),
            tr("qc.empty_title"),
            tr("qc.empty_body"),
            (tr("qc.step1"), tr("qc.step2"), tr("qc.step3")),
        )

# ================= TAB PETROPHYSICS =================
with tab_petro:
    section_header(
        "02", tr("petro.eyebrow"),
        tr("petro.title"),
        tr("petro.desc"),
        report_tag, lang,
    )
    if not PETROLIB_AVAILABLE:
        st.error(tr("petro.err_requirements"))
    else:
        if log_file:
            # قراءة الملف مع الاحتفاظ بمعلومات الـ LAS Header إن وجدت
            las_header_info = {}
            try:
                if log_file.name.lower().endswith('.las'):
                    log_file.seek(0)
                    raw_las = lasio.read(log_file.read().decode('utf-8', errors='replace'))
                    df_log = raw_las.df().reset_index()
                    for item in raw_las.well:
                        las_header_info[item.mnemonic] = f"{item.value} ({item.descr})"
                else:
                    log_file.seek(0)
                    df_log = read_log_data(log_file)
            except Exception as e:
                st.error(f"Error reading log file: {e}")
                df_log = None

            if df_log is not None and not df_log.empty:
                # 1. عرض معلومات رأس البئر (LAS Header) في قائمة قابلة للطي
                if las_header_info:
                    with st.expander(tr("petro.header_expander"), expanded=False):
                        h_cols = st.columns(3)
                        items = list(las_header_info.items())
                        for idx, (k, v) in enumerate(items[:9]):
                            h_cols[idx % 3].markdown(f"**{k}:** `{v}`")

                # 2. ربط المنحنيات (Curve Mapping)
                subsection_title(tr("petro.sub_mapping"))
                cols_log = ["None"] + list(df_log.columns)
                
                d_idx, gr_idx, rt_idx, rhob_idx, nphi_idx, dt_idx = 0, 0, 0, 0, 0, 0
                for i, col in enumerate(df_log.columns, start=1):
                    c = str(col).lower()
                    if d_idx == 0 and any(x in c for x in ['dept', 'depth', 'md', 'tvd']): d_idx = i
                    elif gr_idx == 0 and any(x in c for x in ['gr', 'gamma', 'sgr', 'cgr']): gr_idx = i
                    elif rt_idx == 0 and any(x in c for x in ['rt', 'res', 'lld', 'ild', 'rd', 'atr', 'deep']): rt_idx = i
                    elif rhob_idx == 0 and any(x in c for x in ['rhob', 'rhoz', 'den', 'zden', 'bden']): rhob_idx = i
                    elif nphi_idx == 0 and any(x in c for x in ['nphi', 'tnph', 'neu', 'cnc', 'npor', 'cnl']): nphi_idx = i
                    elif dt_idx == 0 and any(x in c for x in ['dt', 'ac', 'sonic', 'dtc']): dt_idx = i

                c1, c2, c3, c4, c5, c6 = st.columns(6, gap="medium")
                depth_col = c1.selectbox(tr("petro.col_depth"), cols_log, index=d_idx, key="p_dept",
                                         label_visibility="visible", **doc_kwargs(t("help.petro_depth", lang)))
                gr_col = c2.selectbox(tr("petro.col_gr"), cols_log, index=gr_idx, key="p_gr",
                                      **doc_kwargs(t("help.petro_gr", lang)))
                rt_col = c3.selectbox(tr("petro.col_rt"), cols_log, index=rt_idx, key="p_rt",
                                      **doc_kwargs(t("help.petro_rt", lang)))
                rhob_col = c4.selectbox(tr("petro.col_rhob"), cols_log, index=rhob_idx, key="p_rhob",
                                        **doc_kwargs(t("help.petro_rhob", lang)))
                nphi_col = c5.selectbox(tr("petro.col_nphi"), cols_log, index=nphi_idx, key="p_nphi",
                                        **doc_kwargs(t("help.petro_nphi", lang)))
                dt_col = c6.selectbox(tr("petro.col_dt"), cols_log, index=dt_idx, key="p_dt",
                                      **doc_kwargs(t("help.petro_dt", lang)))

                # 3. إعدادات التقييم البتروفيزيائي ونقاط القطع
                with st.expander(tr("petro.params_expander"), expanded=True):
                    p1, p2, p3, p4 = st.columns(4)
                    vsh_method = p1.selectbox(tr("petro.vsh_method"), ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"],
                                              **doc_kwargs(t("help.petro_params", lang)))
                    por_method = p2.selectbox(tr("petro.por_method"), ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"],
                                              **doc_kwargs(t("help.petro_params", lang)))
                    rho_ma = p3.number_input(tr("petro.rho_ma"), value=2.65, step=0.01,
                                             **doc_kwargs(t("help.petro_rho_ma", lang)))
                    rho_fl = p4.number_input(tr("petro.rho_fl"), value=1.00, step=0.05,
                                             **doc_kwargs(t("help.petro_rho_fl", lang)))

                    a1, a2, a3, a4 = st.columns(4)
                    rw_val = a1.number_input(tr("petro.rw"), value=0.05, step=0.01, format="%.3f",
                                             **doc_kwargs(t("help.petro_rw", lang)))
                    archie_a = a2.number_input(tr("petro.archie_a"), value=1.0, step=0.1,
                                               **doc_kwargs(t("help.petro_archie", lang)))
                    archie_m = a3.number_input(tr("petro.archie_m"), value=2.0, step=0.1,
                                               **doc_kwargs(t("help.petro_archie", lang)))
                    archie_n = a4.number_input(tr("petro.archie_n"), value=2.0, step=0.1,
                                               **doc_kwargs(t("help.petro_archie", lang)))

                    cut1, cut2, cut3 = st.columns(3)
                    vsh_cut = cut1.slider(tr("petro.cut_vsh"), 0.10, 0.80, 0.40, 0.05,
                                          **doc_kwargs(t("help.petro_cutoffs", lang)))
                    por_cut = cut2.slider(tr("petro.cut_poro"), 0.03, 0.30, 0.10, 0.01,
                                          **doc_kwargs(t("help.petro_cutoffs", lang)))
                    sw_cut = cut3.slider(tr("petro.cut_sw"), 0.20, 0.90, 0.50, 0.05,
                                         **doc_kwargs(t("help.petro_cutoffs", lang)))

                # تقسيم العرض إلى تبويبات فرعية احترافية
                sub_eval, sub_xplot, sub_ml = st.tabs([
                    tr("petro.tab_eval"),
                    tr("petro.tab_xplot"),
                    tr("petro.tab_ml"),
                ])

                # تنظيف البيانات الأساسي
                df_work = df_log.copy()
                df_work.replace([-999.25, -999, -9999], np.nan, inplace=True)
                if depth_col != "None" and gr_col != "None" and rt_col != "None":
                    for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col, dt_col]:
                        if col != "None" and col in df_work.columns:
                            df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
                    df_work = df_work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col).reset_index(drop=True)

                    # اختيار نطاق العمق (Zone Interval)
                    min_d, max_d = float(df_work[depth_col].min()), float(df_work[depth_col].max())
                    z_range = st.slider(tr("petro.zone"), min_d, max_d, (min_d, max_d),
                                        **doc_kwargs(t("help.petro_zone", lang)))
                    df_zone = df_work[(df_work[depth_col] >= z_range[0]) & (df_work[depth_col] <= z_range[1])].copy()

                    # ---------------- SUB-TAB 1: EVALUATION & 5-TRACK LOG ----------------
                    with sub_eval:
                        if st.button(tr("petro.run"), type="primary",
                                    **doc_kwargs(t("help.petro_run", lang))):
                            if df_zone.empty:
                                st.error(tr("petro.err_zone"))
                            else:
                                # 1. حساب Vshale
                                gr_min, gr_max = df_zone[gr_col].quantile(0.05), df_zone[gr_col].quantile(0.95)
                                igr = np.clip((df_zone[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                                if vsh_method == "Larionov (Tertiary)":
                                    df_zone['VSH'] = 0.083 * (2**(3.7 * igr) - 1)
                                elif vsh_method == "Larionov (Older Rocks)":
                                    df_zone['VSH'] = 0.33 * (2**(2 * igr) - 1)
                                elif vsh_method == "Clavier":
                                    df_zone['VSH'] = 1.7 - np.sqrt(3.38 - (igr + 0.7)**2)
                                elif vsh_method == "Steiber":
                                    df_zone['VSH'] = igr / (3 - 2 * igr)
                                else:
                                    df_zone['VSH'] = igr
                                df_zone['VSH'] = np.clip(df_zone['VSH'], 0, 1)

                                # 2. حساب Porosity (PHIT & PHIE)
                                has_rhob = rhob_col != "None" and df_zone[rhob_col].notna().sum() > 5
                                has_nphi = nphi_col != "None" and df_zone[nphi_col].notna().sum() > 5
                                has_dt = dt_col != "None" and df_zone[dt_col].notna().sum() > 5

                                if por_method == "Density" and has_rhob:
                                    df_zone['PHIT'] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                elif por_method == "Neutron-Density (RMS)" and has_rhob and has_nphi:
                                    phid = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                    phin = np.clip(df_zone[nphi_col], 0.001, 0.45)
                                    df_zone['PHIT'] = np.sqrt((phid**2 + phin**2) / 2)
                                elif por_method == "Sonic (Wyllie)" and has_dt:
                                    df_zone['PHIT'] = np.clip((df_zone[dt_col] - 55.5) / (189.0 - 55.5), 0.001, 0.45)
                                elif has_rhob:
                                    df_zone['PHIT'] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                else:
                                    # تقدير أولي في حال غياب مسجلات المسامية
                                    df_zone['PHIT'] = np.clip(0.22 * (1 - df_zone['VSH']), 0.01, 0.35)
                                    st.info(tr("petro.info_porosity"))

                                phish = 0.08
                                df_zone['PHIE'] = np.clip(df_zone['PHIT'] - (df_zone['VSH'] * phish), 0.001, 0.45)

                                # 3. حساب Water Saturation (Archie)
                                rt_clean = df_zone[rt_col].clip(lower=0.01)
                                sw_archie = ((archie_a * rw_val) / ((df_zone['PHIE']**archie_m) * rt_clean))**(1 / archie_n)
                                df_zone['SW'] = np.clip(sw_archie, 0.0, 1.0)

                                # 4. تحديد Net Pay & Net Reservoir Flags
                                df_zone['NET_RES'] = ((df_zone['VSH'] <= vsh_cut) & (df_zone['PHIE'] >= por_cut)).astype(int)
                                df_zone['NET_PAY'] = ((df_zone['NET_RES'] == 1) & (df_zone['SW'] <= sw_cut)).astype(int)

                                step = np.median(np.diff(df_zone[depth_col])) if len(df_zone) > 1 else 0.5
                                gross_thick = z_range[1] - z_range[0]
                                net_res_thick = df_zone['NET_RES'].sum() * step
                                net_pay_thick = df_zone['NET_PAY'].sum() * step
                                ntg = (net_pay_thick / gross_thick * 100) if gross_thick > 0 else 0

                                pay_df = df_zone[df_zone['NET_PAY'] == 1]
                                avg_por = pay_df['PHIE'].mean() * 100 if not pay_df.empty else 0
                                avg_sw = pay_df['SW'].mean() * 100 if not pay_df.empty else 0
                                avg_vsh = pay_df['VSH'].mean() * 100 if not pay_df.empty else 0

                                # عرض البطاقات الهندسية (Pay Summary Cards)
                                subsection_title(tr("petro.summary"))
                                m1, m2, m3, m4, m5, m6 = st.columns(6)
                                m1.html(metric_card(tr("petro.kpi_gross"), f"{gross_thick:.1f}", "ft/m", "#8b949e"))
                                m2.html(metric_card(tr("petro.kpi_netres"), f"{net_res_thick:.1f}", "ft/m", "#6d9cff"))
                                m3.html(metric_card(tr("petro.kpi_netpay"), f"{net_pay_thick:.1f}", "ft/m", "#34d399"))
                                m4.html(metric_card(tr("petro.kpi_ntg"), f"{ntg:.1f}", "%", "#fbbf24"))
                                m5.html(metric_card(tr("petro.kpi_poro"), f"{avg_por:.1f}", "%", "#34d399"))
                                m6.html(metric_card(tr("petro.kpi_sw"), f"{avg_sw:.1f}", "%", "#fb7185"))

                                # زر تصدير نتائج التقييم (CSV)
                                export_cols = [depth_col, gr_col, rt_col, 'VSH', 'PHIT', 'PHIE', 'SW', 'NET_RES', 'NET_PAY']
                                st.download_button(
                                    label=tr("petro.download"),
                                    data=df_zone[export_cols].to_csv(index=False).encode('utf-8'),
                                    file_name=f"Petrophysics_Eval_{well_name if well_name else 'Well'}.csv",
                                    mime="text/csv"
                                )

                                # رسم 5 مسارات متكاملة (5-Track Composite Plot)
                                subsection_title(tr("petro.track"))
                                fig_5 = make_subplots(
                                    rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02,
                                    column_widths=[0.20, 0.18, 0.22, 0.22, 0.18],
                                    subplot_titles=(chart_label("GR", "أشعة غاما (GR)"), chart_label("Vshale", "حجم السجيل"), chart_label("Resistivity (RT)", "المقاومية (RT)"), chart_label("Porosity (PHIE)", "المسامية الفعالة (PHIE)"), chart_label("Sw & Net Pay", "تشبع الماء والصافي المنتج"))
                                )

                                # Track 1: GR
                                fig_5.add_trace(go.Scatter(x=df_zone[gr_col], y=df_zone[depth_col], name=chart_label("GR", "أشعة غاما (GR)"), line=dict(color="#34d399", width=1.5)), row=1, col=1)
                                fig_5.add_vline(x=gr_min, line_dash="dot", line_color="yellow", row=1, col=1)
                                fig_5.add_vline(x=gr_max, line_dash="dot", line_color="gray", row=1, col=1)

                                # Track 2: Vshale
                                fig_5.add_trace(go.Scatter(x=df_zone['VSH'], y=df_zone[depth_col], name=chart_label("Vshale", "حجم السجيل"), fill='tozerox', fillcolor='rgba(210, 153, 34, 0.3)', line=dict(color="#fbbf24", width=1.5)), row=1, col=2)
                                fig_5.add_vline(x=vsh_cut, line_dash="dash", line_color="#fb7185", row=1, col=2)
                                fig_5.update_xaxes(range=[0, 1], row=1, col=2)

                                # Track 3: Resistivity (Log)
                                fig_5.add_trace(go.Scatter(x=df_zone[rt_col], y=df_zone[depth_col], name=chart_label("RT", "المقاومية (RT)"), line=dict(color="#fb7185", width=1.5)), row=1, col=3)
                                fig_5.update_xaxes(type="log", row=1, col=3)

                                # Track 4: Porosity
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIT'], y=df_zone[depth_col], name=chart_label("PHIT", "المسامية الكلية (PHIT)"), line=dict(color="#8b949e", width=1, dash='dot')), row=1, col=4)
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIE'], y=df_zone[depth_col], name=chart_label("PHIE", "المسامية الفعالة (PHIE)"), fill='tozerox', fillcolor='rgba(88, 166, 255, 0.3)', line=dict(color="#6d9cff", width=1.5)), row=1, col=4)
                                fig_5.add_vline(x=por_cut, line_dash="dash", line_color="#fb7185", row=1, col=4)
                                fig_5.update_xaxes(range=[0.4, 0], row=1, col=4)

                                # Track 5: Sw & Net Pay Flag
                                fig_5.add_trace(go.Scatter(x=df_zone['SW'], y=df_zone[depth_col], name=chart_label("Sw", "تشبع الماء (Sw)"), fill='tozerox', fillcolor='rgba(79, 163, 255, 0.35)', line=dict(color="#60a5fa", width=1.5)), row=1, col=5)
                                fig_5.add_trace(go.Scatter(x=df_zone['NET_PAY'], y=df_zone[depth_col], name=chart_label("Net Pay Flag", "مؤشر الصافي المنتج"), fill='tozerox', fillcolor='rgba(63, 185, 80, 0.45)', line=dict(color="#34d399", width=0.5)), row=1, col=5)
                                fig_5.add_vline(x=sw_cut, line_dash="dash", line_color="#fb7185", row=1, col=5)
                                fig_5.update_xaxes(range=[1, 0], row=1, col=5)

                                fig_5.update_yaxes(autorange="reversed", title_text=chart_label("Depth", "العمق"))
                                fig_5.update_layout(height=850, template="sirte", hovermode="y unified", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', legend=dict(orientation="h", y=1.05))
                                plotly_chart(fig_5)

                    # ---------------- SUB-TAB 2: CROSSPLOTS ----------------
                    with sub_xplot:
                        subsection_title(tr("petro.xplot"))
                        xp1, xp2 = st.columns(2)
                        with xp1:
                            if rhob_col != "None" and nphi_col != "None":
                                fig_nd = go.Figure(data=go.Scatter(
                                    x=df_zone[nphi_col], y=df_zone[rhob_col], mode='markers',
                                    marker=dict(size=6, color=df_zone[gr_col], colorscale='Viridis', showscale=True, colorbar=dict(title=chart_label("GR", "أشعة غاما (GR)"))),
                                    text=df_zone[depth_col], hovertemplate="NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<br>Depth: %{text}"
                                ))
                                fig_nd.update_yaxes(autorange="reversed", title_text=chart_label("Bulk Density RHOB (g/cc)", "الكثافة الكلية RHOB (g/cc)"))
                                fig_nd.update_xaxes(title_text=chart_label("Neutron Porosity NPHI (v/v)", "مسامية النيوترون NPHI (v/v)"))
                                fig_nd.update_layout(title=chart_label("Neutron-Density Crossplot (Colored by GR)", "مخطط تقاطعي للنيوترون والكثافة (ملوّن بأشعة غاما)"), height=450, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                plotly_chart(fig_nd)
                            else:
                                st.info(tr("petro.info_xplot"))

                        with xp2:
                            # Pickett Plot (Log RT vs Log Porosity proxy or GR vs RT)
                            fig_gr_rt = go.Figure(data=go.Scatter(
                                x=df_zone[gr_col], y=df_zone[rt_col], mode='markers',
                                marker=dict(size=6, color=df_zone[depth_col], colorscale='Plasma', showscale=True, colorbar=dict(title=chart_label("Depth", "العمق"))),
                            ))
                            fig_gr_rt.update_yaxes(type="log", title_text=chart_label("Resistivity RT (ohm.m)", "المقاومية RT (ohm·m)"))
                            fig_gr_rt.update_xaxes(title_text=chart_label("Gamma Ray GR (API)", "أشعة غاما GR (API)"))
                            fig_gr_rt.update_layout(title=chart_label("GR vs Resistivity Diagnostic Plot", "مخطط تشخيصي لأشعة غاما مقابل المقاومية"), height=450, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                            plotly_chart(fig_gr_rt)

                    # ---------------- SUB-TAB 3: MACHINE LEARNING ----------------
                    with sub_ml:
                        subsection_title(tr("petro.ml"))
                        from sklearn.ensemble import RandomForestRegressor
                        from sklearn.cluster import KMeans
                        from sklearn.preprocessing import StandardScaler
                        from sklearn.metrics import r2_score

                        ml_col1, ml_col2 = st.columns(2)

                        # 1. التنبؤ بسجل مفقود أو تكميل الفجوات (Synthetic Log Prediction)
                        with ml_col1:
                            html_block(f"**{tr('petro.ml1')}**")
                            avail_curves = [c for c in [gr_col, rt_col, rhob_col, nphi_col, dt_col] if c != "None" and c in df_work.columns]
                            if len(avail_curves) >= 2:
                                target_curve = st.selectbox(
                                    tr("petro.ml_target"), avail_curves, index=len(avail_curves)-1,
                                    **doc_kwargs(t("help.petro_ml_target", lang)),
                                )
                                feature_curves = [c for c in avail_curves if c != target_curve]
                                
                                if st.button(tr("petro.ml_train"), **doc_kwargs(t("help.petro_ml_train", lang))):
                                    df_ml = df_work[[depth_col] + avail_curves].copy()
                                    train_df = df_ml.dropna(subset=avail_curves)
                                    
                                    if len(train_df) > 20:
                                        X_train = train_df[feature_curves]
                                        y_train = train_df[target_curve]
                                        
                                        rf = RandomForestRegressor(n_estimators=100, random_state=42)
                                        rf.fit(X_train, y_train)
                                        
                                        r2 = r2_score(y_train, rf.predict(X_train))
                                        valid_pred_rows = df_ml.dropna(subset=feature_curves).copy()
                                        valid_pred_rows['Predicted'] = rf.predict(valid_pred_rows[feature_curves])
                                        
                                        st.success(f"{tr('petro.ml_ok')} R² = **{r2:.3f}**")
                                        
                                        fig_ml = go.Figure()
                                        fig_ml.add_trace(go.Scatter(x=train_df[target_curve], y=train_df[depth_col], name=f"Actual {target_curve}", line=dict(color="#6d9cff", width=1.5)))
                                        fig_ml.add_trace(go.Scatter(x=valid_pred_rows['Predicted'], y=valid_pred_rows[depth_col], name=f"AI Predicted {target_curve}", line=dict(color="#fb7185", width=1.5, dash='dash')))
                                        fig_ml.update_yaxes(autorange="reversed", title_text=chart_label("Depth", "العمق"))
                                        fig_ml.update_layout(title=chart_label(f"AI Synthetic Log: {target_curve}", f"التسجيل الصناعي الذكي: {target_curve}"), height=500, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                        plotly_chart(fig_ml)
                                    else:
                                        st.warning(tr("petro.ml_rows"))
                            else:
                                st.info(tr("petro.ml_curves"))

                        # 2. التصنيف الآلي للسحنات (Electrofacies Clustering - KMeans)
                        with ml_col2:
                            st.html(f"**{tr('petro.ml2')}**")
                            n_facies = st.slider(tr("petro.facies_n"), 2, 6, 4,
                                                 **doc_kwargs(t("help.petro_facies_n", lang)))
                            if st.button(tr("petro.facies_run"), **doc_kwargs(t("help.petro_facies_run", lang))):
                                cluster_df = df_zone[[depth_col] + avail_curves].dropna().copy()
                                if len(cluster_df) > 10:
                                    scaler = StandardScaler()
                                    X_scaled = scaler.fit_transform(cluster_df[avail_curves])
                                    
                                    kmeans = KMeans(n_clusters=n_facies, random_state=42, n_init=10)
                                    cluster_df['Facies'] = kmeans.fit_predict(X_scaled) + 1
                                    
                                    st.success(tr("petro.facies_ok").format(n=f"{len(cluster_df):,}", k=n_facies))
                                    
                                    fig_fac = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.6, 0.4], subplot_titles=(chart_label("GR Response", "استجابة أشعة غاما"), chart_label("AI Electrofacies", "السحنات الكهربائية الذكية")))
                                    fig_fac.add_trace(go.Scatter(x=cluster_df[gr_col], y=cluster_df[depth_col], name=chart_label("GR", "أشعة غاما (GR)"), line=dict(color="#34d399")), row=1, col=1)
                                    fig_fac.add_trace(go.Bar(x=np.ones(len(cluster_df)), y=cluster_df[depth_col], orientation='h', marker=dict(color=cluster_df['Facies'], colorscale='Turbo'), name=chart_label("Facies", "السحنة")), row=1, col=2)
                                    fig_fac.update_yaxes(autorange="reversed", title_text=chart_label("Depth", "العمق"))
                                    fig_fac.update_layout(height=500, template="sirte", showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                    plotly_chart(fig_fac)
                                else:
                                    st.warning(tr("petro.facies_rows"))
                else:
                    st.warning(tr("petro.map_warn"))
        else:
            empty_state(
                "log", tr("petro.empty_kicker"),
                tr("petro.empty_title"),
                tr("petro.empty_body"),
                (tr("petro.step1"), tr("petro.step2"), tr("petro.step3")),
            )
# ================= TAB 1: AI-DCA =================
with tab1:
    section_header(
        "03", tr("dca.eyebrow"),
        tr("dca.title"),
        tr("dca.desc"),
        report_tag, lang,
    )
    if prod_file:
        df = smart_read_ofm(prod_file)
        if df is not None and not df.empty:
            time_idx, rate_idx = 0, min(1, len(df.columns)-1)
            for i, col in enumerate(df.columns):
                c_str = str(col).lower()
                if any(x in c_str for x in ['date', 'time', 'month', 'year']): time_idx = i
                if any(x in c_str for x in ['oil', 'rate', 'qo', 'stb', 'prod']): rate_idx = i

            c1, c2, c3 = st.columns(3)
            time_col = c1.selectbox(tr("dca.time_col"), df.columns, index=time_idx, key="dca_time",
                                    **doc_kwargs(t("help.dca_time", lang)))
            rate_col = c2.selectbox(tr("dca.rate_col"), df.columns, index=rate_idx, key="dca_rate",
                                    **doc_kwargs(t("help.dca_rate", lang)))
            plot_type = c3.selectbox(tr("dca.scale"), ["Logarithmic", "Linear"], key="dca_scale",
                                     **doc_kwargs(t("help.dca_scale", lang)))
            
            st.markdown("<br>")
            if st.button(tr("dca.run"), key="run_dca", type="primary",
                         **doc_kwargs(t("help.dca_run", lang))):
                q_data_raw = pd.to_numeric(df[rate_col], errors='coerce').fillna(0).values
                t_data_raw = np.arange(1, len(q_data_raw) + 1)
                valid_mask = q_data_raw > 0
                q_valid = q_data_raw[valid_mask]
                t_valid = t_data_raw[valid_mask]
                
                if len(q_valid) > 3:
                    try:
                        qi_guess = np.max(q_valid)
                        bounds = ([qi_guess * 0.1, 0, 0.0001], [qi_guess * 2.0, 2.0, 1.0])
                        popt, _ = curve_fit(arps_equation, t_valid, q_valid, bounds=bounds)
                        qi_opt, b_opt, di_opt = popt
                        t_forecast = np.arange(1, max(t_valid) + 120)
                        q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)
                        
                        eco_mask = q_forecast >= economic_limit
                        t_eco = t_forecast[eco_mask]
                        q_eco = q_forecast[eco_mask]
                        eur_eco = np.trapezoid(q_eco, t_eco) * 30.4 if len(t_eco) > 0 else 0
                        
                        html_block("<br>")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.html(metric_card(tr("dca.kpi_qi"), f"{qi_opt:.0f}", "STB/D", "#6d9cff"))
                        m2.html(metric_card(tr("dca.kpi_b"), f"{b_opt:.2f}", "", "#34d399"))
                        m3.html(metric_card(tr("dca.kpi_di"), f"{di_opt:.3f}", tr("dca.per_month"), "#fbbf24"))
                        m4.html(metric_card(tr("dca.kpi_eur"), f"{eur_eco/1000:.1f}", "MSTB", "#fb7185"))
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name=chart_label('History', 'تاريخ الإنتاج'), marker=dict(color='#8b949e', size=6)))
                        fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name=chart_label('AI Forecast', 'التوقع الذكي'), line=dict(color='#6d9cff', width=3)))
                        fig.add_hline(y=economic_limit, line_dash="dot", line_color="#fb7185", annotation_text=chart_label("Economic Limit", "الحد الاقتصادي"))
                        
                        yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                        fig.update_layout(title=chart_label(f"Decline Curve Analysis - {report_tag}", f"تحليل اضمحلال الإنتاج — {report_tag}"), yaxis_type=yaxis_type, xaxis_title=chart_label("Producing Months", "أشهر الإنتاج"), yaxis_title=chart_label("Oil Rate (STB/D)", "معدل النفط (bbl/d)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                        plotly_chart(fig)
                    except RuntimeError:
                        st.error(tr("dca.err_converge"))
                else:
                    st.warning(tr("dca.err_insufficient"))
        else:
            st.error(tr("dca.err_unreadable"))
    else:
        empty_state(
            "decline", tr("dca.empty_kicker"),
            tr("dca.empty_title"),
            tr("dca.empty_body"),
            (tr("dca.step1"), tr("dca.step2"), tr("dca.step3")),
        )

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    section_header(
        "04", tr("mc.eyebrow"),
        tr("mc.title"),
        tr("mc.desc"),
        report_tag, lang,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        input_group(tr("mc.area"))
        area_min = st.number_input(tr("mc.min"), value=100.0, key="a_min", **doc_kwargs(t("help.mc_input", lang)))
        area_ml = st.number_input(tr("mc.ml"), value=250.0, key="a_ml", **doc_kwargs(t("help.mc_input", lang)))
        area_max = st.number_input(tr("mc.max"), value=400.0, key="a_max", **doc_kwargs(t("help.mc_input", lang)))
    with c2:
        input_group(tr("mc.thickness"))
        thick_min = st.number_input(tr("mc.min"), value=30.0, key="h_min", **doc_kwargs(t("help.mc_input", lang)))
        thick_ml = st.number_input(tr("mc.ml"), value=50.0, key="h_ml", **doc_kwargs(t("help.mc_input", lang)))
        thick_max = st.number_input(tr("mc.max"), value=80.0, key="h_max", **doc_kwargs(t("help.mc_input", lang)))
    with c3:
        input_group(tr("mc.porosity"))
        poro_min = st.number_input(tr("mc.min"), value=10.0, key="p_min", **doc_kwargs(t("help.mc_input", lang)))
        poro_ml = st.number_input(tr("mc.ml"), value=15.0, key="p_ml", **doc_kwargs(t("help.mc_input", lang)))
        poro_max = st.number_input(tr("mc.max"), value=20.0, key="p_max", **doc_kwargs(t("help.mc_input", lang)))
        
    html_block("<br>")
    c4, c5 = st.columns(2)
    with c4:
        input_group(tr("mc.sw"))
        sw_min = st.number_input(tr("mc.min"), value=15.0, key="sw_min", **doc_kwargs(t("help.mc_input", lang)))
        sw_ml = st.number_input(tr("mc.ml"), value=20.0, key="sw_ml", **doc_kwargs(t("help.mc_input", lang)))
        sw_max = st.number_input(tr("mc.max"), value=25.0, key="sw_max", **doc_kwargs(t("help.mc_input", lang)))
    with c5:
        input_group(tr("mc.boi"))
        boi_min = st.number_input(tr("mc.min"), value=1.15, key="b_min", **doc_kwargs(t("help.mc_input", lang)))
        boi_ml = st.number_input(tr("mc.ml"), value=1.20, key="b_ml", **doc_kwargs(t("help.mc_input", lang)))
        boi_max = st.number_input(tr("mc.max"), value=1.25, key="b_max", **doc_kwargs(t("help.mc_input", lang)))
    
    html_block("<br>")
    if st.button(tr("mc.run"), type="primary", **doc_kwargs(t("help.mc_run", lang))):
        if (area_min <= area_ml <= area_max) and (thick_min <= thick_ml <= thick_max) and (poro_min <= poro_ml <= poro_max) and (sw_min <= sw_ml <= sw_max) and (boi_min <= boi_ml <= boi_max):
            N = 10000
            area_dist = np.random.triangular(area_min, area_ml, area_max, N)
            thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
            poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
            sw_dist = np.random.triangular(sw_min/100, sw_ml/100, sw_max/100, N)
            boi_dist = np.random.triangular(boi_min, boi_ml, boi_max, N)
            
            ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
            p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
            
            html_block("<br>")
            m1, m2, m3 = st.columns(3)
            m1.html(metric_card(tr("mc.p90"), f"{p90/1e6:.2f}", "MMSTB", "#fbbf24"))
            m2.html(metric_card(tr("mc.p50"), f"{p50/1e6:.2f}", "MMSTB", "#34d399"))
            m3.html(metric_card(tr("mc.p10"), f"{p10/1e6:.2f}", "MMSTB", "#6d9cff"))
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#34d399', opacity=0.8)])
            fig2.update_layout(title=chart_label(f"OOIP Probability Distribution - {report_tag}", f"التوزيع الاحتمالي للنفط الأصلي في الموقع — {report_tag}"), xaxis_title=chart_label("OOIP (MMSTB)", "النفط الأصلي في الموقع (MMSTB)"), yaxis_title=chart_label("Frequency", "التكرار"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig2)
        else:
            st.error(tr("mc.err_order"))

# ================= TAB 3: PVT CALCULATOR =================
with tab3:
    section_header(
        "05", tr("pvt.eyebrow"),
        tr("pvt.title"),
        tr("pvt.desc"),
        report_tag, lang,
    )
    
    col_input, col_output = st.columns([1, 3])
    
    with col_input:
        input_group(tr("pvt.group_reservoir"))
        p_res = st.number_input(tr("pvt.p_res"), value=4200.0, step=100.0, **doc_kwargs(t("help.pvt_p_res", lang)))
        t_res = st.number_input(tr("pvt.t_res"), value=250.0, step=10.0, **doc_kwargs(t("help.pvt_t_res", lang)))
        
        input_group(tr("pvt.group_oil"))
        api = st.number_input(tr("pvt.api"), value=32.0, step=1.0, **doc_kwargs(t("help.pvt_api", lang)))
        rsi = st.number_input(tr("pvt.rsi"), value=412.0, step=10.0, **doc_kwargs(t("help.pvt_rsi", lang)))
        
        input_group(tr("pvt.group_gas"))
        yg = st.number_input(tr("pvt.yg"), value=0.85, step=0.01, **doc_kwargs(t("help.pvt_yg", lang)))
        co2 = st.number_input(tr("pvt.co2"), value=2.0, step=0.1, **doc_kwargs(t("help.pvt_yg", lang)))
        n2 = st.number_input(tr("pvt.n2"), value=1.0, step=0.1, **doc_kwargs(t("help.pvt_yg", lang)))
        h2s = st.number_input(tr("pvt.h2s"), value=8.0, step=1.0, **doc_kwargs(t("help.pvt_yg", lang)))
        water_cut = st.number_input(tr("pvt.water_cut"), value=0.0, step=1.0, **doc_kwargs(t("help.pvt_water_cut", lang)))
    
    with col_output:
        a = 0.00091 * t_res - 0.0125 * api
        pb = 18.2 * (((rsi / yg)**0.83) * (10**a) - 1.4)
        
        sg_o = 141.5 / (131.5 + api)
        bo_pb = 0.9759 + 0.00012 * (rsi * ((yg / sg_o)**0.5) + 1.25 * t_res)**1.2
        
        x_vis = (t_res ** -1.163) * np.exp(6.9824 - 0.04658 * api)
        mu_od = (10 ** x_vis) - 1
        A_vis = 10.715 * (rsi + 100) ** -0.515
        B_vis = 5.44 * (rsi + 150) ** -0.338
        mu_ob = A_vis * (mu_od ** B_vis)
        
        p_pr = p_res / (709.6 - 58.7*yg)
        t_pr = (t_res + 460) / (170.5 + 307.3*yg)
        z_res = 1 - (3.53*p_pr)/(10**(0.9813*t_pr)) + (0.274*p_pr**2)/(10**(0.8157*t_pr))
        
        t1, t2, t3, t4 = st.columns(4)
        t1.html(top_metric_pvt(tr("pvt.kpi_pb"), f"{pb:,.0f}"))
        t2.html(top_metric_pvt(tr("pvt.kpi_bo"), f"{bo_pb:.3f}"))
        t3.html(top_metric_pvt(tr("pvt.kpi_mu"), f"{mu_ob:.4f}"))
        t4.html(top_metric_pvt(tr("pvt.kpi_z"), f"{abs(z_res):.4f}"))
        
        p_arr = np.linspace(15, max(p_res, pb + 500), 25)
        rs_arr, bo_arr, mu_arr, z_arr, bg_arr = [], [], [], [], []
        co = 1.5e-5
        
        for p in p_arr:
            if p <= pb:
                rs_calc = yg * (((p / 18.2) + 1.4) * (10**(-a)))**(1/0.83)
                bo_calc = 0.9759 + 0.00012 * (rs_calc * ((yg / sg_o)**0.5) + 1.25 * t_res)**1.2
                mu_calc = A_vis * (mu_od ** B_vis) 
            else:
                rs_calc = rsi
                bo_calc = bo_pb * np.exp(-co * (p - pb))
                mu_calc = mu_ob * (p/pb)**(1.118*(rs_calc)**0.028) 
            
            p_pr = p / (709.6 - 58.7*yg)
            z_calc = abs(1 - (3.53*p_pr)/(10**(0.9813*t_pr)) + (0.274*p_pr**2)/(10**(0.8157*t_pr)))
            bg_calc = 0.02827 * z_calc * (t_res + 460) / p
            
            rs_arr.append(rs_calc)
            bo_arr.append(bo_calc)
            mu_arr.append(mu_calc)
            z_arr.append(z_calc)
            bg_arr.append(bg_calc)
            
        subsection_title(tr("pvt.sub_oil"))
        c_oil1, c_oil2 = st.columns(2)
        with c_oil1:
            fig_rs = go.Figure()
            fig_rs.add_trace(go.Scatter(x=p_arr, y=rs_arr, mode='lines+markers', line=dict(color='#f6ad55', width=3), name=chart_label('Rs', 'الغاز المذاب (Rs)')))
            fig_rs.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_rs, chart_label("Solution gas-oil ratio, Rs (scf/STB)", "نسبة الغاز المذاب إلى النفط Rs (scf/STB)"), ""))
        with c_oil2:
            fig_bo = go.Figure()
            fig_bo.add_trace(go.Scatter(x=p_arr, y=bo_arr, mode='lines+markers', line=dict(color='#2dd4bf', width=3), name=chart_label('Bo', 'معامل الحجم (Bo)')))
            fig_bo.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_bo, chart_label("Oil formation volume factor, Bo (bbl/STB)", "معامل حجم النفط Bo (bbl/STB)"), ""))
            
        subsection_title(tr("pvt.sub_gas"))
        c_gas1, c_gas2 = st.columns(2)
        with c_gas1:
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=p_arr, y=z_arr, mode='lines+markers', line=dict(color='#5b8cff', width=3), name=chart_label('z', 'معامل الانضغاطية (z)')))
            fig_z.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_z, chart_label("Gas z-factor", "معامل الانضغاطية للغاز z"), ""))
        with c_gas2:
            fig_bg = go.Figure()
            fig_bg.add_trace(go.Scatter(x=p_arr, y=bg_arr, mode='lines+markers', line=dict(color='#f472b6', width=3), name=chart_label('Bg', 'معامل حجم الغاز (Bg)')))
            fig_bg.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_bg, chart_label("Gas formation volume factor, Bg (rcf/scf)", "معامل حجم الغاز Bg (rcf/scf)"), ""))

        subsection_title(tr("pvt.sub_table"))
        df_results = pd.DataFrame({
            "Pressure (psi)": np.round(p_arr, 1),
            "z-factor": np.round(z_arr, 4),
            "Bg (rcf/scf)": np.round(bg_arr, 5),
            "Rs (scf/STB)": np.round(rs_arr, 0),
            "Bo (bbl/STB)": np.round(bo_arr, 3),
            "Oil visc. (cP)": np.round(mu_arr, 4)
        })
        df_results = df_results.sort_values(by="Pressure (psi)", ascending=False).reset_index(drop=True)
        
        csv_data = df_results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label=tr("pvt.download"),
            data=csv_data,
            file_name=f"PVT_Export_{field_name}_{well_name}.csv" if field_name else "PVT_Export.csv",
            mime="text/csv",
            **doc_kwargs(t("pvt.download_help", lang)),
        )
        st.dataframe(df_results, height=250, width='stretch')

# ================= TAB 4: RelPerm (ECLIPSE SWOF) =================
with tab4:
    section_header(
        "06", tr("relperm.eyebrow"),
        tr("relperm.title"),
        tr("relperm.desc"),
        report_tag, lang,
    )
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input(tr("relperm.swc"), min_value=0.01, max_value=0.50, value=0.20, step=0.01,
                          **doc_kwargs(t("help.relperm_swc", lang)))
    sor = c2.number_input(tr("relperm.sor"), min_value=0.01, max_value=0.50, value=0.25, step=0.01,
                          **doc_kwargs(t("help.relperm_sor", lang)))
    nw = c3.number_input(tr("relperm.nw"), min_value=1.0, max_value=6.0, value=2.0, step=0.1,
                         **doc_kwargs(t("help.relperm_nw", lang)))
    no = c4.number_input(tr("relperm.no"), min_value=1.0, max_value=6.0, value=2.0, step=0.1,
                         **doc_kwargs(t("help.relperm_no", lang)))
    
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1-sor, 30)
        krw_array = 0.3 * (((sw_array - swc) / (1 - swc - sor)) ** nw)
        kro_array = 0.8 * (((1 - sw_array - sor) / (1 - swc - sor)) ** no)
        pc_array = np.zeros_like(sw_array)
        
        col_plot, col_data = st.columns([2, 1])
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name=chart_label('Krw (Water)', 'نفاذية الماء النسبية (Krw)'), line=dict(color='#6d9cff', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name=chart_label('Krow (Oil)', 'نفاذية النفط النسبية (Krow)'), line=dict(color='#34d399', width=4)))
            fig3.update_layout(title=chart_label(f"Relative Permeability Curves - {report_tag}", f"منحنيات النفاذية النسبية — {report_tag}"), xaxis_title=chart_label("Sw", "تشبع الماء (Sw)"), yaxis_title=chart_label("Kr", "النفاذية النسبية (Kr)"), xaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=450)
            plotly_chart(fig3)
            
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            subsection_title(tr("relperm.swof"))
            
            swof_csv_data = swof_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label=tr("relperm.download"),
                data=swof_csv_data,
                file_name=f"SWOF_RelPerm_{field_name}_{well_name}.csv" if field_name else "SWOF_RelPerm.csv",
                mime="text/csv",
                **doc_kwargs(t("relperm.download_help", lang)),
            )
            st.dataframe(swof_df.style.format("{:.4f}"), height=350, width='stretch')
    else:
        st.error(tr("relperm.err"))

# ================= TAB 5: 11-TOOLKIT =================
with tab5:
    section_header(
        "07", tr("tk.eyebrow"),
        tr("tk.title"),
        tr("tk.desc"),
        report_tag, lang,
    )
    
    with st.expander(tr("tk.t1")):
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input(tr("tk.pr"), value=3000.0, key='v_pr', **doc_kwargs(t("help.tk_vogel", lang)))
        pb_v = v2.number_input(tr("tk.pb"), value=3000.0, key='v_pb', **doc_kwargs(t("help.tk_vogel", lang)))
        q_test = v3.number_input(tr("tk.test_rate"), value=1000.0, key='v_q', **doc_kwargs(t("help.tk_vogel", lang)))
        pwf_test = v4.number_input(tr("tk.pwf"), value=2000.0, key='v_pwf', **doc_kwargs(t("help.tk_vogel", lang)))
        if st.button(tr("tk.run_vogel"), key='btn_vogel', **doc_kwargs(t("help.tk_vogel", lang))):
            if pwf_test < pr_v:
                qmax = q_test / (1 - 0.2*(pwf_test/pr_v) - 0.8*(pwf_test/pr_v)**2)
                pwf_arr = np.linspace(0, pr_v, 20)
                q_arr = qmax * (1 - 0.2*(pwf_arr/pr_v) - 0.8*(pwf_arr/pr_v)**2)
                fig_ipr = go.Figure()
                fig_ipr.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode='lines', name=chart_label('Vogel IPR', 'منحنى فوغل IPR'), line=dict(color='#34d399', width=4)))
                fig_ipr.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode='markers', name=chart_label('Test Point', 'نقطة الاختبار'), marker=dict(color='#fb7185', size=12)))
                fig_ipr.update_layout(title=chart_label(f"AOF (Qmax): {qmax:.0f} STB/D | {report_tag}", f"التدفق المفتوح المطلق: {qmax:.0f} STB/D | {report_tag}"), xaxis_title=chart_label("Rate (STB/D)", "المعدل (bbl/d)"), yaxis_title=chart_label("Pwf (psi)", "ضغط قاع البئر (psi)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                plotly_chart(fig_ipr)

    with st.expander(tr("tk.t2")):
        j1, j2, j3, j4 = st.columns(4)
        kh_j = j1.number_input(tr("tk.kh"), value=50.0, key='j_kh', **doc_kwargs(t("help.tk_joshi", lang)))
        kv_j = j2.number_input(tr("tk.kv"), value=5.0, key='j_kv', **doc_kwargs(t("help.tk_joshi", lang)))
        h_j = j3.number_input(tr("tk.height"), value=40.0, key='j_h', **doc_kwargs(t("help.tk_joshi", lang)))
        L_j = j4.number_input(tr("tk.h_length"), value=2000.0, key='j_l', **doc_kwargs(t("help.tk_joshi", lang)))
        j5, j6, j7, j8 = st.columns(4)
        re_j = j5.number_input(tr("tk.re"), value=1500.0, key='j_re', **doc_kwargs(t("help.tk_joshi", lang)))
        rw_j = j6.number_input(tr("tk.rw"), value=0.328, key='j_rw', **doc_kwargs(t("help.tk_joshi", lang)))
        mu_j = j7.number_input(tr("tk.visc"), value=1.2, key='j_mu', **doc_kwargs(t("help.tk_joshi", lang)))
        dP_j = j8.number_input(tr("tk.drawdown"), value=500.0, key='j_dp', **doc_kwargs(t("help.tk_joshi", lang)))
        
        if st.button(tr("tk.run_joshi"), key='btn_joshi', **doc_kwargs(t("help.tk_joshi", lang))):
            beta = np.sqrt(kh_j / kv_j)
            a_j = (L_j / 2) * (0.5 + np.sqrt(0.25 + (2 * re_j / L_j)**2))
            denom_h = np.log((a_j + np.sqrt(a_j**2 - (L_j/2)**2)) / (L_j/2)) + (beta * h_j / L_j) * np.log(beta * h_j / (2 * rw_j))
            Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * denom_h)
            Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * np.log(re_j / rw_j))
            
            html_block("<br>")
            r1, r2, r3 = st.columns(3)
            r1.html(metric_card(tr("tk.qh"), f"{Qh:.0f}", "STB/D", "#6d9cff"))
            r2.html(metric_card(tr("tk.qv"), f"{Qv:.0f}", "STB/D", "#8b949e"))
            r3.html(metric_card(tr("tk.multiplier"), f"{Qh/Qv:.1f}x", "", "#34d399"))

    with st.expander(tr("tk.t3")):
        n1, n2, n3, n4 = st.columns(4)
        pr_n = n1.number_input(tr("tk.pr"), value=2500.0, key='n_pr', **doc_kwargs(t("help.tk_nodal", lang)))
        pi_n = n2.number_input(tr("tk.pi"), value=2.5, key='n_pi', **doc_kwargs(t("help.tk_nodal", lang)))
        pwh_n = n3.number_input(tr("tk.thp"), value=200.0, key='n_pwh', **doc_kwargs(t("help.tk_nodal", lang)))
        tvd_n = n4.number_input(tr("tk.tvd"), value=5000.0, key='n_tvd', **doc_kwargs(t("help.tk_nodal", lang)))
        
        if st.button(tr("tk.run_nodal"), key='btn_nodal', **doc_kwargs(t("help.tk_nodal", lang))):
            q_arr_n = np.linspace(0, pr_n * pi_n * 1.2, 50)
            ipr_p = np.where(pr_n - (q_arr_n / pi_n) < 0, 0, pr_n - (q_arr_n / pi_n))
            vlp_p = pwh_n + (0.433 * 0.85 * tvd_n) + 0.0001 * (q_arr_n ** 1.8)
            
            fig_nodal = go.Figure()
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode='lines', name=chart_label('IPR', 'منحنى IPR'), line=dict(color='#34d399', width=4)))
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode='lines', name=chart_label('VLP', 'منحنى VLP'), line=dict(color='#fbbf24', width=4)))
            fig_nodal.update_layout(title=chart_label(f"Nodal Analysis - {report_tag}", f"التحليل العقدي — {report_tag}"), xaxis_title=chart_label("Rate (STB/D)", "المعدل (bbl/d)"), yaxis_title=chart_label("Pressure (psi)", "الضغط (psi)"), yaxis_range=[0, pr_n+500], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig_nodal)

    with st.expander(tr("tk.t4")):
        w1, w2, w3, w4 = st.columns(4)
        kh_w = w1.number_input(tr("tk.perm"), value=50.0, key='c_kh', **doc_kwargs(t("help.tk_cone", lang)))
        h_w = w2.number_input(tr("tk.oil_thick"), value=50.0, key='c_h', **doc_kwargs(t("help.tk_cone", lang)))
        hp_w = w3.number_input(tr("tk.perf"), value=20.0, key='c_hp', **doc_kwargs(t("help.tk_cone", lang)))
        sg_w = w4.number_input(tr("tk.drho"), value=0.25, key='c_sg', **doc_kwargs(t("help.tk_cone", lang)))
        if st.button(tr("tk.run_cone"), key='btn_cone', **doc_kwargs(t("help.tk_cone", lang))):
            Qc = (0.00708 * kh_w * (sg_w * 0.433) * (h_w**2 - hp_w**2)) / (1.2 * 1.15 * np.log(1000.0 / 0.328))
            st.warning(tr("tk.cone_result").format(q=f"{Qc:.0f}", tag=report_tag))

    with st.expander(tr("tk.t5")):
        pz_df = pd.DataFrame({"Pressure (psi)": [4000, 3500, 3000], "Z-factor": [0.85, 0.82, 0.80], "Gp (BSCF)": [0, 15, 32]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key='pz_data')
        if st.button(tr("tk.run_pz"), key='btn_pz', **doc_kwargs(t("help.tk_pz", lang))):
            try:
                p_arr, z_arr, gp_arr = edited_pz["Pressure (psi)"].values, edited_pz["Z-factor"].values, edited_pz["Gp (BSCF)"].values
                slope, intercept = np.polyfit(gp_arr, p_arr / z_arr, 1)
                ogip = -intercept / slope
                
                fig_pz = go.Figure()
                fig_pz.add_trace(go.Scatter(x=gp_arr, y=p_arr/z_arr, mode='markers', name=chart_label('Data', 'البيانات'), marker=dict(size=12, color='#fb7185')))
                fig_pz.add_trace(go.Scatter(x=np.linspace(0, ogip, 20), y=slope * np.linspace(0, ogip, 20) + intercept, mode='lines', name=chart_label('Trend', 'خط الاتجاه'), line=dict(dash='dash', color='#6d9cff')))
                fig_pz.update_layout(title=chart_label(f"Estimated OGIP: {ogip:.1f} BSCF | {report_tag}", f"الغاز الأصلي المقدَّر: {ogip:.1f} BSCF | {report_tag}"), xaxis_title=chart_label("Gp (BSCF)", "الغاز المنتج (BSCF)"), yaxis_title=chart_label("P/Z (psi)", "P/Z (psi)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                plotly_chart(fig_pz)
            except Exception:
                st.error(tr("tk.err_data"))

    with st.expander(tr("tk.t6")):
        h1, h2, h3, h4 = st.columns(4)
        q_h = h1.number_input(tr("tk.rate"), value=500.0, key='h_q', **doc_kwargs(t("help.tk_horner", lang)))
        bo_h = h2.number_input(tr("tk.bo"), value=1.2, key='h_bo', **doc_kwargs(t("help.tk_horner", lang)))
        mu_h = h3.number_input(tr("tk.visc"), value=1.5, key='h_mu', **doc_kwargs(t("help.tk_horner", lang)))
        h_h = h4.number_input(tr("tk.net_pay"), value=40.0, key='h_h', **doc_kwargs(t("help.tk_horner", lang)))
        s1, s2 = st.columns(2)
        slope = s1.number_input(tr("tk.slope"), value=50.0, key='h_m', **doc_kwargs(t("help.tk_horner", lang)))
        p1hr = s2.number_input(tr("tk.p1hr"), value=2500.0, key='h_p1', **doc_kwargs(t("help.tk_horner", lang)))
        if st.button(tr("tk.run_horner"), key='btn_horner', **doc_kwargs(t("help.tk_horner", lang))):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope) * h_h)
            st.success(f"**Calculated Permeability (k) for {report_tag}:** {k_val:.1f} md")

    with st.expander(tr("tk.t7")):
        f1, f2 = st.columns(2)
        mu_oil = f1.number_input(tr("tk.mu_oil"), value=2.5, key='f_muo', **doc_kwargs(t("help.tk_fw", lang)))
        mu_wat = f2.number_input(tr("tk.mu_water"), value=0.8, key='f_muw', **doc_kwargs(t("help.tk_fw", lang)))
        if st.button(tr("tk.run_fw"), key='btn_fw', **doc_kwargs(t("help.tk_fw", lang))):
            sw_f = np.linspace(0.2, 0.8, 50)
            krw_f = 0.3 * ((sw_f - 0.2) / 0.6)**2
            kro_f = 0.8 * ((0.8 - sw_f) / 0.6)**2
            fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
            fig_fw = go.Figure()
            fig_fw.add_trace(go.Scatter(x=sw_f, y=fw, mode='lines', name=chart_label('Fractional Flow', 'التدفق الجزئي'), line=dict(color='#6d9cff', width=4)))
            fig_fw.update_layout(title=chart_label(f"Water Fractional Flow - {report_tag}", f"التدفق الجزئي للماء — {report_tag}"), xaxis_title=chart_label("Sw", "تشبع الماء (Sw)"), yaxis_title=chart_label("Water Cut (fw)", "نسبة الماء (fw)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig_fw)

    with st.expander(tr("tk.t8")):
        d1, d2, d3, d4 = st.columns(4)
        k_d = d1.number_input(tr("tk.perm"), value=50.0, key='d_k', **doc_kwargs(t("help.tk_darcy", lang)))
        h_d = d2.number_input(tr("tk.net_pay"), value=30.0, key='d_h', **doc_kwargs(t("help.tk_darcy", lang)))
        pr_d = d3.number_input(tr("tk.pr_psi"), value=2500.0, key='d_pr', **doc_kwargs(t("help.tk_darcy", lang)))
        pwf_d = d4.number_input(tr("tk.pwf_bh"), value=1500.0, key='d_pwf', **doc_kwargs(t("help.tk_darcy", lang)))
        d5, d6, d7, d8 = st.columns(4)
        mu_d = d5.number_input(tr("tk.visc"), value=1.2, key='d_mu', **doc_kwargs(t("help.tk_darcy", lang)))
        bo_d = d6.number_input(tr("tk.bo_rb"), value=1.15, key='d_bo', **doc_kwargs(t("help.tk_darcy", lang)))
        re_d = d7.number_input(tr("tk.re"), value=1490.0, key='d_re', **doc_kwargs(t("help.tk_darcy", lang)))
        skin_d = d8.number_input(tr("tk.skin"), value=2.0, key='d_skin', **doc_kwargs(t("help.tk_darcy", lang)))
        if st.button(tr("tk.run_darcy"), key='btn_darcy', **doc_kwargs(t("help.tk_darcy", lang))):
            q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * (np.log(re_d/0.328) - 0.75 + skin_d))
            st.success(f"**Theoretical Rate (Q) for {report_tag}:** {q_darcy:.1f} STB/D")

    with st.expander(tr("tk.t9")):
        pi1, pi2, pi3 = st.columns(3)
        q_pi = pi1.number_input(tr("tk.test_rate"), value=1200.0, key='pi_q', **doc_kwargs(t("help.tk_pi", lang)))
        pr_pi = pi2.number_input(tr("tk.pr_psi"), value=2800.0, key='pi_pr', **doc_kwargs(t("help.tk_pi", lang)))
        pwf_pi = pi3.number_input(tr("tk.fbhp"), value=1800.0, key='pi_pwf', **doc_kwargs(t("help.tk_pi", lang)))
        if st.button(tr("tk.run_pi"), key='btn_pi', **doc_kwargs(t("help.tk_pi", lang))):
            if pr_pi > pwf_pi:
                j_pi = q_pi / (pr_pi - pwf_pi)
                st.info(f"**PI:** {j_pi:.2f} STB/D/psi &nbsp;&nbsp;|&nbsp;&nbsp; **AOF:** {j_pi * pr_pi:.0f} STB/D")

    with st.expander(tr("tk.t10")):
        g1, g2, g3, g4, g5 = st.columns(5)
        a_g = g1.number_input(tr("tk.area"), value=640.0, key='g_a', **doc_kwargs(t("help.tk_giip", lang)))
        h_g = g2.number_input(tr("tk.thick_ft"), value=50.0, key='g_h', **doc_kwargs(t("help.tk_giip", lang)))
        p_g = g3.number_input(tr("tk.poro"), value=15.0, key='g_p', **doc_kwargs(t("help.tk_giip", lang)))
        sw_g = g4.number_input(tr("tk.sw"), value=20.0, key='g_sw', **doc_kwargs(t("help.tk_giip", lang)))
        bgi_g = g5.number_input(tr("tk.bgi"), value=0.005, key='g_bgi', **doc_kwargs(t("help.tk_giip", lang)))
        if st.button(tr("tk.run_giip"), key='btn_giip', **doc_kwargs(t("help.tk_giip", lang))):
            giip = 43560 * a_g * h_g * (p_g/100) * (1 - sw_g/100) / bgi_g
            st.success(f"**Calculated GIIP for {report_tag}:** {giip / 1e9:.2f} BSCF")

    with st.expander(tr("tk.t11")):
        a1, a2 = st.columns(2)
        api_conv = a1.number_input(tr("tk.api"), value=35.0, key='api_val',
                                   **doc_kwargs(t("help.tk_api", lang)))
        sg_conv = 141.5 / (131.5 + api_conv)
        a2.info(f"**Specific Gravity (SG):** {sg_conv:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Density:** {sg_conv * 62.4:.1f} lb/ft³")

# ================= FOOTER =================
render_footer(logo_b64, lang)
