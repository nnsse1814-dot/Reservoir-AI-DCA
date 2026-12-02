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


THEME_CSS = r"""@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --sr-bg: #070d17;
    --sr-bg-soft: #0a1321;
    --sr-surface: rgba(14, 25, 42, 0.88);
    --sr-surface-solid: #0e192a;
    --sr-surface-raised: #122137;
    --sr-border: rgba(148, 163, 184, 0.14);
    --sr-border-strong: rgba(148, 163, 184, 0.24);
    --sr-text: #edf3fb;
    --sr-text-soft: #c2cede;
    --sr-muted: #8494aa;
    --sr-blue: #5b8cff;
    --sr-blue-bright: #79a5ff;
    --sr-cyan: #2dd4bf;
    --sr-green: #34d399;
    --sr-amber: #fbbf24;
    --sr-red: #fb7185;
    --sr-radius-sm: 10px;
    --sr-radius-md: 14px;
    --sr-radius-lg: 20px;
    --sr-shadow: 0 18px 50px rgba(0, 0, 0, 0.24);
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
    color: #ffffff;
    background: rgba(91, 140, 255, 0.45);
}

/* ---------- Application canvas ---------- */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 70% 42% at 8% -8%, rgba(66, 116, 218, 0.16), transparent 68%),
        radial-gradient(ellipse 48% 36% at 96% 4%, rgba(45, 212, 191, 0.07), transparent 70%),
        linear-gradient(180deg, #080f1b 0%, var(--sr-bg) 42%, #060b13 100%);
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    height: 3.25rem;
    background: rgba(7, 13, 23, 0.72);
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
    background:
        linear-gradient(118deg, rgba(18, 36, 61, 0.97) 0%, rgba(11, 24, 42, 0.97) 56%, rgba(8, 20, 34, 0.98) 100%);
    border: 1px solid var(--sr-border-strong);
    border-radius: 22px;
    box-shadow: var(--sr-shadow), inset 0 1px 0 rgba(255, 255, 255, 0.035);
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
    mask-image: linear-gradient(90deg, transparent 10%, #000 100%);
    -webkit-mask-image: linear-gradient(90deg, transparent 10%, #000 100%);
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
    background: linear-gradient(145deg, #ffffff, #eaf0fa);
    border: 1px solid rgba(255, 255, 255, 0.72);
    border-radius: 18px;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28), inset 0 1px 0 #ffffff;
}

.sr-logo-frame img {
    display: block;
    width: 53px;
    height: 53px;
    object-fit: contain;
}

.sr-logo-fallback {
    color: #2458b8;
    font-size: 32px;
}

.sr-eyebrow {
    display: flex;
    align-items: center;
    margin-bottom: 7px;
    color: #8fb5ff;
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
    color: #f5f8fd;
    font-size: clamp(26px, 2.6vw, 37px);
    font-weight: 750;
    letter-spacing: -0.045em;
    line-height: 1.16;
}

.sr-hero h1 span {
    color: #8fb5ff;
    font-weight: 500;
}

.sr-hero-subtitle {
    margin: 9px 0 0;
    color: #96a8bf;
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
    color: #b8c8dc;
    background: rgba(8, 17, 30, 0.48);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.sr-version-badge strong {
    color: #dbe7f8;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
}

.sr-online-badge {
    gap: 7px;
    padding: 6px 11px;
    color: #a7b7ca;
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
    color: #e5edfa;
    font-family: 'JetBrains Mono', monospace;
    font-size: 16px;
    font-weight: 600;
}

.sr-hero-stat span {
    color: #8294ab;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.015em;
}

.sr-hero-project {
    overflow: hidden;
    color: #93a6bd;
    font-size: 11px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.sr-hero-project b {
    margin-left: 5px;
    color: #d7e3f3;
    font-weight: 600;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background:
        radial-gradient(ellipse 100% 32% at 0% 0%, rgba(70, 119, 218, 0.12), transparent 72%),
        linear-gradient(180deg, #0a1423 0%, #080f1b 100%);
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
    background: #f4f7fc;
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
    color: #edf3fc;
    font-size: 13px;
    font-weight: 750;
    letter-spacing: 0.075em;
}

.sr-sidebar-brand-copy span {
    display: block;
    margin-top: 4px;
    color: #71869f;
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
    color: #647890;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.17em;
    text-transform: uppercase;
}

.sr-sidebar-ready {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    color: #6e8ca5;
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
    background: rgba(16, 29, 48, 0.72);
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
    color: #c5d2e3;
    border-radius: 11px;
    font-size: 12px;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    color: #ffffff;
    background: rgba(91, 140, 255, 0.055);
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: #71869f;
}

[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
    padding: 2px 12px 14px;
}

.sr-sidebar-section-label {
    margin: 9px 0 8px;
    color: #a7b7ca;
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
    color: #a89563;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.sr-cutoff strong {
    color: #f5cf72;
    font-family: 'JetBrains Mono', monospace;
    font-size: 18px;
    font-weight: 600;
}

.sr-cutoff small {
    margin-left: 4px;
    color: #b49c5f;
    font-size: 10px;
}

.sr-sidebar-foot {
    margin: 20px 5px 0;
    padding: 15px 5px 0;
    color: #4f637a;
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
    color: #8fb0e8;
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
    background: linear-gradient(150deg, rgba(17, 31, 51, 0.72), rgba(10, 19, 33, 0.62));
    border: 1px solid var(--sr-border);
    border-radius: var(--sr-radius-md);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.15), inset 0 1px 0 rgba(255, 255, 255, 0.02);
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
    background: linear-gradient(90deg, #2dd4bf, #5b8cff 48%, #a78bfa);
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
    color: #a9c4ff;
    background: rgba(91, 140, 255, 0.1);
    border: 1px solid rgba(121, 165, 255, 0.16);
    border-radius: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.86em;
}

[data-testid="stTooltipContent"] {
    color: #dbe6f3;
    background: #14243a;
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
    background: rgba(9, 17, 29, 0.9);
    border: 1px solid var(--sr-border);
    border-radius: 13px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.16);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
}

.stTabs [role="tab"] {
    height: auto;
    padding: 10px 15px;
    color: #8193a9;
    background: transparent;
    border: 0;
    border-radius: 9px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: -0.01em;
    transition: color 160ms ease, background 160ms ease, box-shadow 160ms ease;
}

.stTabs [role="tab"]:hover {
    color: #e4ecf7;
    background: rgba(121, 165, 255, 0.07);
}

.stTabs [role="tab"][aria-selected="true"] {
    color: #f2f6fc;
    background: linear-gradient(180deg, rgba(91, 140, 255, 0.2), rgba(91, 140, 255, 0.11));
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
    color: #7298e8;
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}

.sr-section-heading h2 {
    margin: 0;
    color: #edf3fb;
    font-size: 22px;
    font-weight: 680;
    letter-spacing: -0.035em;
    line-height: 1.3;
}

.sr-section-heading p {
    max-width: 760px;
    margin: 7px 0 0;
    color: #8294aa;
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
    color: #a6b7cb;
    background: rgba(16, 30, 49, 0.7);
    font-size: 10.5px;
    font-weight: 500;
    text-overflow: ellipsis;
}

.sr-project-chip svg {
    flex: 0 0 auto;
    color: #739ae9;
}

.sr-subsection-title {
    display: flex;
    align-items: center;
    gap: 9px;
    margin: 1.15rem 0 0.8rem;
    color: #dbe5f2;
    font-size: 13px;
    font-weight: 650;
    letter-spacing: -0.01em;
}

.sr-subsection-title::before {
    width: 3px;
    height: 15px;
    content: "";
    background: linear-gradient(180deg, var(--sr-blue-bright), #3973dc);
    border-radius: 999px;
    box-shadow: 0 0 12px rgba(91, 140, 255, 0.3);
}

/* ---------- Inputs and buttons ---------- */
[data-testid="stWidgetLabel"] p {
    color: #9cacc0;
    font-size: 11px;
    font-weight: 550;
    letter-spacing: 0.005em;
}

.stTextInput input,
.stNumberInput input {
    min-height: 41px;
    color: #e7eef8;
    caret-color: var(--sr-blue-bright);
    background: rgba(11, 22, 38, 0.85);
    border: 1px solid var(--sr-border-strong);
    border-radius: var(--sr-radius-sm);
    font-size: 12px;
    transition: border-color 160ms ease, box-shadow 160ms ease, background 160ms ease;
}

.stTextInput input:hover,
.stNumberInput input:hover {
    background: rgba(15, 28, 47, 0.95);
    border-color: rgba(148, 163, 184, 0.34);
}

.stTextInput input:focus,
.stNumberInput input:focus {
    background: #0d1a2c;
    border-color: rgba(121, 165, 255, 0.72);
    box-shadow: 0 0 0 3px rgba(91, 140, 255, 0.11);
}

.stTextInput input::placeholder {
    color: #53677f;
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
    border-color: rgba(148, 163, 184, 0.35);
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
    color: #91a5bd;
    background: #101e31;
    border-color: var(--sr-border);
}

.stNumberInput button:hover {
    color: #ffffff;
    background: #182a43;
}

.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    min-height: 42px;
    padding: 0.62rem 1.05rem;
    color: #f5f8fd;
    background: linear-gradient(180deg, #5b8cff 0%, #4275e8 100%);
    border: 1px solid rgba(151, 181, 255, 0.24);
    border-radius: 10px;
    box-shadow: 0 6px 18px rgba(40, 88, 183, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    font-size: 11.5px;
    font-weight: 650;
    letter-spacing: -0.005em;
    transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease, border-color 160ms ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    color: #ffffff;
    background: linear-gradient(180deg, #6b98ff 0%, #4c7ff0 100%);
    border-color: rgba(174, 198, 255, 0.42);
    box-shadow: 0 9px 25px rgba(40, 88, 183, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.2);
    transform: translateY(-1px);
}

.stButton > button:active,
.stDownloadButton > button:active {
    box-shadow: 0 3px 10px rgba(40, 88, 183, 0.2);
    transform: translateY(0);
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
    outline: 2px solid #9db9ff;
    outline-offset: 2px;
}

.stButton > button {
    width: 100%;
}

[data-testid="stSidebar"] .stDownloadButton > button {
    width: 100%;
    min-height: 36px;
    padding: 0.48rem 0.7rem;
    color: #b9c9dc;
    background: rgba(19, 34, 54, 0.8);
    border: 1px solid var(--sr-border-strong);
    box-shadow: none;
    font-size: 10.5px;
    font-weight: 550;
}

[data-testid="stSidebar"] .stDownloadButton > button:hover {
    color: #edf4fd;
    background: rgba(30, 50, 78, 0.9);
    border-color: rgba(121, 165, 255, 0.35);
    box-shadow: none;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    margin-bottom: 5px;
}

[data-testid="stFileUploaderDropzone"] {
    padding: 15px 12px;
    background: rgba(10, 21, 36, 0.62);
    border: 1px dashed rgba(128, 153, 185, 0.3);
    border-radius: 11px;
    transition: background 160ms ease, border-color 160ms ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(91, 140, 255, 0.045);
    border-color: rgba(121, 165, 255, 0.5);
}

[data-testid="stFileUploaderDropzone"] * {
    color: #8fa2b9;
    font-size: 10.5px;
}

[data-testid="stFileUploaderDropzone"] button {
    color: #c6d5e7;
    background: #16273d;
    border: 1px solid var(--sr-border-strong);
    border-radius: 8px;
    font-size: 10.5px;
}

[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderDropzoneInstructions"] + div {
    color: #b8c8da;
    background: #101e30;
    border-radius: 9px;
}

/* Sliders */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #79a5ff;
    border-color: #a8c1ff;
    box-shadow: 0 0 0 4px rgba(91, 140, 255, 0.12);
}

[data-testid="stSlider"] [data-testid="stTickBar"] {
    color: #657991;
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(16, 29, 48, 0.76), rgba(11, 21, 36, 0.72));
    border: 1px solid var(--sr-border);
    border-radius: var(--sr-radius-md);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.018);
}

[data-testid="stExpander"] {
    background: linear-gradient(145deg, rgba(16, 29, 48, 0.78), rgba(11, 21, 36, 0.74));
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
    color: #c8d5e4;
    border-radius: 11px;
    font-size: 12px;
    font-weight: 600;
}

[data-testid="stExpander"] summary:hover {
    color: #ffffff;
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
    background:
        linear-gradient(140deg, rgba(19, 35, 57, 0.94), rgba(11, 22, 38, 0.94));
    border: 1px solid var(--sr-border);
    border-radius: 14px;
    box-shadow: 0 9px 24px rgba(0, 0, 0, 0.13), inset 0 1px 0 rgba(255, 255, 255, 0.025);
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
    color: #8c9eb3;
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
    color: #f0f5fb;
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(21px, 2vw, 27px);
    font-weight: 600;
    letter-spacing: -0.055em;
    line-height: 1.1;
}

.sr-metric-value span {
    margin-left: 4px;
    color: #8497ad;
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
    background:
        radial-gradient(ellipse 60% 90% at 50% 0%, rgba(91, 140, 255, 0.07), transparent 75%),
        rgba(12, 23, 39, 0.56);
    border: 1px dashed rgba(132, 155, 185, 0.25);
    border-radius: 17px;
}

.sr-empty-icon {
    display: grid;
    width: 52px;
    height: 52px;
    margin: 0 auto 16px;
    place-items: center;
    color: #8fb5ff;
    background: linear-gradient(145deg, rgba(91, 140, 255, 0.14), rgba(91, 140, 255, 0.055));
    border: 1px solid rgba(121, 165, 255, 0.19);
    border-radius: 15px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
}

.sr-empty-icon svg {
    width: 23px;
    height: 23px;
}

.sr-empty-kicker {
    margin-bottom: 7px;
    color: #7298e8;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.sr-empty-state h3 {
    margin: 0;
    color: #e4ecf7;
    font-size: 18px;
    font-weight: 630;
    letter-spacing: -0.025em;
}

.sr-empty-state p {
    max-width: 500px;
    margin: 9px auto 0;
    color: #8295ab;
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
    color: #9caec2;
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
    color: #9db9ff;
    background: rgba(91, 140, 255, 0.12);
    border-radius: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 8px;
}

.sr-step-arrow {
    color: #41556e;
    font-size: 11px;
}

/* ---------- Alerts, data and plots ---------- */
[data-testid="stAlert"] {
    color: #c6d4e4;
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
    background: linear-gradient(145deg, rgba(15, 28, 46, 0.58), rgba(10, 20, 34, 0.42));
    border: 1px solid rgba(148, 163, 184, 0.1);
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
    color: #a5b5c8;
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
    color: #8fb5ff;
    font-weight: 700;
}

.sr-footer-meta {
    margin-top: 9px;
    color: #53677e;
    font-size: 10px;
    line-height: 1.7;
}

.sr-footer-meta span {
    margin: 0 8px;
    color: #33485f;
}

/* ---------- Scrollbars, responsiveness and motion ---------- */
::-webkit-scrollbar {
    width: 9px;
    height: 9px;
}

::-webkit-scrollbar-track {
    background: #080f1a;
}

::-webkit-scrollbar-thumb {
    background: #24364c;
    border: 2px solid #080f1a;
    border-radius: 999px;
}

::-webkit-scrollbar-thumb:hover {
    background: #354c67;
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
        background: rgba(7, 13, 23, 0.88);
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
    background: linear-gradient(180deg, #2dd4bf 0%, #14b8a6 100%);
    border-color: rgba(153, 246, 228, 0.34);
    box-shadow: 0 7px 20px rgba(13, 148, 136, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.2);
    color: #ffffff;
}

/* ---------- Section titles inside cards ---------- */
[data-testid="stMarkdown"] strong {
    color: #dbe6f3;
}
"""


# ============================================================
# UI COMPONENTS  (مكوّنات الواجهة المشتركة)
# ============================================================
APP_ROOT = Path(__file__).resolve().parent

def load_theme() -> None:
    """Inject the embedded application stylesheet."""
    st.markdown(f"<style>{THEME_CSS}</style>", unsafe_allow_html=True)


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
    page_icon=str(APP_ROOT / "logo.png") if (APP_ROOT / "logo.png").exists() else "🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_theme()
configure_plot_theme()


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
        xaxis_title="Pressure · psi",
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
        subplot_titles=("Oil Rate (Normalized)", "Water Cut & WOR", "Gas Oil Ratio (GOR)", "Cumulative Oil (Np)"),
        vertical_spacing=0.15, horizontal_spacing=0.1,
        specs=[[{"secondary_y": False}, {"secondary_y": True}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(go.Scatter(x=p.index, y=p['q_o'], mode='markers', name='Daily Oil', marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['q_o'], mode='lines', name='Oil Trend (30d)', line=dict(color='#3DCD6F', width=2)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="Oil Rate (STB/D)", row=1, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['WC']*100, mode='markers', name='Daily WC', marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WC']*100, mode='lines', name='WC Trend (30d)', line=dict(color='#60a5fa', width=2)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WOR'], mode='lines', name='WOR Trend', line=dict(color='#FF2FB0', width=1.5, dash='dash')), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text="Water Cut (%)", range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text="WOR (bbl/STB)", range=[-2, 2], row=1, col=2, secondary_y=True)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['GOR'], mode='markers', name='Daily GOR', marker=dict(color='gray', size=4, opacity=0.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['GOR'], mode='lines', name='GOR Trend (30d)', line=dict(color='#FFA500', width=2)), row=2, col=1)
    outliers = p[p['out_GOR']]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers['GOR'], mode='markers', name='GOR Outliers', marker=dict(color='#fb7185', symbol='x', size=6)), row=2, col=1)
    fig.update_yaxes(title_text="GOR (scf/STB)", row=2, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['Np'], mode='lines', name='Cumulative Oil', line=dict(color='#6d9cff', width=2), fill='tozeroy'), row=2, col=2)
    fig.update_yaxes(title_text="Np (STB)", row=2, col=2)
    
    fig.update_layout(height=700, template='sirte', hovermode='x unified', title_text="Performance Diagnostics", showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# ================= 4. HEADER & SIDEBAR =================
render_sidebar_brand(logo_b64)

with st.sidebar.expander("01   Project setup", expanded=True):
    field_name = st.text_input("Field Name", value="", placeholder="")
    well_name = st.text_input("Well Name", value="", placeholder="")
    
    report_tag = f"Field: {field_name} | Well: {well_name}" if field_name and well_name else f"{field_name}{well_name}" if field_name or well_name else "Project Data"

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
    
with st.sidebar.expander("02   Data upload", expanded=True):
    st.markdown("<div class=\"sr-sidebar-section-label\">A · Production data (OFM)</div>", unsafe_allow_html=True)
    st.download_button(label="Download production template", data=get_template_csv(), file_name="Production_Template.csv", mime="text/csv")
    prod_file = st.file_uploader("Upload Production CSV/Excel", type=['csv', 'xlsx'], key="prod_upload")
    
    st.markdown("<div class=\"sr-sidebar-divider\"></div>", unsafe_allow_html=True)
    st.markdown("<div class=\"sr-sidebar-section-label\">B · Well log data</div>", unsafe_allow_html=True)
    st.download_button(label="Download log template", data=get_log_template_csv(), file_name="WellLog_Template.csv", mime="text/csv")
    log_file = st.file_uploader("Upload Well Log File (.las, .csv, .xlsx)", type=['las', 'csv', 'xlsx'], key="log_upload")

with st.sidebar.expander("03   Economics", expanded=False):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.markdown(
        f"<div class=\"sr-cutoff\"><span>Economic limit</span>"
        f"<strong>{economic_limit:.1f}</strong><small>STB/D</small></div>",
        unsafe_allow_html=True,
    )

st.sidebar.markdown(
    "<div class=\"sr-sidebar-foot\">Sirte Oil Company<br>Reservoir Engineering Department</div>",
    unsafe_allow_html=True,
)

# TABS CONFIGURATION (7 TABS)
render_hero(logo_b64, report_tag)

tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "01  Data QC",
    "02  Petrophysics",
    "03  Decline Curve",
    "04  Monte Carlo",
    "05  PVT Studio",
    "06  RelPerm",
    "07  RE Toolkit",
])

# ================= TAB QC =================
with tab_qc:
    section_header(
        "01", "Data quality",
        "Production data QC & surveillance",
        "Map production columns, validate operating days, and detect rate and ratio anomalies before analysis.",
        report_tag,
    )
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None and not df_qc.empty:
            subsection_title("1 · Map OFM data columns")
            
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
            date_col = c1.selectbox("Date", cols, index=t_idx, key="qc_date")
            hrs_col = c2.selectbox("On-stream hours (optional)", cols, index=h_idx, key="qc_hrs")
            oil_col = c3.selectbox("Oil rate", cols, index=o_idx, key="qc_oil")
            c4, c5, c6 = st.columns(3, gap="medium")
            water_col = c4.selectbox("Water rate (optional)", cols, index=w_idx, key="qc_wat")
            gas_col = c5.selectbox("Gas rate (optional)", cols, index=g_idx, key="qc_gas")
            action_col = c6
            with action_col:
                st.markdown("<div class='sr-button-slot'></div>", unsafe_allow_html=True)
                run_qc = st.button("Run QC & diagnostics", key="run_qc", type="primary")
            
            if run_qc:
                mapped_vars = [col for col in [hrs_col, oil_col, water_col, gas_col] if col != "None"]
                if date_col == "None" or oil_col == "None":
                    st.error("Mandatory fields missing: Please select a valid Date and Oil Rate column.")
                elif date_col in mapped_vars:
                    st.error(f"Conflict: Date column ('{date_col}') mapped to multiple variables.")
                elif len(mapped_vars) != len(set(mapped_vars)):
                    st.error("Duplicate mappings detected.")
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
                        m1.markdown(metric_card("Calendar Days", f"{qc_audit['Total Calendar Days']:,}", "", "#8b949e"), unsafe_allow_html=True)
                        m2.markdown(metric_card("Shut-in Days", f"{qc_audit['Shut-in Days']:,}", "", "#fb7185"), unsafe_allow_html=True)
                        m3.markdown(metric_card("Filtered Errors", f"{qc_audit['Negative Volumes'] + qc_audit['Partial Days (< 2 hrs)']:,}", "", "#fbbf24"), unsafe_allow_html=True)
                        m4.markdown(metric_card("Valid Days", f"{qc_audit['Valid Producing Days']:,}", "", "#34d399"), unsafe_allow_html=True)
                        
                        if not df_valid.empty:
                            p_data, sm_data = calculate_surveillance_metrics(df_valid, hrs_col, oil_col, water_col, gas_col)
                            fig_dashboard = create_surveillance_dashboard(p_data, sm_data)
                            plotly_chart(fig_dashboard)
                        else:
                            st.error("No valid production data left.")
                    except Exception as e:
                        st.error(f"Unexpected Error: {str(e)}.")
    else:
        empty_state(
            "database", "Production workspace",
            "Start with your production data",
            "Upload an OFM export to validate daily rates, identify shut-ins, and generate a complete surveillance dashboard.",
            ("Add project details", "Upload production file", "Run QC diagnostics"),
        )

# ================= TAB PETROPHYSICS =================
with tab_petro:
    section_header(
        "02", "Formation evaluation",
        "Advanced petrophysics & log intelligence",
        "Interpret well logs, quantify net pay, explore lithology crossplots, and apply machine-learning facies analysis.",
        report_tag,
    )
    if not PETROLIB_AVAILABLE:
        st.error("Requirements missing. Please ensure `petrolib`, `lasio`, and `scikit-learn` are installed via requirements.txt.")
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
                    with st.expander("Well header & curve metadata", expanded=False):
                        h_cols = st.columns(3)
                        items = list(las_header_info.items())
                        for idx, (k, v) in enumerate(items[:9]):
                            h_cols[idx % 3].markdown(f"**{k}:** `{v}`")

                # 2. ربط المنحنيات (Curve Mapping)
                subsection_title("1 · Curve mapping")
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
                depth_col = c1.selectbox("Depth *", cols_log, index=d_idx, key="p_dept", label_visibility="visible")
                gr_col = c2.selectbox("Gamma Ray *", cols_log, index=gr_idx, key="p_gr")
                rt_col = c3.selectbox("Resistivity *", cols_log, index=rt_idx, key="p_rt")
                rhob_col = c4.selectbox("Density (RHOB)", cols_log, index=rhob_idx, key="p_rhob")
                nphi_col = c5.selectbox("Neutron (NPHI)", cols_log, index=nphi_idx, key="p_nphi")
                dt_col = c6.selectbox("Sonic (DT)", cols_log, index=dt_idx, key="p_dt")

                # 3. إعدادات التقييم البتروفيزيائي ونقاط القطع
                with st.expander("02   Petrophysical parameters, Archie constants & net-pay cut-offs", expanded=True):
                    p1, p2, p3, p4 = st.columns(4)
                    vsh_method = p1.selectbox("Vshale Method", ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"])
                    por_method = p2.selectbox("Porosity Method", ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"])
                    rho_ma = p3.number_input("Matrix Density (g/cc)", value=2.65, step=0.01, help="2.65 Sandstone, 2.71 Limestone, 2.87 Dolomite")
                    rho_fl = p4.number_input("Fluid Density (g/cc)", value=1.00, step=0.05)

                    a1, a2, a3, a4 = st.columns(4)
                    rw_val = a1.number_input("Water Resistivity Rw (ohm.m)", value=0.05, step=0.01, format="%.3f")
                    archie_a = a2.number_input("Tortuosity Factor (a)", value=1.0, step=0.1)
                    archie_m = a3.number_input("Cementation Exponent (m)", value=2.0, step=0.1)
                    archie_n = a4.number_input("Saturation Exponent (n)", value=2.0, step=0.1)

                    cut1, cut2, cut3 = st.columns(3)
                    vsh_cut = cut1.slider("Max Vshale Cut-off", 0.10, 0.80, 0.40, 0.05)
                    por_cut = cut2.slider("Min Porosity Cut-off", 0.03, 0.30, 0.10, 0.01)
                    sw_cut = cut3.slider("Max Sw Cut-off", 0.20, 0.90, 0.50, 0.05)

                # تقسيم العرض إلى تبويبات فرعية احترافية
                sub_eval, sub_xplot, sub_ml = st.tabs([
                    "Formation evaluation & 5-track log",
                    "Lithology crossplots",
                    "Machine learning",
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
                    z_range = st.slider("Target zone depth interval", min_d, max_d, (min_d, max_d))
                    df_zone = df_work[(df_work[depth_col] >= z_range[0]) & (df_work[depth_col] <= z_range[1])].copy()

                    # ---------------- SUB-TAB 1: EVALUATION & 5-TRACK LOG ----------------
                    with sub_eval:
                        if st.button("Run comprehensive evaluation", type="primary"):
                            if df_zone.empty:
                                st.error("Selected depth interval has no valid data.")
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
                                    st.info("ℹ️ No porosity log (RHOB/NPHI/DT) found; estimated PHIT from clean sand baseline.")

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
                                subsection_title("Reservoir & net-pay summary")
                                m1, m2, m3, m4, m5, m6 = st.columns(6)
                                m1.markdown(metric_card("Gross Thickness", f"{gross_thick:.1f}", "ft/m", "#8b949e"), unsafe_allow_html=True)
                                m2.markdown(metric_card("Net Reservoir", f"{net_res_thick:.1f}", "ft/m", "#6d9cff"), unsafe_allow_html=True)
                                m3.markdown(metric_card("Net Pay", f"{net_pay_thick:.1f}", "ft/m", "#34d399"), unsafe_allow_html=True)
                                m4.markdown(metric_card("Net-to-Gross", f"{ntg:.1f}", "%", "#fbbf24"), unsafe_allow_html=True)
                                m5.markdown(metric_card("Pay Avg Porosity", f"{avg_por:.1f}", "%", "#34d399"), unsafe_allow_html=True)
                                m6.markdown(metric_card("Pay Avg Sw", f"{avg_sw:.1f}", "%", "#fb7185"), unsafe_allow_html=True)

                                # زر تصدير نتائج التقييم (CSV)
                                export_cols = [depth_col, gr_col, rt_col, 'VSH', 'PHIT', 'PHIE', 'SW', 'NET_RES', 'NET_PAY']
                                st.download_button(
                                    label="Download interpreted log results",
                                    data=df_zone[export_cols].to_csv(index=False).encode('utf-8'),
                                    file_name=f"Petrophysics_Eval_{well_name if well_name else 'Well'}.csv",
                                    mime="text/csv"
                                )

                                # رسم 5 مسارات متكاملة (5-Track Composite Plot)
                                subsection_title("5-track composite petrophysical log")
                                fig_5 = make_subplots(
                                    rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02,
                                    column_widths=[0.20, 0.18, 0.22, 0.22, 0.18],
                                    subplot_titles=("GR", "Vshale", "Resistivity (RT)", "Porosity (PHIE)", "Sw & Net Pay")
                                )

                                # Track 1: GR
                                fig_5.add_trace(go.Scatter(x=df_zone[gr_col], y=df_zone[depth_col], name="GR", line=dict(color="#34d399", width=1.5)), row=1, col=1)
                                fig_5.add_vline(x=gr_min, line_dash="dot", line_color="yellow", row=1, col=1)
                                fig_5.add_vline(x=gr_max, line_dash="dot", line_color="gray", row=1, col=1)

                                # Track 2: Vshale
                                fig_5.add_trace(go.Scatter(x=df_zone['VSH'], y=df_zone[depth_col], name="Vshale", fill='tozerox', fillcolor='rgba(210, 153, 34, 0.3)', line=dict(color="#fbbf24", width=1.5)), row=1, col=2)
                                fig_5.add_vline(x=vsh_cut, line_dash="dash", line_color="#fb7185", row=1, col=2)
                                fig_5.update_xaxes(range=[0, 1], row=1, col=2)

                                # Track 3: Resistivity (Log)
                                fig_5.add_trace(go.Scatter(x=df_zone[rt_col], y=df_zone[depth_col], name="RT", line=dict(color="#fb7185", width=1.5)), row=1, col=3)
                                fig_5.update_xaxes(type="log", row=1, col=3)

                                # Track 4: Porosity
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIT'], y=df_zone[depth_col], name="PHIT", line=dict(color="#8b949e", width=1, dash='dot')), row=1, col=4)
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIE'], y=df_zone[depth_col], name="PHIE", fill='tozerox', fillcolor='rgba(88, 166, 255, 0.3)', line=dict(color="#6d9cff", width=1.5)), row=1, col=4)
                                fig_5.add_vline(x=por_cut, line_dash="dash", line_color="#fb7185", row=1, col=4)
                                fig_5.update_xaxes(range=[0.4, 0], row=1, col=4)

                                # Track 5: Sw & Net Pay Flag
                                fig_5.add_trace(go.Scatter(x=df_zone['SW'], y=df_zone[depth_col], name="Sw", fill='tozerox', fillcolor='rgba(79, 163, 255, 0.35)', line=dict(color="#60a5fa", width=1.5)), row=1, col=5)
                                fig_5.add_trace(go.Scatter(x=df_zone['NET_PAY'], y=df_zone[depth_col], name="Net Pay Flag", fill='tozerox', fillcolor='rgba(63, 185, 80, 0.45)', line=dict(color="#34d399", width=0.5)), row=1, col=5)
                                fig_5.add_vline(x=sw_cut, line_dash="dash", line_color="#fb7185", row=1, col=5)
                                fig_5.update_xaxes(range=[1, 0], row=1, col=5)

                                fig_5.update_yaxes(autorange="reversed", title_text="Depth")
                                fig_5.update_layout(height=850, template="sirte", hovermode="y unified", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', legend=dict(orientation="h", y=1.05))
                                plotly_chart(fig_5)

                    # ---------------- SUB-TAB 2: CROSSPLOTS ----------------
                    with sub_xplot:
                        subsection_title("Petrophysical crossplots · lithology & fluid identification")
                        xp1, xp2 = st.columns(2)
                        with xp1:
                            if rhob_col != "None" and nphi_col != "None":
                                fig_nd = go.Figure(data=go.Scatter(
                                    x=df_zone[nphi_col], y=df_zone[rhob_col], mode='markers',
                                    marker=dict(size=6, color=df_zone[gr_col], colorscale='Viridis', showscale=True, colorbar=dict(title="GR")),
                                    text=df_zone[depth_col], hovertemplate="NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<br>Depth: %{text}"
                                ))
                                fig_nd.update_yaxes(autorange="reversed", title_text="Bulk Density RHOB (g/cc)")
                                fig_nd.update_xaxes(title_text="Neutron Porosity NPHI (v/v)")
                                fig_nd.update_layout(title="Neutron-Density Crossplot (Colored by GR)", height=450, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                plotly_chart(fig_nd)
                            else:
                                st.info("ℹ️ Map both Density (RHOB) and Neutron (NPHI) to view the Neutron-Density Crossplot.")

                        with xp2:
                            # Pickett Plot (Log RT vs Log Porosity proxy or GR vs RT)
                            fig_gr_rt = go.Figure(data=go.Scatter(
                                x=df_zone[gr_col], y=df_zone[rt_col], mode='markers',
                                marker=dict(size=6, color=df_zone[depth_col], colorscale='Plasma', showscale=True, colorbar=dict(title="Depth"))
                            ))
                            fig_gr_rt.update_yaxes(type="log", title_text="Resistivity RT (ohm.m)")
                            fig_gr_rt.update_xaxes(title_text="Gamma Ray GR (API)")
                            fig_gr_rt.update_layout(title="GR vs Resistivity Diagnostic Plot", height=450, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                            plotly_chart(fig_gr_rt)

                    # ---------------- SUB-TAB 3: MACHINE LEARNING ----------------
                    with sub_ml:
                        subsection_title("Machine-learning suite · prediction & electrofacies")
                        from sklearn.ensemble import RandomForestRegressor
                        from sklearn.cluster import KMeans
                        from sklearn.preprocessing import StandardScaler
                        from sklearn.metrics import r2_score

                        ml_col1, ml_col2 = st.columns(2)

                        # 1. التنبؤ بسجل مفقود أو تكميل الفجوات (Synthetic Log Prediction)
                        with ml_col1:
                            st.markdown("**01 · Synthetic log prediction · Random Forest**")
                            avail_curves = [c for c in [gr_col, rt_col, rhob_col, nphi_col, dt_col] if c != "None" and c in df_work.columns]
                            if len(avail_curves) >= 2:
                                target_curve = st.selectbox("Select Target Curve to Predict / Fill Gaps", avail_curves, index=len(avail_curves)-1)
                                feature_curves = [c for c in avail_curves if c != target_curve]
                                
                                if st.button("Train model & predict curve"):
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
                                        
                                        st.success(f"Model trained. Training accuracy (R²): **{r2:.3f}**")
                                        
                                        fig_ml = go.Figure()
                                        fig_ml.add_trace(go.Scatter(x=train_df[target_curve], y=train_df[depth_col], name=f"Actual {target_curve}", line=dict(color="#6d9cff", width=1.5)))
                                        fig_ml.add_trace(go.Scatter(x=valid_pred_rows['Predicted'], y=valid_pred_rows[depth_col], name=f"AI Predicted {target_curve}", line=dict(color="#fb7185", width=1.5, dash='dash')))
                                        fig_ml.update_yaxes(autorange="reversed", title_text="Depth")
                                        fig_ml.update_layout(title=f"AI Synthetic Log: {target_curve}", height=500, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                        plotly_chart(fig_ml)
                                    else:
                                        st.warning("Not enough overlapping valid rows to train the ML model.")
                            else:
                                st.info("Upload at least 2 valid curves to use ML Log Prediction.")

                        # 2. التصنيف الآلي للسحنات (Electrofacies Clustering - KMeans)
                        with ml_col2:
                            st.markdown("**02 · Electrofacies clustering · K-Means**")
                            n_facies = st.slider("Number of Electrofacies (Clusters)", 2, 6, 4)
                            if st.button("Classify electrofacies"):
                                cluster_df = df_zone[[depth_col] + avail_curves].dropna().copy()
                                if len(cluster_df) > 10:
                                    scaler = StandardScaler()
                                    X_scaled = scaler.fit_transform(cluster_df[avail_curves])
                                    
                                    kmeans = KMeans(n_clusters=n_facies, random_state=42, n_init=10)
                                    cluster_df['Facies'] = kmeans.fit_predict(X_scaled) + 1
                                    
                                    st.success(f"Classified {len(cluster_df):,} depth points into {n_facies} electrofacies.")
                                    
                                    fig_fac = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.6, 0.4], subplot_titles=("GR Response", "AI Electrofacies"))
                                    fig_fac.add_trace(go.Scatter(x=cluster_df[gr_col], y=cluster_df[depth_col], name="GR", line=dict(color="#34d399")), row=1, col=1)
                                    fig_fac.add_trace(go.Bar(x=np.ones(len(cluster_df)), y=cluster_df[depth_col], orientation='h', marker=dict(color=cluster_df['Facies'], colorscale='Turbo'), name="Facies"), row=1, col=2)
                                    fig_fac.update_yaxes(autorange="reversed", title_text="Depth")
                                    fig_fac.update_layout(height=500, template="sirte", showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                    plotly_chart(fig_fac)
                                else:
                                    st.warning("Insufficient data points for clustering.")
                else:
                    st.warning("Please map Depth, Gamma Ray, and Resistivity columns above.")
        else:
            empty_state(
                "log", "Petrophysics workspace",
                "Load a well log to begin",
                "Upload LAS, CSV, or Excel log data to map curves, evaluate reservoir quality, and generate a five-track interpretation.",
                ("Upload well log", "Map required curves", "Run evaluation"),
            )
# ================= TAB 1: AI-DCA =================
with tab1:
    section_header(
        "03", "Production forecasting",
        "AI decline-curve analysis",
        "Fit an Arps decline model to production history, forecast future rates, and estimate economic recoverable volume.",
        report_tag,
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
            time_col = c1.selectbox("Time / date column", df.columns, index=time_idx, key="dca_time")
            rate_col = c2.selectbox("Oil rate column (STB/D)", df.columns, index=rate_idx, key="dca_rate")
            plot_type = c3.selectbox("Y-axis scale", ["Logarithmic", "Linear"], key="dca_scale")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Run history matching & forecast", key="run_dca", type="primary"):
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
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        m1, m2, m3, m4 = st.columns(4)
                        m1.markdown(metric_card("Initial Rate (qi)", f"{qi_opt:.0f}", "STB/D", "#6d9cff"), unsafe_allow_html=True)
                        m2.markdown(metric_card("Decline (b-factor)", f"{b_opt:.2f}", "", "#34d399"), unsafe_allow_html=True)
                        m3.markdown(metric_card("Decline Rate (di)", f"{di_opt:.3f}", "/m", "#fbbf24"), unsafe_allow_html=True)
                        m4.markdown(metric_card("Economic EUR", f"{eur_eco/1000:.1f}", "MSTB", "#fb7185"), unsafe_allow_html=True)
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name='History', marker=dict(color='#8b949e', size=6)))
                        fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name='AI Forecast', line=dict(color='#6d9cff', width=3)))
                        fig.add_hline(y=economic_limit, line_dash="dot", line_color="#fb7185", annotation_text="Economic Limit")
                        
                        yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                        fig.update_layout(title=f"Decline Curve Analysis - {report_tag}", yaxis_type=yaxis_type, xaxis_title="Producing Months", yaxis_title="Oil Rate (STB/D)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                        plotly_chart(fig)
                    except RuntimeError:
                        st.error("AI Failed to converge.")
                else:
                    st.warning("Insufficient valid production data.")
        else:
            st.error("Could not read data.")
    else:
        empty_state(
            "decline", "Forecasting workspace",
            "Build a forecast from production history",
            "Upload time-series production data to run history matching and project the economic life of the well.",
            ("Upload production data", "Select rate column", "Run forecast"),
        )

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    section_header(
        "04", "Probabilistic volumetrics",
        "Monte Carlo OOIP assessment",
        "Combine uncertainty ranges for reservoir properties and quantify proven, probable, and possible oil in place.",
        report_tag,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        input_group("Area (Acres)")
        area_min = st.number_input("Min", value=100.0, key="a_min")
        area_ml = st.number_input("Most Likely", value=250.0, key="a_ml")
        area_max = st.number_input("Max", value=400.0, key="a_max")
    with c2:
        input_group("Net Pay Thickness (ft)")
        thick_min = st.number_input("Min", value=30.0, key="h_min")
        thick_ml = st.number_input("Most Likely", value=50.0, key="h_ml")
        thick_max = st.number_input("Max", value=80.0, key="h_max")
    with c3:
        input_group("Porosity (%)")
        poro_min = st.number_input("Min", value=10.0, key="p_min")
        poro_ml = st.number_input("Most Likely", value=15.0, key="p_ml")
        poro_max = st.number_input("Max", value=20.0, key="p_max")
        
    st.markdown("<br>", unsafe_allow_html=True)
    c4, c5 = st.columns(2)
    with c4:
        input_group("Water Saturation, Sw (%)")
        sw_min = st.number_input("Min", value=15.0, key="sw_min")
        sw_ml = st.number_input("Most Likely", value=20.0, key="sw_ml")
        sw_max = st.number_input("Max", value=25.0, key="sw_max")
    with c5:
        input_group("Formation Volume Factor, Boi")
        boi_min = st.number_input("Min", value=1.15, key="b_min")
        boi_ml = st.number_input("Most Likely", value=1.20, key="b_ml")
        boi_max = st.number_input("Max", value=1.25, key="b_max")
    
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Run Monte Carlo simulation", type="primary"):
        if (area_min <= area_ml <= area_max) and (thick_min <= thick_ml <= thick_max) and (poro_min <= poro_ml <= poro_max) and (sw_min <= sw_ml <= sw_max) and (boi_min <= boi_ml <= boi_max):
            N = 10000
            area_dist = np.random.triangular(area_min, area_ml, area_max, N)
            thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
            poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
            sw_dist = np.random.triangular(sw_min/100, sw_ml/100, sw_max/100, N)
            boi_dist = np.random.triangular(boi_min, boi_ml, boi_max, N)
            
            ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
            p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
            
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.markdown(metric_card("P90 (Proven)", f"{p90/1e6:.2f}", "MMSTB", "#fbbf24"), unsafe_allow_html=True)
            m2.markdown(metric_card("P50 (Probable)", f"{p50/1e6:.2f}", "MMSTB", "#34d399"), unsafe_allow_html=True)
            m3.markdown(metric_card("P10 (Possible)", f"{p10/1e6:.2f}", "MMSTB", "#6d9cff"), unsafe_allow_html=True)
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#34d399', opacity=0.8)])
            fig2.update_layout(title=f"OOIP Probability Distribution - {report_tag}", xaxis_title="OOIP (MMSTB)", yaxis_title="Frequency", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig2)
        else:
            st.error("Ensure Min <= Most Likely <= Max for all input variables.")

# ================= TAB 3: PVT CALCULATOR =================
with tab3:
    section_header(
        "05", "Fluid properties",
        "PVT correlation studio",
        "Calculate black-oil and gas properties against pressure with Standing correlations. Inputs update every chart and table.",
        report_tag,
    )
    
    col_input, col_output = st.columns([1, 3])
    
    with col_input:
        input_group("Reservoir")
        p_res = st.number_input("Reservoir pressure (psi)", value=4200.0, step=100.0)
        t_res = st.number_input("Reservoir temperature (°F)", value=250.0, step=10.0)
        
        input_group("Oil")
        api = st.number_input("Oil gravity (°API)", value=32.0, step=1.0)
        rsi = st.number_input("Initial GOR, Rsi (scf/STB)", value=412.0, step=10.0)
        
        input_group("Gas & Water")
        yg = st.number_input("Gas gravity (air = 1)", value=0.85, step=0.01)
        co2 = st.number_input("CO₂ (%)", value=2.0, step=0.1)
        n2 = st.number_input("N₂ (%)", value=1.0, step=0.1)
        h2s = st.number_input("H₂S (ppm)", value=8.0, step=1.0)
        water_cut = st.number_input("Water cut (%)", value=0.0, step=1.0)
    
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
        t1.markdown(top_metric_pvt("Bubble point, Pb (psi)", f"{pb:,.0f}"), unsafe_allow_html=True)
        t2.markdown(top_metric_pvt("Bo at Pb (bbl/STB)", f"{bo_pb:.3f}"), unsafe_allow_html=True)
        t3.markdown(top_metric_pvt("Oil viscosity at Pb (cP)", f"{mu_ob:.4f}"), unsafe_allow_html=True)
        t4.markdown(top_metric_pvt("z at reservoir pressure", f"{abs(z_res):.4f}"), unsafe_allow_html=True)
        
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
            
        subsection_title("Oil properties")
        c_oil1, c_oil2 = st.columns(2)
        with c_oil1:
            fig_rs = go.Figure()
            fig_rs.add_trace(go.Scatter(x=p_arr, y=rs_arr, mode='lines+markers', line=dict(color='#f6ad55', width=3), name='Rs'))
            fig_rs.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            plotly_chart(format_plot_pvt(fig_rs, "Solution gas-oil ratio, Rs (scf/STB)", ""))
        with c_oil2:
            fig_bo = go.Figure()
            fig_bo.add_trace(go.Scatter(x=p_arr, y=bo_arr, mode='lines+markers', line=dict(color='#2dd4bf', width=3), name='Bo'))
            fig_bo.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            plotly_chart(format_plot_pvt(fig_bo, "Oil formation volume factor, Bo (bbl/STB)", ""))
            
        subsection_title("Gas properties")
        c_gas1, c_gas2 = st.columns(2)
        with c_gas1:
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=p_arr, y=z_arr, mode='lines+markers', line=dict(color='#5b8cff', width=3), name='z'))
            fig_z.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            plotly_chart(format_plot_pvt(fig_z, "Gas z-factor", ""))
        with c_gas2:
            fig_bg = go.Figure()
            fig_bg.add_trace(go.Scatter(x=p_arr, y=bg_arr, mode='lines+markers', line=dict(color='#f472b6', width=3), name='Bg'))
            fig_bg.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            plotly_chart(format_plot_pvt(fig_bg, "Gas formation volume factor, Bg (rcf/scf)", ""))

        subsection_title("Results table")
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
            label="Download PVT CSV",
            data=csv_data,
            file_name=f"PVT_Export_{field_name}_{well_name}.csv" if field_name else "PVT_Export.csv",
            mime="text/csv",
            help="Download the PVT table for reservoir simulation"
        )
        st.dataframe(df_results, height=250, width='stretch')

# ================= TAB 4: RelPerm (ECLIPSE SWOF) =================
with tab4:
    section_header(
        "06", "Rock-fluid properties",
        "Corey relative permeability",
        "Generate drainage relative-permeability curves and export a simulation-ready ECLIPSE SWOF table.",
        report_tag,
    )
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input("Connate Water (Swc)", min_value=0.01, max_value=0.50, value=0.20, step=0.01)
    sor = c2.number_input("Residual Oil (Sorw)", min_value=0.01, max_value=0.50, value=0.25, step=0.01)
    nw = c3.number_input("Water Exponent (nw)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    no = c4.number_input("Oil Exponent (no)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1-sor, 30)
        krw_array = 0.3 * (((sw_array - swc) / (1 - swc - sor)) ** nw)
        kro_array = 0.8 * (((1 - sw_array - sor) / (1 - swc - sor)) ** no)
        pc_array = np.zeros_like(sw_array)
        
        col_plot, col_data = st.columns([2, 1])
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name='Krw (Water)', line=dict(color='#6d9cff', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name='Krow (Oil)', line=dict(color='#34d399', width=4)))
            fig3.update_layout(title=f"Relative Permeability Curves - {report_tag}", xaxis_title="Sw", yaxis_title="Kr", xaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), height=450)
            plotly_chart(fig3)
            
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            subsection_title("ECLIPSE SWOF table")
            
            swof_csv_data = swof_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download SWOF CSV",
                data=swof_csv_data,
                file_name=f"SWOF_RelPerm_{field_name}_{well_name}.csv" if field_name else "SWOF_RelPerm.csv",
                mime="text/csv",
                help="Download the SWOF table for reservoir simulation"
            )
            st.dataframe(swof_df.style.format("{:.4f}"), height=350, width='stretch')
    else:
        st.error("Invalid saturations! (Swc + Sorw) must be less than 1.0.")

# ================= TAB 5: 11-TOOLKIT =================
with tab5:
    section_header(
        "07", "Engineering utilities",
        "Reservoir engineering toolkit",
        "A focused collection of inflow, material-balance, well-test, and fluid-property calculators.",
        report_tag,
    )
    
    with st.expander("01   Two-phase IPR · Vogel"):
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input("Reservoir Pres (Pr)", value=3000.0, key='v_pr')
        pb_v = v2.number_input("Bubble Point (Pb)", value=3000.0, key='v_pb')
        q_test = v3.number_input("Test Rate (STB/D)", value=1000.0, key='v_q')
        pwf_test = v4.number_input("Test Pwf (psi)", value=2000.0, key='v_pwf')
        if st.button("Generate IPR Curve", key='btn_vogel'):
            if pwf_test < pr_v:
                qmax = q_test / (1 - 0.2*(pwf_test/pr_v) - 0.8*(pwf_test/pr_v)**2)
                pwf_arr = np.linspace(0, pr_v, 20)
                q_arr = qmax * (1 - 0.2*(pwf_arr/pr_v) - 0.8*(pwf_arr/pr_v)**2)
                fig_ipr = go.Figure()
                fig_ipr.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode='lines', name='Vogel IPR', line=dict(color='#34d399', width=4)))
                fig_ipr.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode='markers', name='Test Point', marker=dict(color='#fb7185', size=12)))
                fig_ipr.update_layout(title=f"AOF (Qmax): {qmax:.0f} STB/D | {report_tag}", xaxis_title="Rate (STB/D)", yaxis_title="Pwf (psi)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                plotly_chart(fig_ipr)

    with st.expander("02   Horizontal well productivity · Joshi"):
        j1, j2, j3, j4 = st.columns(4)
        kh_j = j1.number_input("Horizontal Perm (md)", value=50.0, key='j_kh')
        kv_j = j2.number_input("Vertical Perm (md)", value=5.0, key='j_kv')
        h_j = j3.number_input("Reservoir Height (ft)", value=40.0, key='j_h')
        L_j = j4.number_input("Horizontal Length (ft)", value=2000.0, key='j_l')
        j5, j6, j7, j8 = st.columns(4)
        re_j = j5.number_input("Drainage Radius (ft)", value=1500.0, key='j_re')
        rw_j = j6.number_input("Wellbore Radius (ft)", value=0.328, key='j_rw')
        mu_j = j7.number_input("Viscosity (cp)", value=1.2, key='j_mu')
        dP_j = j8.number_input("Drawdown dP (psi)", value=500.0, key='j_dp')
        
        if st.button("Calculate Flow Rates", key='btn_joshi'):
            beta = np.sqrt(kh_j / kv_j)
            a_j = (L_j / 2) * (0.5 + np.sqrt(0.25 + (2 * re_j / L_j)**2))
            denom_h = np.log((a_j + np.sqrt(a_j**2 - (L_j/2)**2)) / (L_j/2)) + (beta * h_j / L_j) * np.log(beta * h_j / (2 * rw_j))
            Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * denom_h)
            Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * np.log(re_j / rw_j))
            
            st.markdown("<br>", unsafe_allow_html=True)
            r1, r2, r3 = st.columns(3)
            r1.markdown(metric_card("Horizontal Rate", f"{Qh:.0f}", "STB/D", "#6d9cff"), unsafe_allow_html=True)
            r2.markdown(metric_card("Vertical Rate", f"{Qv:.0f}", "STB/D", "#8b949e"), unsafe_allow_html=True)
            r3.markdown(metric_card("Productivity Multiplier", f"{Qh/Qv:.1f}x", "", "#34d399"), unsafe_allow_html=True)

    with st.expander("03   Nodal analysis · IPR/VLP"):
        n1, n2, n3, n4 = st.columns(4)
        pr_n = n1.number_input("Reservoir Pres (Pr)", value=2500.0, key='n_pr')
        pi_n = n2.number_input("PI (J)", value=2.5, key='n_pi')
        pwh_n = n3.number_input("THP (psi)", value=200.0, key='n_pwh')
        tvd_n = n4.number_input("TVD (ft)", value=5000.0, key='n_tvd')
        
        if st.button("Plot Nodal Analysis", key='btn_nodal'):
            q_arr_n = np.linspace(0, pr_n * pi_n * 1.2, 50)
            ipr_p = np.where(pr_n - (q_arr_n / pi_n) < 0, 0, pr_n - (q_arr_n / pi_n))
            vlp_p = pwh_n + (0.433 * 0.85 * tvd_n) + 0.0001 * (q_arr_n ** 1.8)
            
            fig_nodal = go.Figure()
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode='lines', name='IPR', line=dict(color='#34d399', width=4)))
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode='lines', name='VLP', line=dict(color='#fbbf24', width=4)))
            fig_nodal.update_layout(title=f"Nodal Analysis - {report_tag}", xaxis_title="Rate (STB/D)", yaxis_title="Pressure (psi)", yaxis_range=[0, pr_n+500], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig_nodal)

    with st.expander("04   Water coning · critical rate"):
        w1, w2, w3, w4 = st.columns(4)
        kh_w = w1.number_input("Permeability (md)", value=50.0, key='c_kh')
        h_w = w2.number_input("Oil Thickness (ft)", value=50.0, key='c_h')
        hp_w = w3.number_input("Perf Interval (ft)", value=20.0, key='c_hp')
        sg_w = w4.number_input("Density Diff g/cc", value=0.25, key='c_sg')
        if st.button("Calculate Critical Rate", key='btn_cone'):
            Qc = (0.00708 * kh_w * (sg_w * 0.433) * (h_w**2 - hp_w**2)) / (1.2 * 1.15 * np.log(1000.0 / 0.328))
            st.error(f"🚨 **Critical Oil Rate (Qc) for {report_tag}:** {Qc:.0f} STB/D")

    with st.expander("05   Gas material balance · P/Z"):
        pz_df = pd.DataFrame({"Pressure (psi)": [4000, 3500, 3000], "Z-factor": [0.85, 0.82, 0.80], "Gp (BSCF)": [0, 15, 32]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key='pz_data')
        if st.button("Calculate OGIP", key='btn_pz'):
            try:
                p_arr, z_arr, gp_arr = edited_pz["Pressure (psi)"].values, edited_pz["Z-factor"].values, edited_pz["Gp (BSCF)"].values
                slope, intercept = np.polyfit(gp_arr, p_arr / z_arr, 1)
                ogip = -intercept / slope
                
                fig_pz = go.Figure()
                fig_pz.add_trace(go.Scatter(x=gp_arr, y=p_arr/z_arr, mode='markers', name='Data', marker=dict(size=12, color='#fb7185')))
                fig_pz.add_trace(go.Scatter(x=np.linspace(0, ogip, 20), y=slope * np.linspace(0, ogip, 20) + intercept, mode='lines', name='Trend', line=dict(dash='dash', color='#6d9cff')))
                fig_pz.update_layout(title=f"Estimated OGIP: {ogip:.1f} BSCF | {report_tag}", xaxis_title="Gp (BSCF)", yaxis_title="P/Z (psi)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                plotly_chart(fig_pz)
            except:
                st.error("Invalid data.")

    with st.expander("06   Horner build-up test"):
        h1, h2, h3, h4 = st.columns(4)
        q_h = h1.number_input("Rate (STB/D)", value=500.0, key='h_q')
        bo_h = h2.number_input("Bo", value=1.2, key='h_bo')
        mu_h = h3.number_input("Viscosity (cp)", value=1.5, key='h_mu')
        h_h = h4.number_input("Net Pay (ft)", value=40.0, key='h_h')
        s1, s2 = st.columns(2)
        slope = s1.number_input("Horner Slope m (psi/cycle)", value=50.0, key='h_m')
        p1hr = s2.number_input("P at 1 hr (psi)", value=2500.0, key='h_p1')
        if st.button("Calculate Permeability", key='btn_horner'):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope) * h_h)
            st.success(f"**Calculated Permeability (k) for {report_tag}:** {k_val:.1f} md")

    with st.expander("07   Fractional flow · waterflood"):
        f1, f2 = st.columns(2)
        mu_oil = f1.number_input("Oil Viscosity (cp)", value=2.5, key='f_muo')
        mu_wat = f2.number_input("Water Viscosity (cp)", value=0.8, key='f_muw')
        if st.button("Plot Fractional Flow", key='btn_fw'):
            sw_f = np.linspace(0.2, 0.8, 50)
            krw_f = 0.3 * ((sw_f - 0.2) / 0.6)**2
            kro_f = 0.8 * ((0.8 - sw_f) / 0.6)**2
            fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
            fig_fw = go.Figure()
            fig_fw.add_trace(go.Scatter(x=sw_f, y=fw, mode='lines', name='Fractional Flow', line=dict(color='#6d9cff', width=4)))
            fig_fw.update_layout(title=f"Water Fractional Flow - {report_tag}", xaxis_title="Sw", yaxis_title="Water Cut (fw)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#a7b7ca'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig_fw)

    with st.expander("08   Radial flow · Darcy"):
        d1, d2, d3, d4 = st.columns(4)
        k_d = d1.number_input("Permeability (md)", value=50.0, key='d_k')
        h_d = d2.number_input("Net Pay (ft)", value=30.0, key='d_h')
        pr_d = d3.number_input("Reservoir Pres (psi)", value=2500.0, key='d_pr')
        pwf_d = d4.number_input("Bottomhole Pres (psi)", value=1500.0, key='d_pwf')
        d5, d6, d7, d8 = st.columns(4)
        mu_d = d5.number_input("Viscosity (cp)", value=1.2, key='d_mu')
        bo_d = d6.number_input("Bo (rb/stb)", value=1.15, key='d_bo')
        re_d = d7.number_input("Drainage Radius (ft)", value=1490.0, key='d_re')
        skin_d = d8.number_input("Skin Factor", value=2.0, key='d_skin')
        if st.button("Calculate Flow Rate", key='btn_darcy'):
            q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * (np.log(re_d/0.328) - 0.75 + skin_d))
            st.success(f"**Theoretical Rate (Q) for {report_tag}:** {q_darcy:.1f} STB/D")

    with st.expander("09   Productivity index & AOF"):
        pi1, pi2, pi3 = st.columns(3)
        q_pi = pi1.number_input("Test Rate (STB/D)", value=1200.0, key='pi_q')
        pr_pi = pi2.number_input("Res. Pressure (psi)", value=2800.0, key='pi_pr')
        pwf_pi = pi3.number_input("FBHP (psi)", value=1800.0, key='pi_pwf')
        if st.button("Calculate PI", key='btn_pi'):
            if pr_pi > pwf_pi:
                j_pi = q_pi / (pr_pi - pwf_pi)
                st.info(f"**PI:** {j_pi:.2f} STB/D/psi &nbsp;&nbsp;|&nbsp;&nbsp; **AOF:** {j_pi * pr_pi:.0f} STB/D")

    with st.expander("10   Gas initially in place"):
        g1, g2, g3, g4, g5 = st.columns(5)
        a_g = g1.number_input("Area (Acres)", value=640.0, key='g_a')
        h_g = g2.number_input("Thickness (ft)", value=50.0, key='g_h')
        p_g = g3.number_input("Porosity (%)", value=15.0, key='g_p')
        sw_g = g4.number_input("Sw (%)", value=20.0, key='g_sw')
        bgi_g = g5.number_input("Bgi (rcf/scf)", value=0.005, key='g_bgi')
        if st.button("Calculate GIIP", key='btn_giip'):
            giip = 43560 * a_g * h_g * (p_g/100) * (1 - sw_g/100) / bgi_g
            st.success(f"**Calculated GIIP for {report_tag}:** {giip / 1e9:.2f} BSCF")

    with st.expander("11   API ↔ specific gravity"):
        a1, a2 = st.columns(2)
        api_conv = a1.number_input("Oil API Gravity", value=35.0, key='api_val')
        sg_conv = 141.5 / (131.5 + api_conv)
        a2.info(f"**Specific Gravity (SG):** {sg_conv:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Density:** {sg_conv * 62.4:.1f} lb/ft³")

# ================= FOOTER =================
render_footer(logo_b64)
