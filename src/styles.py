"""
Predictd - Futuristic Glassmorphism Styles
"""

import streamlit as st
import pandas as pd


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-base: #060A14;
    --bg-elevated: #0E1626;
    --bg-surface: rgba(14, 22, 38, 0.6);
    --border-subtle: rgba(255, 255, 255, 0.06);
    --border-accent: rgba(0, 229, 255, 0.2);
    --text-primary: #EEF2FA;
    --text-secondary: #8B9AC2;
    --text-muted: #5A6A8C;
    --cyan: #00E5FF;
    --violet: #7C4DFF;
    --mint: #00FFA3;
    --amber: #FFB020;
    --danger: #FF3D71;
    --grid-color: rgba(0, 229, 255, 0.025);
}

.stApp {
    background:
        radial-gradient(ellipse at 0% 0%, rgba(0, 229, 255, 0.08) 0%, transparent 45%),
        radial-gradient(ellipse at 100% 100%, rgba(124, 77, 255, 0.06) 0%, transparent 45%),
        repeating-linear-gradient(0deg, var(--grid-color) 0px, var(--grid-color) 1px, transparent 1px, transparent 40px),
        repeating-linear-gradient(90deg, var(--grid-color) 0px, var(--grid-color) 1px, transparent 1px, transparent 40px),
        var(--bg-base);
    background-attachment: fixed;
    color: var(--text-primary);
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] {
    display: none !important;
}

/* ==== TOP BAR ==== */
.top-bar {
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 18px 0;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 28px;
    overflow: hidden;
    position: relative;
}
.brand-mark {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.18em;
    background: linear-gradient(90deg, var(--cyan), var(--violet));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    white-space: nowrap;
}
.brand-mark svg { flex-shrink: 0; }
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    background: rgba(0, 255, 163, 0.06);
    border: 1px solid rgba(0, 255, 163, 0.28);
    border-radius: 20px;
    color: var(--mint);
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.18em;
    white-space: nowrap;
}
.pulse-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--mint);
    box-shadow: 0 0 10px var(--mint);
    animation: pulse 1.8s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(1.4); }
}
.ticker-wrap {
    flex: 1;
    overflow: hidden;
    -webkit-mask-image: linear-gradient(90deg, transparent, black 8%, black 92%, transparent);
    mask-image: linear-gradient(90deg, transparent, black 8%, black 92%, transparent);
    height: 20px;
}
.ticker {
    display: inline-block;
    white-space: nowrap;
    animation: ticker 45s linear infinite;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-secondary);
    line-height: 20px;
}
.ticker span { margin-right: 36px; }
.ticker b { color: var(--cyan); font-weight: 600; }
.ticker i { color: var(--mint); font-style: normal; font-weight: 600; }
@keyframes ticker {
    from { transform: translateX(0); }
    to { transform: translateX(-50%); }
}
.clock {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-muted);
    letter-spacing: 0.15em;
    white-space: nowrap;
}

/* ==== HUD CARD ==== */
.hud-card {
    position: relative;
    background: linear-gradient(145deg, rgba(14, 22, 38, 0.92), rgba(14, 22, 38, 0.55));
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 22px 24px 18px;
    margin-bottom: 12px;
    overflow: hidden;
    transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
}
.hud-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--card-accent, var(--cyan)), transparent);
    opacity: 0.55;
    transition: opacity 0.3s;
}
.hud-card::after {
    content: '';
    position: absolute;
    inset: 10px;
    background:
        linear-gradient(to right, var(--card-accent, var(--cyan)) 10px, transparent 10px) top left / 10px 1px no-repeat,
        linear-gradient(to bottom, var(--card-accent, var(--cyan)) 10px, transparent 10px) top left / 1px 10px no-repeat,
        linear-gradient(to left, var(--card-accent, var(--cyan)) 10px, transparent 10px) top right / 10px 1px no-repeat,
        linear-gradient(to bottom, var(--card-accent, var(--cyan)) 10px, transparent 10px) top right / 1px 10px no-repeat,
        linear-gradient(to right, var(--card-accent, var(--cyan)) 10px, transparent 10px) bottom left / 10px 1px no-repeat,
        linear-gradient(to top, var(--card-accent, var(--cyan)) 10px, transparent 10px) bottom left / 1px 10px no-repeat,
        linear-gradient(to left, var(--card-accent, var(--cyan)) 10px, transparent 10px) bottom right / 10px 1px no-repeat,
        linear-gradient(to top, var(--card-accent, var(--cyan)) 10px, transparent 10px) bottom right / 1px 10px no-repeat;
    opacity: 0.3;
    pointer-events: none;
    transition: opacity 0.35s;
}
.hud-card:hover {
    border-color: var(--card-accent, var(--cyan));
    transform: translateY(-3px);
    box-shadow: 0 16px 48px rgba(0, 229, 255, 0.12);
}
.hud-card:hover::before { opacity: 1; animation: borderPulse 2s ease-in-out infinite; }
.hud-card:hover::after { opacity: 0.6; }
@keyframes borderPulse {
    0%, 100% { opacity: 0.5; }
    50% { opacity: 1; }
}
.hud-icon {
    width: 22px; height: 22px;
    stroke: var(--card-accent, var(--cyan));
    fill: none;
    stroke-width: 1.6;
    stroke-linecap: round;
    stroke-linejoin: round;
    margin-bottom: 16px;
    opacity: 0.85;
}
.hud-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.22em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hud-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 34px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--card-accent, var(--cyan));
    line-height: 1;
    display: flex;
    align-items: baseline;
}
.hud-unit {
    font-size: 16px;
    font-weight: 600;
    opacity: 0.55;
    margin-left: 3px;
    letter-spacing: 0;
}
.hud-subtitle {
    font-size: 11px;
    color: var(--text-secondary);
    margin-top: 8px;
    letter-spacing: 0.02em;
}
.hud-delta {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 6px;
    margin-top: 12px;
    letter-spacing: 0.05em;
}
.hud-delta.up { color: var(--mint); background: rgba(0, 255, 163, 0.08); }
.hud-delta.down { color: var(--danger); background: rgba(255, 61, 113, 0.08); }
.hud-spark {
    display: block;
    width: 100%;
    height: 26px;
    margin-top: 12px;
    opacity: 0.7;
}

/* ==== SECTION HEADER ==== */
.section-block {
    margin: 36px 0 22px;
}
.section-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.28em;
    color: var(--text-muted);
    margin-bottom: 8px;
    text-transform: uppercase;
}
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 26px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--text-primary);
    margin: 0 0 14px 0;
    line-height: 1.2;
}
.section-line {
    height: 1px;
    background: linear-gradient(90deg, var(--cyan) 0%, var(--violet) 40%, transparent 100%);
    opacity: 0.55;
    width: 240px;
}

/* ==== TABS ==== */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(14, 22, 38, 0.55);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border-subtle);
    margin-bottom: 24px;
    backdrop-filter: blur(10px);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 10px;
    color: var(--text-secondary);
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    font-size: 13px;
    padding: 10px 22px;
    border: none;
    transition: all 0.25s ease;
    letter-spacing: 0.02em;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-primary);
    background: rgba(255, 255, 255, 0.03);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.14), rgba(124, 77, 255, 0.14)) !important;
    color: var(--cyan) !important;
    box-shadow: inset 0 0 0 1px rgba(0, 229, 255, 0.35), 0 4px 20px rgba(0, 229, 255, 0.1) !important;
    font-weight: 600 !important;
}

/* ==== SIDEBAR ==== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1220 0%, #060A14 100%);
    border-right: 1px solid var(--border-subtle);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary);
    font-size: 12px;
}
.sb-brand {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.2em;
    background: linear-gradient(90deg, var(--cyan), var(--violet));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 2px;
}
.sb-section {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 0.28em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin: 22px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border-subtle);
}
.sb-status {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 14px;
    background: rgba(0, 255, 163, 0.05);
    border: 1px solid rgba(0, 255, 163, 0.22);
    border-radius: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--mint);
    letter-spacing: 0.1em;
    margin-bottom: 10px;
    font-weight: 600;
}
.signal-bars {
    display: flex;
    gap: 3px;
    align-items: flex-end;
    height: 14px;
    margin-left: auto;
}
.signal-bar {
    width: 3px;
    background: var(--mint);
    border-radius: 1px;
    animation: signal 1.5s ease-in-out infinite;
}
.signal-bar:nth-child(1) { height: 30%; animation-delay: 0s; }
.signal-bar:nth-child(2) { height: 55%; animation-delay: 0.15s; }
.signal-bar:nth-child(3) { height: 80%; animation-delay: 0.3s; }
.signal-bar:nth-child(4) { height: 100%; animation-delay: 0.45s; }
@keyframes signal {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}
.sb-stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.03);
    font-size: 12px;
}
.sb-stat-row span:first-child {
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.sb-stat-row span:last-child {
    color: var(--text-primary);
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
}

/* ==== MATCH ROW ==== */
.match-row {
    background: linear-gradient(145deg, rgba(14, 22, 38, 0.55), rgba(14, 22, 38, 0.3));
    backdrop-filter: blur(10px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 8px;
    transition: all 0.25s ease;
    position: relative;
}
.match-row:hover {
    border-color: rgba(0, 229, 255, 0.28);
    background: linear-gradient(145deg, rgba(14, 22, 38, 0.75), rgba(14, 22, 38, 0.45));
    transform: translateX(3px);
}
.match-date {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 5px;
}
.match-teams {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 15px;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: 0.01em;
    margin-bottom: 8px;
}
.match-teams .vs {
    color: var(--text-muted);
    font-weight: 400;
    margin: 0 8px;
    font-size: 12px;
    letter-spacing: 0.1em;
}
.match-pick-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    background: rgba(0, 229, 255, 0.08);
    border: 1px solid rgba(0, 229, 255, 0.25);
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    color: var(--cyan);
    letter-spacing: 0.1em;
    margin-right: 6px;
}
.match-pick-badge.dc {
    background: rgba(124, 77, 255, 0.08);
    border-color: rgba(124, 77, 255, 0.25);
    color: var(--violet);
}
.match-prob-labels {
    display: flex;
    gap: 16px;
    margin-top: 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.05em;
}
.match-prob-labels .h { color: var(--cyan); }
.match-prob-labels .d { color: var(--amber); }
.match-prob-labels .a { color: var(--danger); }
.match-bars {
    display: flex;
    gap: 2px;
    height: 4px;
    border-radius: 2px;
    overflow: hidden;
    margin-top: 6px;
    background: rgba(255, 255, 255, 0.04);
}
.match-bar { height: 100%; transition: all 0.3s; }
.match-bar.h { background: linear-gradient(90deg, var(--cyan), #00B8CC); }
.match-bar.d { background: linear-gradient(90deg, var(--amber), #E09510); }
.match-bar.a { background: linear-gradient(90deg, var(--danger), #E02A5A); }

/* ==== SLIP ROW (with date column) ==== */
.slip-pick-row {
    display: grid;
    grid-template-columns: 20px 78px 100px 1fr 44px 40px;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    background: rgba(255, 255, 255, 0.02);
    border-radius: 8px;
    margin-bottom: 4px;
    font-size: 12px;
    transition: background 0.2s;
}
.slip-pick-row:hover { background: rgba(0, 229, 255, 0.04); }
.slip-pick-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: var(--text-muted);
    width: 14px;
    text-align: center;
}
.slip-pick-date {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: var(--text-muted);
    letter-spacing: 0.05em;
    text-transform: uppercase;
    white-space: nowrap;
}
.slip-pick-league {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    color: var(--text-secondary);
    padding: 2px 6px;
    background: rgba(255, 255, 255, 0.04);
    border-radius: 4px;
    letter-spacing: 0.03em;
    white-space: nowrap;
}
.slip-pick-teams {
    flex: 1;
    color: var(--text-primary);
    font-size: 12px;
    font-weight: 500;
}
.slip-pick-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    color: var(--cyan);
    padding: 2px 8px;
    border-radius: 4px;
    background: rgba(0, 229, 255, 0.1);
    letter-spacing: 0.08em;
    text-align: center;
}
.slip-pick-prob {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-muted);
    min-width: 40px;
    text-align: right;
}

/* ==== MEGA WEEKLY SLIPS ==== */
.mega-badge {
    display: inline-block;
    padding: 3px 10px;
    background: rgba(255, 176, 32, 0.15);
    border: 1px solid rgba(255, 176, 32, 0.4);
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    font-weight: 700;
    color: #FFB020;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.mega-odds {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFB020;
    line-height: 1;
    margin: 6px 0;
}
.mega-subline {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: var(--text-muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

/* ==== EXPANDER ==== */
.streamlit-expanderHeader {
    background: rgba(14, 22, 38, 0.6) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    color: var(--text-primary) !important;
    padding: 14px 18px !important;
    transition: all 0.2s;
}
.streamlit-expanderHeader:hover {
    border-color: rgba(0, 229, 255, 0.3) !important;
    background: rgba(14, 22, 38, 0.8) !important;
}
.streamlit-expanderContent {
    background: rgba(6, 10, 20, 0.7);
    border: 1px solid var(--border-subtle);
    border-top: none;
    border-radius: 0 0 12px 12px;
    padding: 16px;
}

/* ==== BUTTONS / INPUTS ==== */
.stButton > button {
    background: linear-gradient(135deg, var(--cyan) 0%, var(--violet) 100%);
    color: var(--bg-base);
    border: none;
    border-radius: 10px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 13px;
    padding: 10px 22px;
    letter-spacing: 0.03em;
    box-shadow: 0 4px 20px rgba(0, 229, 255, 0.25);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 28px rgba(0, 229, 255, 0.4);
}
.stSelectbox > div > div, .stMultiSelect > div > div {
    background: rgba(14, 22, 38, 0.7) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
}
.stSelectbox label, .stMultiSelect label, .stSlider label {
    color: var(--text-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    font-weight: 600 !important;
}

/* ==== METRICS (native) ==== */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(14, 22, 38, 0.7), rgba(14, 22, 38, 0.4));
    backdrop-filter: blur(14px);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: var(--cyan) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
}

/* ==== DATAFRAME ==== */
[data-testid="stDataFrame"] {
    background: rgba(14, 22, 38, 0.4);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.5rem;
}

/* ==== ALERTS ==== */
.stAlert {
    border-radius: 12px;
    backdrop-filter: blur(8px);
    border-left: 3px solid currentColor;
}

/* ==== DIVIDERS ==== */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0, 229, 255, 0.15), transparent);
    margin: 24px 0;
}

/* ==== TYPOGRAPHY ==== */
h1 { font-family: 'Space Grotesk', sans-serif !important; }
h2 { font-family: 'Space Grotesk', sans-serif !important; color: var(--text-primary); }
h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--text-primary); font-size: 16px !important; }
</style>
"""


# ============================================================================
# APPLY
# ============================================================================

def apply_custom_styles():
    st.markdown(CSS, unsafe_allow_html=True)


# ============================================================================
# HELPERS
# ============================================================================

def _html(content):
    """Render HTML reliably — bypasses markdown parsing that can escape SVG."""
    try:
        st.html(content)
    except AttributeError:
        st.markdown(content, unsafe_allow_html=True)


def make_sparkline(values, color="#00E5FF", width=100, height=26):
    """Return a single-line SVG string for a sparkline."""
    if not values or len(values) < 2:
        values = [0.5, 0.5]
    min_v, max_v = min(values), max(values)
    rng = (max_v - min_v) or 1
    pts = []
    for i, v in enumerate(values):
        x = i * width / (len(values) - 1)
        y = height - 2 - ((v - min_v) / rng) * (height - 4)
        pts.append(f"{x:.1f},{y:.1f}")
    path = " ".join(pts)
    return (
        f'<svg class="hud-spark" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none">'
        f'<polyline points="{path}" stroke="{color}" fill="none" '
        f'stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>'
        f'</svg>'
    )


ICONS = {
    'database': '<svg class="hud-icon" viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/></svg>',
    'target': '<svg class="hud-icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    'shield': '<svg class="hud-icon" viewBox="0 0 24 24"><path d="M12 2L3 6v6c0 5 3.5 9.5 9 10 5.5-.5 9-5 9-10V6l-9-4z"/><path d="M9 12l2 2 4-4"/></svg>',
    'ticket': '<svg class="hud-icon" viewBox="0 0 24 24"><path d="M3 8h18v4a2 2 0 000 4v2H3v-2a2 2 0 000-4V8z"/><path d="M9 8v8M15 8v8"/></svg>',
}


def hud_card(label, value, unit="", subtitle="", accent="#00E5FF", icon="target", spark=None, delta=None):
    spark_html = make_sparkline(spark, accent) if spark is not None else ""
    delta_html = ""
    if delta is not None:
        cls = "up" if delta >= 0 else "down"
        arrow = "▲" if delta >= 0 else "▼"
        delta_html = f'<div class="hud-delta {cls}">{arrow} {abs(delta):.1f}</div>'
    icon_html = ICONS.get(icon, ICONS['target'])

    html = (
        f'<div class="hud-card" style="--card-accent: {accent}">'
        f'{icon_html}'
        f'<div class="hud-label">{label}</div>'
        f'<div class="hud-value">{value}<span class="hud-unit">{unit}</span></div>'
        f'<div class="hud-subtitle">{subtitle}</div>'
        f'{delta_html}'
        f'{spark_html}'
        f'</div>'
    )
    _html(html)


def section_block(eyebrow, title):
    html = (
        f'<div class="section-block">'
        f'<div class="section-eyebrow">{eyebrow}</div>'
        f'<div class="section-title">{title}</div>'
        f'<div class="section-line"></div>'
        f'</div>'
    )
    _html(html)


def top_bar(ticker_items, clock):
    ticker_html = "".join(f"<span>{item}</span>" for item in ticker_items)
    ticker_html = ticker_html + ticker_html
    html = (
        f'<div class="top-bar">'
        f'<div class="brand-mark">'
        f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 010 20 15 15 0 010-20z"/>'
        f'</svg>'
        f'PREDICTD'
        f'</div>'
        f'<div class="live-badge"><span class="pulse-dot"></span>SYSTEM LIVE</div>'
        f'<div class="ticker-wrap"><div class="ticker">{ticker_html}</div></div>'
        f'<div class="clock">{clock}</div>'
        f'</div>'
    )
    _html(html)


def sidebar_brand():
    _html(
        '<div class="sb-brand">'
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        '<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 010 20 15 15 0 010-20z"/>'
        '</svg>'
        'PREDICTD'
        '</div>'
    )


def sidebar_section(title):
    _html(f'<div class="sb-section">{title}</div>')


def sidebar_status(text, color="#00FFA3"):
    _html(
        f'<div class="sb-status" style="color:{color};border-color:{color}30;background:{color}0A">'
        f'<span style="width:7px;height:7px;border-radius:50%;background:{color};box-shadow:0 0 8px {color}"></span>'
        f'{text}'
        f'<div class="signal-bars">'
        f'<div class="signal-bar" style="background:{color}"></div>'
        f'<div class="signal-bar" style="background:{color}"></div>'
        f'<div class="signal-bar" style="background:{color}"></div>'
        f'<div class="signal-bar" style="background:{color}"></div>'
        f'</div>'
        f'</div>'
    )


def sidebar_stat(label, value):
    _html(
        f'<div class="sb-stat-row">'
        f'<span>{label}</span>'
        f'<span>{value}</span>'
        f'</div>'
    )


def chart_theme(height=320, title=""):
    return dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#8B9AC2", size=11),
        title=dict(text=title, font=dict(family="Space Grotesk", size=13, color="#8B9AC2")),
        margin=dict(l=40, r=20, t=50, b=40),
        height=height,
        hoverlabel=dict(bgcolor="#0E1626", bordercolor="#00E5FF", font=dict(color="#EEF2FA")),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.04)", linecolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.06)", tickfont=dict(family="JetBrains Mono", size=10)
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.04)", linecolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.06)", tickfont=dict(family="JetBrains Mono", size=10)
        ),
    )


def render_match_row(row, market_view="Both (1X2 + DC)"):
    date_str = row['Date'].strftime('%a · %b %d').upper()
    home = row['HomeTeam']
    away = row['AwayTeam']

    prob_h = float(row.get('pred_home', 0))
    prob_d = float(row.get('pred_draw', 0))
    prob_a = float(row.get('pred_away', 0))

    if market_view == "1X2 Only":
        picks_html = f'<span class="match-pick-badge">{row["prediction"]}</span>'
    elif market_view == "DC Only":
        picks_html = f'<span class="match-pick-badge dc">{row.get("dc_prediction", "?")}</span>'
    else:
        picks_html = (
            f'<span class="match-pick-badge">{row["prediction"]}</span>'
            f'<span class="match-pick-badge dc">{row.get("dc_prediction", "?")}</span>'
        )

    h_pct = int(prob_h * 100)
    d_pct = int(prob_d * 100)
    a_pct = int(prob_a * 100)

    html = (
        f'<div class="match-row">'
        f'<div class="match-date">{date_str}</div>'
        f'<div class="match-teams">{home}<span class="vs">VS</span>{away}</div>'
        f'{picks_html}'
        f'<div class="match-prob-labels">'
        f'<span class="h">H · {h_pct}%</span>'
        f'<span class="d">D · {d_pct}%</span>'
        f'<span class="a">A · {a_pct}%</span>'
        f'</div>'
        f'<div class="match-bars">'
        f'<div class="match-bar h" style="width:{h_pct}%"></div>'
        f'<div class="match-bar d" style="width:{d_pct}%"></div>'
        f'<div class="match-bar a" style="width:{a_pct}%"></div>'
        f'</div>'
        f'</div>'
    )
    _html(html)


def render_slip_pick(row, category="regular"):
    """Render a single slip pick row with date included."""
    date_str = ""
    try:
        date_str = pd.to_datetime(row["Date"]).strftime("%a %b %d")
    except Exception:
        date_str = ""

    _html(
        f'<div class="slip-pick-row">'
        f'<span class="slip-pick-num">{int(row["pick_num"])}</span>'
        f'<span class="slip-pick-date">{date_str}</span>'
        f'<span class="slip-pick-league">{row["League"]}</span>'
        f'<span class="slip-pick-teams">{row["HomeTeam"]} vs {row["AwayTeam"]}</span>'
        f'<span class="slip-pick-badge">{row["prediction"]}</span>'
        f'<span class="slip-pick-prob">{row["probability"]*100:.0f}%</span>'
        f'</div>'
    )