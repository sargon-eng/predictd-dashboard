"""
Predictd Dashboard - Futuristic Glassmorphism Edition
"""

import streamlit as st
st.set_page_config(page_title="Predictd", layout="wide", page_icon="⚽")

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import glob
import os
import json
from datetime import datetime

from src.styles import (
    apply_custom_styles, hud_card, section_block, top_bar,
    sidebar_brand, sidebar_section, sidebar_status, sidebar_stat,
    chart_theme, render_match_row, render_slip_pick, make_sparkline,
)

apply_custom_styles()

IS_DEMO = st.query_params.get("demo") == "true"


# ============================================================================
# DATA LOADERS
# ============================================================================

def data_path(fn, live=None):
    snap = os.path.join("dashboard_data", fn)
    if os.path.exists(snap):
        return snap
    return os.path.join(live, fn) if live else snap


def find_latest(pattern, fallback):
    s = sorted(glob.glob(os.path.join("dashboard_data", pattern)))
    if s:
        return s[-1]
    l = sorted(glob.glob(os.path.join(fallback, pattern)))
    return l[-1] if l else None


@st.cache_data(ttl=60)
def load_predictions():
    p = find_latest("live_*.csv", "predictions")
    if not p:
        return pd.DataFrame()
    df = pd.read_csv(p)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    for std, alt in [('pred_home', 'prob_home'), ('pred_draw', 'prob_draw'), ('pred_away', 'prob_away')]:
        if std not in df.columns and alt in df.columns:
            df = df.rename(columns={alt: std})
    for c in ['pred_home', 'pred_draw', 'pred_away']:
        if c not in df.columns:
            df[c] = 0.333
    if 'dc_prediction' not in df.columns:
        ph = df['pred_home'].fillna(.333)
        pd_ = df['pred_draw'].fillna(.333)
        pa = df['pred_away'].fillna(.333)
        df['prob_1x'] = ph + pd_
        df['prob_x2'] = pd_ + pa
        df['prob_12'] = ph + pa
        import numpy as np
        df['dc_prediction'] = np.array(['1X', 'X2', '12'])[df[['prob_1x', 'prob_x2', 'prob_12']].values.argmax(1)]
    if 'League' not in df.columns:
        df['League'] = 'Unknown'
    return df


@st.cache_data(ttl=60)
def load_slips():
    p = find_latest("bet_slips_*.csv", "predictions")
    if not p:
        return pd.DataFrame()
    df = pd.read_csv(p)
    if df.empty:
        return df
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    return df


@st.cache_data(ttl=60)
def load_slip_acc():
    for cand in ["dashboard_data/bet_slip_accuracy.csv", "logs/bet_slip_accuracy.csv"]:
        if os.path.exists(cand):
            try:
                return pd.read_csv(cand)
            except Exception:
                return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data(ttl=60)
def load_acc_summary():
    try:
        p = data_path("accuracy_summary.csv", "logs")
        df = pd.read_csv(p)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_acc_log():
    try:
        p = data_path("accuracy_log.csv", "logs")
        df = pd.read_csv(p)
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_adaptive():
    try:
        p = data_path("adaptive_status.json", "logs")
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


# ============================================================================
# LOAD + COMPUTE
# ============================================================================

preds = load_predictions()
slips = load_slips()
slip_acc = load_slip_acc()
acc = load_acc_summary()
log = load_acc_log()
adaptive = load_adaptive()

now = datetime.now()
today = pd.Timestamp.now().normalize()

total_matches = int(acc.iloc[-1]['total_matches']) if not acc.empty else 0
acc_1x2 = float(acc.iloc[-1]['accuracy']) * 100 if not acc.empty else None
acc_dc = None
if not acc.empty and 'dc_accuracy' in acc.columns and pd.notna(acc.iloc[-1].get('dc_accuracy')):
    acc_dc = float(acc.iloc[-1]['dc_accuracy']) * 100
slip_rate = None
if not slip_acc.empty:
    slip_rate = (slip_acc['outcome'] == 'WIN').mean() * 100

spark_1x2 = acc['accuracy'].dropna().tail(15).tolist() if not acc.empty else []
spark_dc = acc['dc_accuracy'].dropna().tail(15).tolist() if not acc.empty and 'dc_accuracy' in acc.columns else []
spark_matches = acc['total_matches'].dropna().tail(15).tolist() if not acc.empty else []

ticker_items = [
    f"⚡ <b>{total_matches:,}</b> matches tracked",
    f"🎯 <b>{acc_1x2:.1f}%</b> 1X2 accuracy" if acc_1x2 else "🎯 awaiting data",
    f"🛡️ <b>{acc_dc:.1f}%</b> double chance" if acc_dc else "🛡️ awaiting data",
    f"🎫 <b>{slip_rate:.1f}%</b> slip win rate" if slip_rate else "🎫 awaiting slips",
    f"🏆 <b>{preds['League'].nunique() if not preds.empty else 0}</b> competitions",
    f"📊 <b>{len(preds[preds['Date'] >= today]) if not preds.empty else 0}</b> upcoming matches",
    f"<i>● SYSTEM ONLINE</i>",
]

top_bar(ticker_items, now.strftime("%H:%M:%S UTC"))


# ============================================================================
# KPI CARDS
# ============================================================================

c1, c2, c3, c4 = st.columns(4)

with c1:
    hud_card(
        "MATCHES ANALYZED",
        f"{total_matches:,}",
        subtitle="Across 5 domestic leagues",
        accent="#00E5FF",
        icon="database",
        spark=spark_matches,
    )

with c2:
    val = f"{acc_1x2:.1f}" if acc_1x2 is not None else "—"
    hud_card(
        "1X2 ACCURACY",
        val,
        unit="%" if acc_1x2 is not None else "",
        subtitle="Home / Draw / Away",
        accent="#00E5FF",
        icon="target",
        spark=spark_1x2,
    )

with c3:
    val = f"{acc_dc:.1f}" if acc_dc is not None else "—"
    hud_card(
        "DOUBLE CHANCE",
        val,
        unit="%" if acc_dc is not None else "",
        subtitle="1X / X2 / 12",
        accent="#7C4DFF",
        icon="shield",
        spark=spark_dc,
    )

with c4:
    val = f"{slip_rate:.1f}" if slip_rate is not None else "—"
    sub = f"{int((slip_acc['outcome']=='WIN').sum())}/{len(slip_acc)} slips" if not slip_acc.empty else "Awaiting results"
    hud_card(
        "SLIP WIN RATE",
        val,
        unit="%" if slip_rate is not None else "",
        subtitle=sub,
        accent="#00FFA3",
        icon="ticket",
    )


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    sidebar_brand()
    st.markdown(
        f'<p style="color:#5A6A8C;font-size:10px;font-family:JetBrains Mono;letter-spacing:0.15em;margin:0">SYNCED · {now.strftime("%H:%M")}</p>',
        unsafe_allow_html=True,
    )

    sidebar_section("Monitor")
    if adaptive:
        overall = adaptive.get('overall_status', 'no_data')
        colors = {
            'excellent': '#00FFA3', 'good': '#00FFA3',
            'warning': '#FFB020', 'critical': '#FF3D71', 'no_data': '#5A6A8C',
        }
        color = colors.get(overall, '#5A6A8C')
        sidebar_status(overall.upper(), color)
        sidebar_stat("TREND", adaptive.get('trend', '—').upper())
    else:
        sidebar_status("AWAITING", "#5A6A8C")

    sidebar_section("Data Feeds")
    sidebar_stat("PREDICTIONS", len(preds) if not preds.empty else 0)
    sidebar_stat("SLIPS", slips['slip_id'].nunique() if not slips.empty else 0)
    sidebar_stat("LEAGUES", preds['League'].nunique() if not preds.empty else 0)
    sidebar_stat("UPCOMING", len(preds[preds['Date'] >= today]) if not preds.empty else 0)

    sidebar_section("Alerts")
    if adaptive and adaptive.get('alerts'):
        for a in adaptive['alerts'][:4]:
            lvl = a.get('level', 'INFO')
            msg = a.get('message', '')
            if lvl == 'CRITICAL':
                st.error(msg[:80])
            elif lvl == 'WARNING':
                st.warning(msg[:80])
            elif lvl == 'EXCELLENT':
                st.success(msg[:80])
            else:
                st.info(msg[:80])
    else:
        st.markdown('<p style="color:#00FFA3;font-size:11px">✓ No active alerts</p>', unsafe_allow_html=True)

    if IS_DEMO:
        st.markdown("---")
        st.caption("🔍 Public Demo Mode")


# ============================================================================
# TABS
# ============================================================================

tab_pred, tab_slips, tab_acc, tab_ins, tab_about = st.tabs([
    "🎯  Predictions",
    "🎫  Bet Slips",
    "📈  Accuracy",
    "🧠  Insights",
    "📖  About",
])


# ============================================================================
# TAB 1 — PREDICTIONS
# ============================================================================

with tab_pred:
    if preds.empty:
        st.warning("No predictions available. Run `python src/predict_live.py`.")
    else:
        upcoming = preds[preds['Date'] >= today].copy()
        section_block("01 // OVERVIEW", f"Upcoming Matches · {len(upcoming)}")

        if upcoming.empty:
            st.info("No upcoming matches.")
        else:
            fc1, fc2, fc3 = st.columns([2, 2, 1.5])
            with fc1:
                league_filter = st.multiselect(
                    "COMPETITIONS",
                    options=sorted(upcoming['League'].unique()),
                    default=sorted(upcoming['League'].unique()),
                )
            with fc2:
                market_view = st.selectbox("MARKET VIEW", ['Both (1X2 + DC)', '1X2 Only', 'DC Only'])
            with fc3:
                min_conf = st.slider("MIN CONF", 0.0, 1.0, 0.0, 0.05)

            upcoming['max_conf'] = upcoming[['pred_home', 'pred_draw', 'pred_away']].max(axis=1)
            filtered = upcoming[
                (upcoming['max_conf'] >= min_conf) & (upcoming['League'].isin(league_filter))
            ].sort_values(['Date', 'max_conf'], ascending=[True, False])

            st.markdown(
                f'<p style="color:#5A6A8C;font-size:11px;font-family:JetBrains Mono;letter-spacing:0.1em;margin:12px 0">SHOWING {len(filtered)} / {len(upcoming)} MATCHES</p>',
                unsafe_allow_html=True,
            )

            for league in sorted(filtered['League'].unique()):
                ldf = filtered[filtered['League'] == league]
                st.markdown(
                    f'<h3 style="margin-top:20px;color:#8B9AC2;font-family:Space Grotesk;font-size:14px;letter-spacing:0.1em;text-transform:uppercase">{league} · {len(ldf)}</h3>',
                    unsafe_allow_html=True,
                )
                for _, row in ldf.iterrows():
                    render_match_row(row, market_view)


# ============================================================================
# TAB 2 — BET SLIPS (Regular + Mega)
# ============================================================================

with tab_slips:
    if slips.empty:
        st.warning("No bet slips available. Run `python src/bet_slip_builder.py`.")
    else:
        # Split regular vs mega
        if 'slip_category' in slips.columns:
            regular_slips = slips[slips['slip_category'] == 'regular']
            mega_slips = slips[slips['slip_category'] == 'mega']
        else:
            regular_slips = slips
            mega_slips = pd.DataFrame()

        strat_desc = {
            'top_mixed': '🏆 Best Overall',
            'home_best': '🏠 Best Home',
            'dc_best': '🛡️ Best Double Chance',
            'dc_1x_best': '🔒 Safest DC (1X Only)',
        }

        # ============================================================
        # SECTION 1 — MEGA WEEKLY SLIPS
        # ============================================================
        if not mega_slips.empty:
            section_block("02 // MEGA", "🚀 Mega Weekly Slips")
            st.caption("High-odds accumulators spanning 2 weekends · 8-fold and 12-fold")

            for strat in sorted(mega_slips['strategy'].unique()):
                sd = mega_slips[mega_slips['strategy'] == strat]
                for sid in sorted(sd['slip_id'].unique()):
                    sdata = sd[sd['slip_id'] == sid]
                    if sdata.empty:
                        continue
                    size = int(sdata['size'].iloc[0])
                    comb = float(sdata['combined_prob'].iloc[0])
                    odds = 1 / comb
                    leagues = sorted(sdata['League'].unique())
                    dates = sorted(sdata['Date'].unique())
                    first_date = pd.to_datetime(dates[0]).strftime('%b %d') if dates else '?'
                    last_date = pd.to_datetime(dates[-1]).strftime('%b %d') if dates else '?'

                    with st.expander(
                        f"🚀 MEGA #{sid} · {strat.upper()} · {size}-FOLD · **{odds:.1f}x** · {comb*100:.2f}% · {first_date}→{last_date}",
                        expanded=False,
                    ):
                        st.markdown(
                            f'<div class="mega-badge">MEGA WEEKLY</div>'
                            f'<div class="mega-odds">{odds:.1f}x</div>'
                            f'<div class="mega-subline">{size} PICKS · {comb*100:.2f}% COMBINED · {len(leagues)} LEAGUES</div>',
                            unsafe_allow_html=True,
                        )
                        for _, row in sdata.sort_values('pick_num').iterrows():
                            render_slip_pick(row, category="mega")

            st.markdown("<br>", unsafe_allow_html=True)

        # ============================================================
        # SECTION 2 — REGULAR SLIPS
        # ============================================================
        section_block("02.1 // REGULAR", "Learning-Optimized Combinations")

        fc1, fc2 = st.columns(2)
        with fc1:
            strat_filter = st.multiselect(
                "STRATEGY",
                sorted(regular_slips['strategy'].unique()),
                sorted(regular_slips['strategy'].unique()),
                key="dash_strat_filter",
            )
        with fc2:
            mkt_filter = st.multiselect(
                "MARKET",
                sorted(regular_slips['market'].unique()),
                sorted(regular_slips['market'].unique()),
                key="dash_mkt_filter",
            )

        fs = regular_slips[
            regular_slips['strategy'].isin(strat_filter) &
            regular_slips['market'].isin(mkt_filter)
        ]

        for strat in sorted(fs['strategy'].unique()):
            sd = fs[fs['strategy'] == strat]
            st.markdown(
                f'<h3 style="margin-top:28px;color:#8B9AC2;font-family:Space Grotesk;font-size:14px;letter-spacing:0.1em;text-transform:uppercase">{strat_desc.get(strat, strat)} · {strat}</h3>',
                unsafe_allow_html=True,
            )

            for sid in sorted(sd['slip_id'].unique()):
                sdata = sd[sd['slip_id'] == sid]
                if sdata.empty:
                    continue
                size = int(sdata['size'].iloc[0])
                comb = float(sdata['combined_prob'].iloc[0])
                leagues = sorted(sdata['League'].unique())
                dot = "🟢" if comb >= 0.5 else ("🟡" if comb >= 0.25 else "🔴")

                with st.expander(
                    f"{dot} Slip #{sid}  ·  {size}-fold  ·  {comb*100:.1f}%  ·  {1/comb:.2f}x  ·  {len(leagues)} leagues",
                    expanded=False,
                ):
                    for _, row in sdata.sort_values('pick_num').iterrows():
                        render_slip_pick(row)

        # ============================================================
        # SECTION 3 — SLIP ACCURACY
        # ============================================================
        section_block("02.5 // SLIP RECORD", "Historical Performance")

        if slip_acc.empty:
            st.info("No fully-played slips yet.")
        else:
            wins = int((slip_acc['outcome'] == 'WIN').sum())
            total = len(slip_acc)
            rate = wins / total * 100
            avg = slip_acc['combined_prob'].mean() * 100
            gap = avg - rate

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                hud_card("EVALUATED", str(total), accent="#00E5FF", icon="ticket")
            with m2:
                hud_card("WINS", str(wins), accent="#00FFA3", icon="target")
            with m3:
                hud_card("WIN RATE", f"{rate:.1f}", unit="%", accent="#00FFA3", icon="shield")
            with m4:
                hud_card("AVG PREDICTED", f"{avg:.1f}", unit="%", accent="#7C4DFF", icon="target")

            st.markdown("<br>", unsafe_allow_html=True)
            if gap > 5:
                st.warning(f"⚠️ Overconfident by {gap:.1f} pp")
            elif gap < -5:
                st.success(f"✅ Under-confident by {abs(gap):.1f} pp")
            else:
                st.success(f"✅ Well-calibrated (gap {gap:+.1f} pp)")

            strat_stats = []
            for s in ['top_mixed', 'home_best', 'dc_best', 'dc_1x_best']:
                sub = slip_acc[slip_acc['strategy'] == s]
                if len(sub) == 0:
                    continue
                strat_stats.append({'strategy': s, 'rate': (sub['outcome'] == 'WIN').mean() * 100})
            if strat_stats:
                df_stats = pd.DataFrame(strat_stats)
                fig = px.bar(
                    df_stats, x='strategy', y='rate', color='strategy',
                    color_discrete_sequence=['#00E5FF', '#7C4DFF', '#00FFA3', '#FFB020'],
                    text=df_stats['rate'].apply(lambda x: f"{x:.0f}%"),
                )
                fig.update_traces(textposition='outside', marker_line_width=0)
                fig.update_layout(**chart_theme(280, "Win Rate by Strategy"), showlegend=False)
                fig.update_yaxes(tickformat='.0f', title="Win %")
                st.plotly_chart(fig, width='stretch')


# ============================================================================
# TAB 3 — ACCURACY
# ============================================================================

with tab_acc:
    if acc.empty:
        st.info("No accuracy data yet.")
    else:
        section_block("03 // ACCURACY", "Prediction Accuracy Over Time")

        latest = acc.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            hud_card(
                "1X2",
                f"{latest['accuracy']*100:.2f}",
                unit="%",
                subtitle=f"{int(latest['correct'])}/{int(latest['total_matches'])}",
                accent="#00E5FF",
                icon="target",
            )
        with m2:
            if 'dc_accuracy' in latest and pd.notna(latest['dc_accuracy']):
                hud_card(
                    "DOUBLE CHANCE",
                    f"{latest['dc_accuracy']*100:.2f}",
                    unit="%",
                    subtitle=f"{int(latest['dc_correct'])}/{int(latest['total_matches'])}",
                    accent="#7C4DFF",
                    icon="shield",
                )
            else:
                hud_card("DOUBLE CHANCE", "—", accent="#7C4DFF", icon="shield")
        with m3:
            if 'timestamp' in latest and pd.notna(latest['timestamp']):
                hud_card(
                    "LAST UPDATE",
                    latest['timestamp'].strftime('%b %d'),
                    subtitle=latest['timestamp'].strftime('%H:%M'),
                    accent="#00FFA3",
                    icon="database",
                )
        with m4:
            if adaptive:
                hud_card("TREND", adaptive.get('trend', '—').title(), accent="#FFB020", icon="target")

        if len(acc) > 1 and 'dc_accuracy' in acc.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=acc['timestamp'], y=acc['accuracy'] * 100, mode='lines+markers', name='1X2',
                line=dict(color='#00E5FF', width=2.5, shape='spline'),
                marker=dict(size=6, color='#00E5FF', line=dict(width=2, color='#060A14')),
            ))
            fig.add_trace(go.Scatter(
                x=acc['timestamp'], y=acc['dc_accuracy'] * 100, mode='lines+markers', name='Double Chance',
                line=dict(color='#7C4DFF', width=2.5, shape='spline'),
                marker=dict(size=6, color='#7C4DFF', line=dict(width=2, color='#060A14')),
            ))
            fig.update_layout(**chart_theme(360, "Accuracy Trend"))
            fig.update_yaxes(title="Accuracy %")
            st.plotly_chart(fig, width='stretch')

        if adaptive:
            section_block("03.1 // MONITOR", "Adaptive Windows")
            windows = adaptive.get('windows', {})
            if windows:
                wc = st.columns(len(windows))
                for i, (wn, w) in enumerate(windows.items()):
                    with wc[i]:
                        if w:
                            hud_card(
                                wn.replace('_', ' ').upper(),
                                f"{w['accuracy']*100:.1f}",
                                unit="%",
                                subtitle=f"{w['correct']}/{w['matches']}",
                                accent="#00E5FF",
                                icon="target",
                            )
                        else:
                            hud_card(wn.replace('_', ' ').upper(), "—", accent="#00E5FF", icon="target")

        if not log.empty and 'correct' in log.columns and 'FTR' in log.columns:
            section_block("03.2 // OUTCOMES", "Confusion Matrix")
            cm = pd.crosstab(log['prediction'], log['FTR'])
            fig = px.imshow(
                cm,
                labels=dict(x="Actual", y="Predicted", color="Count"),
                color_continuous_scale=['#060A14', '#00E5FF'],
                text_auto=True,
            )
            fig.update_layout(**chart_theme(400))
            st.plotly_chart(fig, width='stretch')

        if not log.empty:
            section_block("03.3 // LOG", "Recent Match Results")
            cols = ['Date', 'League', 'HomeTeam', 'AwayTeam', 'prediction', 'dc_prediction', 'FTR', 'correct', 'dc_correct']
            avail = [c for c in cols if c in log.columns]
            st.dataframe(log[avail].sort_values('Date', ascending=False).head(50), width='stretch')


# ============================================================================
# TAB 4 — INSIGHTS
# ============================================================================

with tab_ins:
    if preds.empty:
        st.warning("No predictions available.")
    else:
        section_block("04 // INSIGHTS", "Model Behavior")
        preds['max_conf'] = preds[['pred_home', 'pred_draw', 'pred_away']].max(axis=1)

        cc1, cc2 = st.columns(2)
        with cc1:
            fig = px.histogram(preds, x='max_conf', nbins=20)
            fig.update_traces(marker_color='#00E5FF', marker_line_width=0)
            fig.update_layout(**chart_theme(320, "Confidence Distribution"), showlegend=False, bargap=0.1)
            fig.update_xaxes(tickformat='.0%', title="Max Confidence")
            st.plotly_chart(fig, width='stretch')

        with cc2:
            dist = preds['prediction'].value_counts().reset_index()
            dist.columns = ['Outcome', 'Count']
            fig = px.pie(
                dist, names='Outcome', values='Count', color='Outcome', hole=0.55,
                color_discrete_map={'H': '#00E5FF', 'D': '#FFB020', 'A': '#FF3D71'},
            )
            fig.update_layout(**chart_theme(320, "1X2 Prediction Split"))
            fig.update_traces(marker=dict(line=dict(color='#060A14', width=2)))
            st.plotly_chart(fig, width='stretch')

        if 'dc_prediction' in preds.columns:
            dist = preds['dc_prediction'].value_counts().reset_index()
            dist.columns = ['DC', 'Count']
            fig = px.bar(
                dist, x='DC', y='Count', color='DC',
                color_discrete_map={'1X': '#00E5FF', 'X2': '#7C4DFF', '12': '#00FFA3'},
            )
            fig.update_traces(marker_line_width=0)
            fig.update_layout(**chart_theme(320, "Double Chance Split"), showlegend=False)
            st.plotly_chart(fig, width='stretch')

        if 'League' in preds.columns and preds['League'].nunique() > 1:
            fig = px.histogram(
                preds, x='League', color='prediction',
                color_discrete_map={'H': '#00E5FF', 'D': '#FFB020', 'A': '#FF3D71'},
                barmode='stack',
            )
            fig.update_traces(marker_line_width=0)
            fig.update_layout(**chart_theme(380, "Predictions by Competition"))
            fig.update_xaxes(title="")
            st.plotly_chart(fig, width='stretch')


# ============================================================================
# TAB 5 — ABOUT
# ============================================================================

with tab_about:
    section_block("05 // INFO", "About Predictd")
    st.markdown("""
    **Predictd** is a sports prediction laboratory using market-implied odds across 7 top European competitions. The system learns which leagues, prediction types, and confidence ranges perform best, then builds combinatorial bet slips optimized for weekly resolution.

    #### Markets
    - **1X2** — Home / Draw / Away
    - **Double Chance** — 1X, X2, 12
    - **Bet Slips** — 20 regular (4 strategies × 5 sizes) + 4 Mega Weekly (high-odds, 14-day window)

    #### Competitions
    Premier League · La Liga · Bundesliga · Serie A · Ligue 1 · Champions League · Europa League

    #### Architecture
    1. **Data Pipeline** — 12 seasons × 5 domestic leagues
    2. **Live Predictions** — Pinnacle odds (preferred), Betfair Exchange fallback
    3. **Accuracy Tracking** — 1X2 + Double Chance + Bet Slips
    4. **Adaptive Monitor** — rolling windows, trend detection, calibration alerts
    5. **Bet Slip Builder** — dynamic window, adaptive confidence, mega accumulators
    """)

    st.markdown("#### Commands")
    st.code(
        "python src/predict_live.py        # Generate predictions\n"
        "python src/bet_slip_builder.py    # Build 20 regular + 4 mega slips\n"
        "python src/track_accuracy.py      # Compute accuracy\n"
        "python src/fetch_multi_league.py  # Refresh results\n"
        "streamlit run dashboard.py        # Launch dashboard",
        language="bash",
    )