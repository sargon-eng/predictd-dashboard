"""
Predictd - Bet Slip Builder v8
- 20 regular slips (top_mixed, home_best, dc_best, dc_1x_best) × 5 sizes
- 4 mega weekly slips (top_mixed, dc_best) × [8, 12] sizes on a 14-day window
- All picks within dynamic window
- Adaptive confidence floor
- Saves both regular and mega to same CSV with slip_category column
"""

import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime


PREDICTIONS_DIR = "predictions"
LOGS_DIR = "logs"
MIN_MATCHES_FOR_LEARNING = 10

WEEK_WINDOW_DAYS = 8
MEGA_WINDOW_DAYS = 14
CONFIDENCE_TIERS = [0.50, 0.45, 0.40, 0.35, 0.30]
TARGET_SLIP_COUNT = 20

STRATEGY_SEEDS = {
    'top_mixed': 100,
    'home_best': 200,
    'dc_best': 400,
    'dc_1x_best': 500,
}
MEGA_SEEDS = {
    'top_mixed': 900,
    'dc_best': 1000,
}


def load_latest_predictions():
    files = sorted(glob.glob(f"{PREDICTIONS_DIR}/live_*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.read_csv(files[-1])
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce').dt.normalize()
    return df


def load_accuracy_log():
    path = f"{LOGS_DIR}/accuracy_log.csv"
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def get_week_window(df, window_days=WEEK_WINDOW_DAYS):
    today = pd.Timestamp.now().normalize()
    future = df[df['Date'] >= today].copy()
    if future.empty:
        return pd.DataFrame(), None, None
    anchor_date = future['Date'].min()
    end = anchor_date + pd.Timedelta(days=window_days)
    window = future[(future['Date'] >= anchor_date) & (future['Date'] < end)].copy()
    return window, anchor_date, end


def compute_learning_weights(acc_log):
    weights = {'league': {}, 'type_1x2': {}, 'type_dc': {}, 'confidence': {}}
    if acc_log.empty or 'correct' not in acc_log.columns:
        return weights

    def acc_to_weight(acc):
        w = 0.7 + (acc - 0.5) * 3
        return max(0.7, min(1.3, float(w)))

    if 'League' in acc_log.columns:
        for league in acc_log['League'].dropna().unique():
            sub = acc_log[acc_log['League'] == league]
            if len(sub) >= MIN_MATCHES_FOR_LEARNING:
                weights['league'][league] = acc_to_weight(sub['correct'].mean())

    if 'prediction' in acc_log.columns:
        for pred in ['H', 'D', 'A']:
            sub = acc_log[acc_log['prediction'] == pred]
            if len(sub) >= MIN_MATCHES_FOR_LEARNING:
                weights['type_1x2'][pred] = acc_to_weight(sub['correct'].mean())

    if 'dc_prediction' in acc_log.columns and 'dc_correct' in acc_log.columns:
        for pred in ['1X', 'X2', '12']:
            sub = acc_log[acc_log['dc_prediction'] == pred]
            if len(sub) >= MIN_MATCHES_FOR_LEARNING and sub['dc_correct'].notna().any():
                weights['type_dc'][pred] = acc_to_weight(sub['dc_correct'].mean())

    if 'max_conf' not in acc_log.columns:
        conf_cols = [c for c in ['prob_home', 'prob_draw', 'prob_away'] if c in acc_log.columns]
        if conf_cols:
            acc_log = acc_log.copy()
            acc_log['max_conf'] = acc_log[conf_cols].max(axis=1)

    if 'max_conf' in acc_log.columns:
        for lo, hi in [(0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.0)]:
            sub = acc_log[(acc_log['max_conf'] >= lo) & (acc_log['max_conf'] < hi)]
            if len(sub) >= MIN_MATCHES_FOR_LEARNING:
                weights['confidence'][(lo, hi)] = acc_to_weight(sub['correct'].mean())

    return weights


def get_confidence_bucket(conf):
    if conf < 0.4:
        return (0.0, 0.4)
    elif conf < 0.5:
        return (0.4, 0.5)
    elif conf < 0.6:
        return (0.5, 0.6)
    elif conf < 0.7:
        return (0.6, 0.7)
    return (0.7, 1.0)


def score_picks(df, weights):
    df = df.copy()
    for std, alt in [('pred_home', 'prob_home'), ('pred_draw', 'prob_draw'), ('pred_away', 'prob_away')]:
        if std not in df.columns and alt in df.columns:
            df = df.rename(columns={alt: std})
    for col in ['pred_home', 'pred_draw', 'pred_away']:
        if col not in df.columns:
            df[col] = 0.333

    df['confidence_1x2'] = df[['pred_home', 'pred_draw', 'pred_away']].max(axis=1)

    if 'prob_1x' not in df.columns:
        df['prob_1x'] = df['pred_home'] + df['pred_draw']
        df['prob_x2'] = df['pred_draw'] + df['pred_away']
        df['prob_12'] = df['pred_home'] + df['pred_away']

    if 'dc_prediction' not in df.columns:
        dc_probs = df[['prob_1x', 'prob_x2', 'prob_12']].values
        df['dc_prediction'] = np.array(['1X', 'X2', '12'])[np.argmax(dc_probs, axis=1)]

    dc_lookup = {'1X': 'prob_1x', 'X2': 'prob_x2', '12': 'prob_12'}
    df['dc_confidence'] = df.apply(lambda r: r[dc_lookup[r['dc_prediction']]], axis=1)

    df['league_weight'] = df['League'].map(weights['league']).fillna(1.0)
    df['type_weight_1x2'] = df['prediction'].map(weights['type_1x2']).fillna(1.0)
    df['type_weight_dc'] = df['dc_prediction'].map(weights['type_dc']).fillna(1.0)
    df['conf_bucket'] = df['confidence_1x2'].apply(get_confidence_bucket)
    df['conf_weight'] = df['conf_bucket'].map(weights['confidence']).fillna(1.0)

    df['score_1x2'] = df['confidence_1x2'] * df['league_weight'] * df['type_weight_1x2'] * df['conf_weight']
    df['score_dc'] = df['dc_confidence'] * df['league_weight'] * df['type_weight_dc'] * df['conf_weight']
    return df


def max_per_league_for_size(size):
    if size <= 3:
        return 1
    elif size <= 5:
        return 2
    elif size <= 7:
        return 3
    else:
        return 4  # mega sizes need more per league


def build_slips_for_strategy(week_df, market, strategy, sizes, min_confidence, seed_map=None):
    if week_df.empty:
        return []

    if market == '1x2':
        score_col = 'score_1x2'
        prob_col = 'confidence_1x2'
        pred_col = 'prediction'
    else:
        score_col = 'score_dc'
        prob_col = 'dc_confidence'
        pred_col = 'dc_prediction'

    filtered = week_df[week_df[prob_col] >= min_confidence].copy()

    if strategy == 'home_best':
        filtered = filtered[filtered['prediction'] == 'H']
    elif strategy == 'dc_1x_best':
        filtered = filtered[filtered['dc_prediction'] == '1X']

    if filtered.empty:
        return []

    seeds = seed_map or STRATEGY_SEEDS
    seed = seeds.get(strategy, 42)
    rng = np.random.default_rng(seed)
    filtered['jittered_score'] = filtered[score_col] + rng.normal(0, 0.01, len(filtered))
    filtered = filtered.sort_values('jittered_score', ascending=False)

    slips = []
    for size in sizes:
        max_per_league = max_per_league_for_size(size)
        picked = []
        league_counts = {}
        used_matches = set()

        for _, row in filtered.iterrows():
            if len(picked) >= size:
                break
            league = row['League']
            if league_counts.get(league, 0) >= max_per_league:
                continue
            match_key = (row['Date'], row['HomeTeam'], row['AwayTeam'])
            if match_key in used_matches:
                continue
            picked.append({
                'Date': row['Date'],
                'League': league,
                'HomeTeam': row['HomeTeam'],
                'AwayTeam': row['AwayTeam'],
                'prediction': row[pred_col],
                'probability': float(row[prob_col]),
                'score': float(row[score_col]),
            })
            league_counts[league] = league_counts.get(league, 0) + 1
            used_matches.add(match_key)

        if len(picked) < size:
            continue

        combined = float(np.prod([p['probability'] for p in picked]))
        slips.append({
            'market': market,
            'strategy': strategy,
            'size': size,
            'picks': picked,
            'combined_prob': combined,
            'leagues': list(league_counts.keys()),
        })
    return slips


def build_regular_slips_with_adaptive_confidence(week_df):
    sizes = [3, 4, 5, 6, 7]
    best_slips = []
    best_tier = None

    for tier in CONFIDENCE_TIERS:
        all_slips = []
        all_slips += build_slips_for_strategy(week_df, '1x2', 'top_mixed', sizes, tier)
        all_slips += build_slips_for_strategy(week_df, '1x2', 'home_best', sizes, tier)
        all_slips += build_slips_for_strategy(week_df, 'dc', 'dc_best', sizes, tier)
        all_slips += build_slips_for_strategy(week_df, 'dc', 'dc_1x_best', sizes, tier)
        print(f"  [REGULAR] Tier {tier}: {len(all_slips)} slips")

        if len(all_slips) >= TARGET_SLIP_COUNT:
            return all_slips, tier
        if len(all_slips) > len(best_slips):
            best_slips = all_slips
            best_tier = tier

    return best_slips, best_tier


def build_mega_slips(mega_df):
    """
    Mega weekly slips: 8-fold and 12-fold accumulators spanning 14 days.
    Only top_mixed and dc_best strategies.
    These produce high-odds slips (20x - 500x range).
    """
    MEGA_SIZES = [8, 12]
    MEGA_STRATEGIES = ['top_mixed', 'dc_best']
    # Use lower confidence tier for mega so we have enough picks
    MEGA_CONFIDENCE = 0.55

    all_slips = []
    for strategy in MEGA_STRATEGIES:
        market = '1x2' if strategy == 'top_mixed' else 'dc'
        slips = build_slips_for_strategy(
            mega_df, market, strategy, MEGA_SIZES,
            MEGA_CONFIDENCE, seed_map=MEGA_SEEDS
        )
        all_slips.extend(slips)
        print(f"  [MEGA] {strategy}: {len(slips)} slips")
    return all_slips


def main():
    print("=" * 70)
    print("PREDICTD - BET SLIP BUILDER v8 (REGULAR + MEGA)")
    print("=" * 70)

    preds = load_latest_predictions()
    if preds.empty:
        print("[!] No predictions found.")
        return

    print(f"[OK] Loaded {len(preds)} predictions")
    acc_log = load_accuracy_log()
    print(f"[OK] Loaded {len(acc_log)} historical results")
    weights = compute_learning_weights(acc_log)

    df = score_picks(preds, weights)
    print(f"[OK] Scored {len(df)} picks")

    # Regular window (8 days from earliest match)
    week_df, anchor, end = get_week_window(df, WEEK_WINDOW_DAYS)
    if anchor is None:
        print("[!] No future matches.")
        return
    print(f"\n[REGULAR WINDOW] {anchor.date()} to {end.date()} · {len(week_df)} matches")

    # Mega window (14 days from earliest match)
    mega_df, mega_anchor, mega_end = get_week_window(df, MEGA_WINDOW_DAYS)
    print(f"[MEGA WINDOW]    {mega_anchor.date()} to {mega_end.date()} · {len(mega_df)} matches")

    print("\n" + "=" * 70)
    print("BUILDING REGULAR SLIPS")
    print("=" * 70)
    regular_slips, chosen_tier = build_regular_slips_with_adaptive_confidence(week_df)

    print("\n" + "=" * 70)
    print("BUILDING MEGA WEEKLY SLIPS")
    print("=" * 70)
    mega_slips = build_mega_slips(mega_df)

    # Assign slip IDs: regular 1-20, mega 21+
    for i, s in enumerate(regular_slips, 1):
        s['slip_id'] = i
        s['category'] = 'regular'
    for i, s in enumerate(mega_slips, len(regular_slips) + 1):
        s['slip_id'] = i
        s['category'] = 'mega'

    all_slips = regular_slips + mega_slips
    print(f"\n[OK] Total: {len(regular_slips)} regular + {len(mega_slips)} mega = {len(all_slips)} slips")

    # Print summary
    print("\n" + "=" * 70)
    print("REGULAR SLIPS (5 sizes × 4 strategies)")
    print("=" * 70)
    for strat in ['top_mixed', 'home_best', 'dc_best', 'dc_1x_best']:
        count = sum(1 for s in regular_slips if s['strategy'] == strat)
        print(f"  {strat:12}: {count} slips")

    print("\n" + "=" * 70)
    print("MEGA WEEKLY SLIPS (high odds, 14-day window)")
    print("=" * 70)
    for slip in mega_slips:
        odds = 1 / slip['combined_prob']
        print(f"  Slip #{slip['slip_id']} [{slip['strategy']}] {slip['size']}-fold · "
              f"{slip['combined_prob']*100:.2f}% · {odds:.1f}x odds")

    # Save combined CSV
    rows = []
    for slip in all_slips:
        for i, pick in enumerate(slip['picks'], 1):
            rows.append({
                'slip_id': slip['slip_id'],
                'slip_category': slip['category'],
                'strategy': slip['strategy'],
                'market': slip['market'],
                'size': slip['size'],
                'combined_prob': round(slip['combined_prob'], 4),
                'pick_num': i,
                'Date': pick['Date'],
                'League': pick['League'],
                'HomeTeam': pick['HomeTeam'],
                'AwayTeam': pick['AwayTeam'],
                'prediction': pick['prediction'],
                'probability': round(pick['probability'], 4),
                'score': round(pick['score'], 4),
            })

    out_df = pd.DataFrame(rows)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    output_file = f"{PREDICTIONS_DIR}/bet_slips_{datetime.now().strftime('%Y%m%d')}.csv"
    out_df.to_csv(output_file, index=False)

    print(f"\n[OK] Saved {len(all_slips)} slips ({len(rows)} picks) to: {output_file}")


if __name__ == "__main__":
    main()