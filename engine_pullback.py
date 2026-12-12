"""섹션 2 (일봉 눌림 반등 모드 A) & 섹션 3 (주봉 눌림 반등 모드 B) 통합 탐지·스코어링 엔진."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chart_renderer import render_weekly_box_chart_b64
from config import DATA_CACHE_DIR, DEFAULT_CONFIG, MasterConfig
from data_loader import (
    PARQUET_LOAD_MAX_WORKERS,
    _parse_quote_date,
    fetch_daily_fdr,
    fetch_realtime_stock_quotes_batch,
    load_daily_signaled_cache,
    merge_intraday_into_daily,
    resample_to_weekly,
)
from engine_section1 import (
    _compute_kiwoom_box_top_array,
    compute_chart_confidence_from_df,
    compute_kiwoom_box_top,
    generate_weekly_signals,
)
from universe_filter import check_candidate_realtime_exclusions

FP_EPS = 1e-9


@dataclass(frozen=True)
class PullbackScoreResult:
    total_score: int          # 0~100점
    grade: str                # S / A / B / C
    score_support: int        # 1. 박스상단 밀착 지지력 (최대 25점)
    score_volume: int         # 2. 눌림 거래량 감소 -> 반등 거래량 증가 (최대 25점)
    score_candle: int         # 3. 반등 양봉 캔들 강도 (최대 20점)
    score_entry_conf: int     # 4. 1차 신호 신뢰도 (최대 20점)
    score_timing: int         # 5. 눌림 경과 기간 적정성 (최대 10점)
    reasons: str


def grade_from_pullback_score(score: int, config: MasterConfig = DEFAULT_CONFIG) -> str:
    if score >= config.grade_s_min:
        return "S"
    if score >= config.grade_a_min:
        return "A"
    if score >= config.grade_b_min:
        return "B"
    return "C"


def score_pullback_signal(
    row: dict | pd.Series,
    config: MasterConfig = DEFAULT_CONFIG,
) -> PullbackScoreResult:
    """눌림목 반등 양봉 신뢰도 점수(총 100점) 및 등급(S/A/B/C) 산출."""
    tags: list[str] = []

    # 1. 박스상단 밀착 지지력 (25점)
    touch_dist = float(row.get("support_touch_dist_pct", np.nan))
    if np.isnan(touch_dist):
        touch_dist = float(row.get("dist_from_box_top_pct", np.nan))

    if not np.isnan(touch_dist):
        if -FP_EPS <= touch_dist <= 0.05 + FP_EPS:
            s_support = 25
            tags.append(f"밀착지지(+{max(touch_dist, 0.0) * 100:.1f}%)")
        elif -0.03 - FP_EPS <= touch_dist < -FP_EPS:
            s_support = 20
            tags.append(f"아래꼬리지지({touch_dist * 100:.1f}%)")
        elif 0.05 + FP_EPS < touch_dist <= 0.10 + FP_EPS:
            s_support = 15
            tags.append(f"상단여유(+{touch_dist * 100:.1f}%)")
        elif (-0.07 - FP_EPS <= touch_dist < -0.03 - FP_EPS) or (0.10 + FP_EPS < touch_dist <= 0.15 + FP_EPS):
            s_support = 8
        else:
            s_support = 0
    else:
        s_support = 0

    # 2. 눌림 시 거래량 감소 -> 반등 시 거래량 증가 (25점)
    pb_vol_ratio = float(row.get("pullback_vol_ratio", np.nan))
    reb_vol_ratio = float(row.get("rebound_vol_ratio", np.nan))

    if not np.isnan(pb_vol_ratio):
        if pb_vol_ratio < 0.50:
            s_pb_vol = 12
            tags.append(f"눌림거래급감({pb_vol_ratio * 100:.0f}%)")
        elif pb_vol_ratio < 0.75:
            s_pb_vol = 7
        elif pb_vol_ratio < 1.00:
            s_pb_vol = 3
        else:
            s_pb_vol = 0
    else:
        s_pb_vol = 4

    if not np.isnan(reb_vol_ratio):
        if reb_vol_ratio >= 1.20 - FP_EPS:
            s_reb_vol = 13
            tags.append(f"반등거래증가({reb_vol_ratio:.1f}x)")
        elif reb_vol_ratio >= 1.00 - FP_EPS:
            s_reb_vol = 8
        elif reb_vol_ratio >= 0.80 - FP_EPS:
            s_reb_vol = 3
        else:
            s_reb_vol = 0
    else:
        s_reb_vol = 0
    s_volume = s_pb_vol + s_reb_vol

    # 3. 반등 양봉 캔들 강도 (20점)
    body_pct = float(row.get("body_pct", 0.0))
    wick_pct = float(row.get("upper_wick_pct", np.nan))

    if body_pct >= 0.02 - FP_EPS:
        s_body = 12
        tags.append(f"강한양봉(+{body_pct * 100:.1f}%)")
    elif body_pct >= 0.015 - FP_EPS:
        s_body = 8
    elif body_pct >= 0.01 - FP_EPS:
        s_body = 5
    else:
        s_body = 0

    if not np.isnan(wick_pct):
        if wick_pct <= 0.03 + FP_EPS:
            s_wick = 8
        elif wick_pct <= 0.05 + FP_EPS:
            s_wick = 5
        elif wick_pct <= 0.08 + FP_EPS:
            s_wick = 2
        else:
            s_wick = 0
    else:
        s_wick = 0
    s_candle = s_body + s_wick

    # 4. 1차 신호 신뢰도 (20점)
    entry_grade = str(row.get("entry_chart_grade", ""))
    entry_c85 = float(row.get("entry_chart85", np.nan))
    if entry_grade.startswith("S") or (not np.isnan(entry_c85) and entry_c85 >= 72.0):
        s_entry = 20
        tags.append("1차S등급")
    elif entry_grade.startswith("A") or (not np.isnan(entry_c85) and entry_c85 >= 60.0):
        s_entry = 15
        tags.append("1차A등급")
    elif entry_grade.startswith("B") or (not np.isnan(entry_c85) and entry_c85 >= 51.0):
        s_entry = 10
    else:
        s_entry = 5

    # 5. 눌림 경과 기간 적정성 (10점)
    mode = str(row.get("mode", "daily"))
    if mode == "weekly":
        w = int(row.get("weeks_since_entry", 0))
        if 1 <= w <= 4:
            s_timing = 10
            tags.append(f"{w}주반등")
        elif 5 <= w <= 6:
            s_timing = 5
        elif 7 <= w <= 8:
            s_timing = 2
        else:
            s_timing = 0
    else:
        td = int(row.get("trading_days_since_entry", 0))
        if 5 <= td <= 20:
            s_timing = 10
            tags.append(f"{td}일차반등")
        elif 1 <= td <= 4:
            s_timing = 8
            tags.append(f"빠른반등({td}일)")
        elif 21 <= td <= 30:
            s_timing = 5
        elif 31 <= td <= 40:
            s_timing = 2
        else:
            s_timing = 0

    total = int(min(max(s_support + s_volume + s_candle + s_entry + s_timing, 0), 100))
    grade = grade_from_pullback_score(total, config=config)
    reasons = " · ".join(tags[:4]) if tags else "기본눌림반등"

    return PullbackScoreResult(
        total_score=total,
        grade=grade,
        score_support=s_support,
        score_volume=s_volume,
        score_candle=s_candle,
        score_entry_conf=s_entry,
        score_timing=s_timing,
        reasons=reasons,
    )


def score_pullback_dataframe(
    signals_df: pd.DataFrame,
    config: MasterConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    if signals_df is None or signals_df.empty:
        return pd.DataFrame()
    out = signals_df.copy()
    scored = [score_pullback_signal(row, config=config) for _, row in out.iterrows()]
    out["pullback_score"] = [r.total_score for r in scored]
    out["grade"] = [r.grade for r in scored]
    out["score_support"] = [r.score_support for r in scored]
    out["score_volume"] = [r.score_volume for r in scored]
    out["score_candle"] = [r.score_candle for r in scored]
    out["score_entry_conf"] = [r.score_entry_conf for r in scored]
    out["score_timing"] = [r.score_timing for r in scored]
    out["score_reasons"] = [r.reasons for r in scored]
    return out


def detect_weekly_box_entries_with_regime(
    weekly_df: pd.DataFrame,
    market: str = "",
    regime_df: pd.DataFrame | None = None,
    config: MasterConfig = DEFAULT_CONFIG,
    min_soft_score: int | None = None,
    use_market_regime: bool | None = None,
) -> pd.DataFrame:
    """1차 주봉 매수 신호 + 시장 국면 + 1차 시점 차트 신뢰도(85점) 부착."""
    df = generate_weekly_signals(weekly_df, config=config, min_soft_score=min_soft_score)

    if regime_df is not None and not regime_df.empty and str(market).upper() in ("KOSPI", "KOSDAQ"):
        col = "kospi_bull" if str(market).upper() == "KOSPI" else "kosdaq_bull"
        aligned = regime_df[col].reindex(df.index, method="ffill").fillna(False)
        df["market_bull"] = aligned.astype(bool)
    else:
        df["market_bull"] = True

    apply_regime = config.use_market_regime if use_market_regime is None else use_market_regime
    if apply_regime:
        df["final_signal"] = df["final_signal"] & df["market_bull"]

    chart85 = np.full(len(df), np.nan, dtype=float)
    chart_grades = np.full(len(df), "", dtype=object)
    sig_positions = np.flatnonzero(df["filtered_signal"].to_numpy(dtype=bool))
    for pos in sig_positions:
        cres = compute_chart_confidence_from_df(df, int(pos), market=market)
        chart85[pos] = float(cres.chart_score)
        chart_grades[pos] = cres.chart_grade
    df["entry_chart85"] = chart85
    df["entry_chart_grade"] = chart_grades
    return df


def _weekly_close_broken_dates(
    daily_df: pd.DataFrame,
    start_after: pd.Timestamp,
    box_top: float,
) -> pd.Timestamp | None:
    sub = daily_df[daily_df.index > start_after]
    if sub.empty:
        return None
    wclose = sub["close"].resample("W-FRI").last().dropna()
    broken = wclose[wclose < box_top]
    if broken.empty:
        return None
    return pd.Timestamp(broken.index[0])


def detect_daily_pullback_bullish(
    daily_df: pd.DataFrame,
    weekly_signals: pd.DataFrame,
    entry_col: str = "final_signal",
    max_lookback_days: int = 40,
    min_body_pct: float = 0.01,
    allow_reclaim_entry: bool = True,
    strict_daily_support: bool = True,
    first_signal_only: bool = True,
    prior_tp_pct: float = 0.40,
    ticker: str = "",
    name: str = "",
    market: str = "",
    config: MasterConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """모드 A (주봉 매수 -> 일봉 눌림 반등 양봉, 손절 max(박스상단, -10%))."""
    if daily_df is None or daily_df.empty or weekly_signals is None or weekly_signals.empty:
        return pd.DataFrame()
    if entry_col not in weekly_signals.columns:
        return pd.DataFrame()

    df = daily_df.sort_index()
    entry_rows = weekly_signals[weekly_signals[entry_col].fillna(False)].copy()
    if entry_rows.empty:
        return pd.DataFrame()

    dates_all = df.index
    vol_all = df["volume"].to_numpy(dtype=float)
    results: list[dict] = []

    for entry_date, erow in entry_rows.iterrows():
        entry_close = float(erow["close"])
        box_top = float(erow["box_top"])
        if np.isnan(box_top) or np.isnan(entry_close) or box_top <= 0 or entry_close <= box_top:
            continue

        if "week_end" in erow.index and pd.notna(erow["week_end"]):
            entry_cutoff = pd.Timestamp(erow["week_end"])
        else:
            entry_cutoff = pd.Timestamp(entry_date)

        start_pos = int(dates_all.searchsorted(entry_cutoff, side="right"))
        if start_pos >= len(df):
            continue
        end_pos = min(start_pos + max_lookback_days, len(df))

        weekly_break_dt = (
            None
            if strict_daily_support
            else _weekly_close_broken_dates(df.iloc[start_pos:end_pos], entry_cutoff, box_top)
        )

        breakout_ref_adv = (
            float(erow["max3_adv"])
            if ("max3_adv" in erow.index and pd.notna(erow["max3_adv"]) and erow["max3_adv"] > 0)
            else float(erow.get("avg_daily_vol", np.nan))
        )
        entry_soft_score = (
            int(erow["soft_score"]) if ("soft_score" in erow.index and pd.notna(erow["soft_score"])) else 0
        )
        entry_chart85 = (
            float(erow["entry_chart85"])
            if ("entry_chart85" in erow.index and pd.notna(erow["entry_chart85"]))
            else np.nan
        )
        entry_chart_grade = (
            str(erow["entry_chart_grade"])
            if ("entry_chart_grade" in erow.index and pd.notna(erow["entry_chart_grade"]))
            else ""
        )

        had_pullback = False
        min_low_so_far = np.inf
        min_close_so_far = np.inf
        bearish_vols: list[float] = []
        pullback_all_vols: list[float] = []
        prev_close = entry_close

        for idx_pos in range(start_pos, end_pos):
            dt = pd.Timestamp(dates_all[idx_pos])
            row = df.iloc[idx_pos]
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            v = float(row["volume"])
            if np.isnan(c) or np.isnan(o) or o <= 0 or c <= 0:
                continue

            if strict_daily_support:
                if c < box_top * (1.0 - FP_EPS):
                    break
            elif weekly_break_dt is not None and dt >= weekly_break_dt:
                break

            if c >= entry_close * (1.0 + prior_tp_pct) * (1.0 - FP_EPS):
                break

            if c < entry_close * (1.0 - FP_EPS):
                had_pullback = True

            min_low_so_far = min(min_low_so_far, l)
            min_close_so_far = min(min_close_so_far, c)

            body_pct = (c - o) / o
            is_bullish = (c > o) and (body_pct >= min_body_pct - FP_EPS)
            if allow_reclaim_entry:
                price_zone_ok = c >= box_top * (1.0 - FP_EPS)
            else:
                price_zone_ok = (c >= box_top * (1.0 - FP_EPS)) and (
                    (c <= entry_close * (1.0 + FP_EPS)) or (o < entry_close * (1.0 - FP_EPS))
                )

            if had_pullback and is_bullish and price_zone_ok:
                pb_vol_mean = (
                    float(np.mean(bearish_vols))
                    if bearish_vols
                    else (float(np.mean(pullback_all_vols)) if pullback_all_vols else np.nan)
                )
                pb_vol_ratio = (
                    pb_vol_mean / breakout_ref_adv
                    if (not np.isnan(pb_vol_mean) and not np.isnan(breakout_ref_adv) and breakout_ref_adv > 0)
                    else np.nan
                )

                prev5_start = max(0, idx_pos - 5)
                prev5_vols = vol_all[prev5_start:idx_pos]
                prev5_avg = float(np.mean(prev5_vols)) if len(prev5_vols) > 0 else np.nan
                rebound_vol_ratio = (
                    v / prev5_avg if (not np.isnan(prev5_avg) and prev5_avg > 0) else np.nan
                )

                support_touch_px = min(min_low_so_far, o)
                support_touch_dist_pct = (support_touch_px - box_top) / box_top
                upper_wick_pct = (h - c) / c
                tdays_since = (idx_pos - start_pos) + 1
                cal_days_since = (dt - pd.Timestamp(entry_date)).days

                results.append(
                    {
                        "mode": "daily",
                        "ticker": ticker,
                        "name": name,
                        "market": market,
                        "signal_date": dt,
                        "entry_date": pd.Timestamp(entry_date),
                        "entry_cutoff": entry_cutoff,
                        "entry_close": entry_close,
                        "box_top": box_top,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": v,
                        "chg_pct": ((c - prev_close) / prev_close) if prev_close > 0 else np.nan,
                        "body_pct": body_pct,
                        "upper_wick_pct": upper_wick_pct,
                        "dist_from_entry_pct": (c - entry_close) / entry_close,
                        "dist_from_box_top_pct": (c - box_top) / box_top,
                        "support_touch_dist_pct": support_touch_dist_pct,
                        "min_low_during_pullback": min_low_so_far,
                        "min_close_during_pullback": min_close_so_far,
                        "pullback_vol_ratio": pb_vol_ratio,
                        "rebound_vol_ratio": rebound_vol_ratio,
                        "stop_loss_box": box_top,
                        "stop_loss_10": max(box_top, c * (1.0 + config.section2_stop_loss_pct)),
                        "stop_loss_15": max(box_top, c * (1.0 + config.section1_stop_loss_pct)),
                        "target_price_40": c * (1.0 + config.take_profit_pct),
                        "trading_days_since_entry": tdays_since,
                        "weeks_since_entry": max(1, int(np.ceil(tdays_since / 5.0))),
                        "days_since_entry": cal_days_since,
                        "entry_soft_score": entry_soft_score,
                        "entry_chart85": entry_chart85,
                        "entry_chart_grade": entry_chart_grade,
                    }
                )
                if first_signal_only:
                    break

            if c < o or c < prev_close:
                bearish_vols.append(v)
            pullback_all_vols.append(v)
            prev_close = c

    return pd.DataFrame(results)


def detect_weekly_pullback_bullish(
    weekly_signals: pd.DataFrame,
    entry_col: str = "final_signal",
    max_lookback_weeks: int = 8,
    min_body_pct: float = 0.01,
    allow_reclaim_entry: bool = True,
    first_signal_only: bool = True,
    prior_tp_pct: float = 0.40,
    ticker: str = "",
    name: str = "",
    market: str = "",
    config: MasterConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """모드 B (주봉 매수 -> 주봉 눌림 반등 양봉, 손절 박스상단 종가 이탈 단독)."""
    if weekly_signals is None or weekly_signals.empty or entry_col not in weekly_signals.columns:
        return pd.DataFrame()

    df = weekly_signals.sort_index()
    sig_positions = np.flatnonzero(df[entry_col].fillna(False).to_numpy(dtype=bool))
    if len(sig_positions) == 0:
        return pd.DataFrame()

    results: list[dict] = []
    n = len(df)

    for pos in sig_positions:
        erow = df.iloc[pos]
        entry_date = pd.Timestamp(df.index[pos])
        entry_close = float(erow["close"])
        box_top = float(erow["box_top"])
        if np.isnan(box_top) or np.isnan(entry_close) or box_top <= 0 or entry_close <= box_top:
            continue

        breakout_ref_adv = (
            float(erow["max3_adv"])
            if ("max3_adv" in erow.index and pd.notna(erow["max3_adv"]) and erow["max3_adv"] > 0)
            else float(erow.get("avg_daily_vol", np.nan))
        )
        entry_soft_score = (
            int(erow["soft_score"]) if ("soft_score" in erow.index and pd.notna(erow["soft_score"])) else 0
        )
        entry_chart85 = (
            float(erow["entry_chart85"])
            if ("entry_chart85" in erow.index and pd.notna(erow["entry_chart85"]))
            else np.nan
        )
        entry_chart_grade = (
            str(erow["entry_chart_grade"])
            if ("entry_chart_grade" in erow.index and pd.notna(erow["entry_chart_grade"]))
            else ""
        )

        had_pullback = False
        min_low_so_far = np.inf
        min_close_so_far = np.inf
        bearish_advs: list[float] = []
        pullback_all_advs: list[float] = []
        prev_close = entry_close
        prev_adv = float(erow.get("avg_daily_vol", np.nan))

        end_pos = min(pos + 1 + max_lookback_weeks, n)
        for j in range(pos + 1, end_pos):
            dt = pd.Timestamp(df.index[j])
            row = df.iloc[j]
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            v = float(row["volume"])
            adv = float(row["avg_daily_vol"]) if "avg_daily_vol" in row.index else v / 5.0
            fri_vol = (
                float(row["fri_volume"])
                if ("fri_volume" in row.index and pd.notna(row["fri_volume"]))
                else adv
            )
            if np.isnan(c) or np.isnan(o) or o <= 0 or c <= 0:
                continue

            if c < box_top * (1.0 - FP_EPS):
                break
            if c >= entry_close * (1.0 + prior_tp_pct) * (1.0 - FP_EPS):
                break
            if c < entry_close * (1.0 - FP_EPS):
                had_pullback = True

            min_low_so_far = min(min_low_so_far, l)
            min_close_so_far = min(min_close_so_far, c)

            body_pct = (c - o) / o
            is_bullish = (c > o) and (body_pct >= min_body_pct - FP_EPS)
            if allow_reclaim_entry:
                price_zone_ok = c >= box_top * (1.0 - FP_EPS)
            else:
                price_zone_ok = (c >= box_top * (1.0 - FP_EPS)) and (
                    (c <= entry_close * (1.0 + FP_EPS)) or (o < entry_close * (1.0 - FP_EPS))
                )

            if had_pullback and is_bullish and price_zone_ok:
                pb_adv_mean = (
                    float(np.mean(bearish_advs))
                    if bearish_advs
                    else (float(np.mean(pullback_all_advs)) if pullback_all_advs else np.nan)
                )
                pb_vol_ratio = (
                    pb_adv_mean / breakout_ref_adv
                    if (not np.isnan(pb_adv_mean) and not np.isnan(breakout_ref_adv) and breakout_ref_adv > 0)
                    else np.nan
                )
                rebound_vol_ratio = (
                    adv / prev_adv if (not np.isnan(prev_adv) and prev_adv > 0) else np.nan
                )

                support_touch_px = min(min_low_so_far, o)
                support_touch_dist_pct = (support_touch_px - box_top) / box_top
                upper_wick_pct = (h - c) / c
                weeks_since = j - pos

                results.append(
                    {
                        "mode": "weekly",
                        "ticker": ticker,
                        "name": name,
                        "market": market,
                        "signal_date": dt,
                        "entry_date": entry_date,
                        "entry_cutoff": entry_date,
                        "entry_close": entry_close,
                        "box_top": box_top,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": fri_vol,
                        "weekly_volume": v,
                        "chg_pct": ((c - prev_close) / prev_close) if prev_close > 0 else np.nan,
                        "body_pct": body_pct,
                        "upper_wick_pct": upper_wick_pct,
                        "dist_from_entry_pct": (c - entry_close) / entry_close,
                        "dist_from_box_top_pct": (c - box_top) / box_top,
                        "support_touch_dist_pct": support_touch_dist_pct,
                        "min_low_during_pullback": min_low_so_far,
                        "min_close_during_pullback": min_close_so_far,
                        "pullback_vol_ratio": pb_vol_ratio,
                        "rebound_vol_ratio": rebound_vol_ratio,
                        "stop_loss_box": box_top,
                        "stop_loss_10": max(box_top, c * (1.0 + config.section2_stop_loss_pct)),
                        "stop_loss_15": max(box_top, c * (1.0 + config.section1_stop_loss_pct)),
                        "target_price_40": c * (1.0 + config.take_profit_pct),
                        "trading_days_since_entry": weeks_since * 5,
                        "weeks_since_entry": weeks_since,
                        "days_since_entry": (dt - entry_date).days,
                        "entry_soft_score": entry_soft_score,
                        "entry_chart85": entry_chart85,
                        "entry_chart_grade": entry_chart_grade,
                    }
                )
                if first_signal_only:
                    break

            if c < o or c < prev_close:
                bearish_advs.append(adv)
            pullback_all_advs.append(adv)
            prev_close = c
            prev_adv = adv

    return pd.DataFrame(results)


def _has_recent_raw_breakout(
    w_sub: pd.DataFrame,
    recent_cutoff: pd.Timestamp,
    period: int = 45,
    r: int = 2,
) -> bool:
    if len(w_sub) < period + 5:
        return False
    bt = _compute_kiwoom_box_top_array(w_sub["high"].to_numpy(dtype=float), period=period, r=r)
    c = w_sub["close"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        raw = (c[3:] > bt[3:]) & (c[2:-1] > bt[2:-1]) & (c[1:-2] > bt[1:-2]) & (c[:-3] <= bt[:-3])
    recent_mask = w_sub.index[3:] >= recent_cutoff
    return bool(np.any(raw & recent_mask))


def load_cached_prescreen_pb_codes(
    last_completed_friday: pd.Timestamp,
    cache_meta: dict | None,
    *,
    as_of_ts: pd.Timestamp | None = None,
    max_lookback_weeks: int = 8,
    min_soft_score: int = 60,
    ignore_regime: bool = False,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
) -> set[str] | None:
    """Parquet 메타 지문 및 스캔 파라미터가 일치하는 당주 눌림 최종후보 캐시가 있으면 코드 집합 반환."""
    if not cache_meta:
        return None
    fri_str = last_completed_friday.strftime("%Y-%m-%d")
    pb_cache_path = (
        cache_dir
        / "meta"
        / f"prescreen_pb_{fri_str}_w{max_lookback_weeks}_ms{min_soft_score}_ir{int(ignore_regime)}_p{config.period}_r{config.r}.json"
    )
    if not pb_cache_path.exists():
        return None
    try:
        raw_pb = json.loads(pb_cache_path.read_text(encoding="utf-8"))
        cutoff_ok = True
        if as_of_ts is not None:
            expected_cutoff = (as_of_ts - timedelta(weeks=max_lookback_weeks + 2)).strftime("%Y-%m-%d")
            cutoff_ok = raw_pb.get("cutoff") == expected_cutoff
        if (
            isinstance(raw_pb, dict)
            and raw_pb.get("friday") == fri_str
            and cutoff_ok
            and int(raw_pb.get("num_rows", -1)) == int(cache_meta.get("num_rows", -2))
            and int(raw_pb.get("file_size", -1)) == int(cache_meta.get("file_size", -2))
            and isinstance(raw_pb.get("codes"), list)
        ):
            return {str(x).zfill(6) for x in raw_pb["codes"]}
    except Exception:
        return None
    return None


def run_pullback_scan(
    *,
    weekly_all: pd.DataFrame | None = None,
    weekly_map: dict[str, pd.DataFrame],
    universe_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    regime: dict[str, dict],
    now_dt: pd.Timestamp,
    strict: bool = False,
    ignore_regime: bool = False,
    min_soft_score: int = 60,
    max_lookback_days: int = 40,
    max_lookback_weeks: int = 8,
    min_body_pct: float = 0.01,
    as_of: str | None = None,
    offline: bool = False,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_meta: dict | None = None,
    cache_dir: Path = DATA_CACHE_DIR,
) -> dict:
    """
    단일 고속 패스로 섹션 2(일봉 눌림 모드 A)와 섹션 3(주봉 눌림 모드 B) 동시 스캔.
    국면 금지 시 조건 통과 종목은 daily_ref / weekly_ref로 분리 표시(차트 포함).
    """
    valid_codes = set(universe_df["code"].astype(str).str.zfill(6).tolist())
    name_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["name"]))
    market_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["market"]))

    if cache_meta and cache_meta.get("max_date") is not None:
        max_cache_dt = pd.Timestamp(cache_meta["max_date"])
    elif weekly_all is not None and not weekly_all.empty:
        max_cache_dt = pd.Timestamp(weekly_all["date"].max())
    elif weekly_map:
        max_cache_dt = max(pd.Timestamp(df.index.max()) for df in weekly_map.values() if not df.empty)
    else:
        max_cache_dt = now_dt.normalize()

    as_of_ts = (
        pd.Timestamp(as_of).normalize()
        if as_of
        else (max_cache_dt if offline else now_dt.normalize())
    )
    this_week_monday = as_of_ts - timedelta(days=as_of_ts.weekday())
    this_week_friday = this_week_monday + timedelta(days=4)
    last_completed_friday = this_week_friday - timedelta(days=7)
    recent_entry_cutoff = as_of_ts - timedelta(weeks=max_lookback_weeks + 2)

    # 직전 확정 금요일 기준 최근 N주 1차 매수 이력 최종후보 코드 캐싱 (확정 주봉 불변 -> 당일 재실행 시 즉시 재사용)
    pb_cache_path = None
    pb_final_codes: set[str] | None = None
    cutoff_str = recent_entry_cutoff.strftime("%Y-%m-%d")
    reg_len = int(len(regime_df)) if (regime_df is not None and not regime_df.empty) else 0
    if as_of is None:
        meta_dir = cache_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        fri_str = last_completed_friday.strftime("%Y-%m-%d")
        pb_cache_path = (
            meta_dir
            / f"prescreen_pb_{fri_str}_w{max_lookback_weeks}_ms{min_soft_score}_ir{int(ignore_regime)}_p{config.period}_r{config.r}.json"
        )
        if pb_cache_path.exists():
            try:
                raw_pb = json.loads(pb_cache_path.read_text(encoding="utf-8"))
                meta_match = (
                    cache_meta is not None
                    and int(raw_pb.get("num_rows", -1)) == int(cache_meta.get("num_rows", -2))
                    and int(raw_pb.get("file_size", -1)) == int(cache_meta.get("file_size", -2))
                )
                size_match = int(raw_pb.get("map_size", -1)) == len(weekly_map)
                if (
                    isinstance(raw_pb, dict)
                    and raw_pb.get("friday") == fri_str
                    and raw_pb.get("cutoff") == cutoff_str
                    and int(raw_pb.get("reg_len", -1)) == reg_len
                    and (meta_match or size_match)
                    and isinstance(raw_pb.get("codes"), list)
                ):
                    pb_final_codes = {str(x).zfill(6) for x in raw_pb["codes"]}
            except Exception:
                pb_final_codes = None

    recent_candidates: dict[str, pd.DataFrame] = {}
    iter_codes = (valid_codes & pb_final_codes) if pb_final_codes is not None else valid_codes
    for code in iter_codes:
        wdf = weekly_map.get(code)
        if wdf is None or wdf.empty:
            continue
        # 미완성 진행 중 주봉(캐시의 당주 부분봉 등)이 1차 돌파 확정 신호로 오인되지 않도록 직전 확정 금요일까지만 평가
        w_sub = wdf[wdf.index <= last_completed_friday]
        if pb_final_codes is None:
            if not _has_recent_raw_breakout(w_sub, recent_entry_cutoff, period=config.period, r=config.r):
                continue
        mkt = market_map.get(code, "")
        sdf = detect_weekly_box_entries_with_regime(
            w_sub,
            market=mkt,
            regime_df=regime_df,
            config=config,
            min_soft_score=min_soft_score,
            use_market_regime=not ignore_regime,
        )
        recent_sigs = sdf[(sdf.index >= recent_entry_cutoff) & sdf["final_signal"]]
        if not recent_sigs.empty:
            recent_candidates[code] = sdf

    if pb_cache_path is not None and pb_final_codes is None:
        try:
            payload = {
                "friday": last_completed_friday.strftime("%Y-%m-%d"),
                "cutoff": cutoff_str,
                "reg_len": reg_len,
                "map_size": len(weekly_map),
                "codes": sorted(recent_candidates.keys()),
            }
            if cache_meta is not None:
                payload["num_rows"] = int(cache_meta.get("num_rows", 0))
                payload["file_size"] = int(cache_meta.get("file_size", 0))
            pb_cache_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    print(
        f"[섹션 2·3 스캔] 최근 {max_lookback_weeks}주 내 1차 매수 이력 후보: {len(recent_candidates)}종목",
        flush=True,
    )

    live_quotes: dict[str, dict] = {}
    if not offline and recent_candidates:
        live_quotes = fetch_realtime_stock_quotes_batch(list(recent_candidates.keys()), batch_size=40)

    start_recent_dt = recent_entry_cutoff - timedelta(days=15)
    start_recent = start_recent_dt.strftime("%Y-%m-%d")
    end_recent = as_of_ts.strftime("%Y-%m-%d")
    io_workers = min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers)))

    daily_recent_map: dict[str, pd.DataFrame] = {}
    if recent_candidates:
        if offline:
            dmap = load_daily_signaled_cache(
                list(recent_candidates.keys()),
                config=config,
                cache_dir=cache_dir,
                min_date=start_recent_dt - timedelta(days=15),
                max_workers=io_workers,
            )
            for c, ddf in dmap.items():
                daily_recent_map[c] = ddf[ddf.index <= as_of_ts]
        else:
            def _fetch_one(code: str) -> tuple[str, pd.DataFrame | None]:
                try:
                    ddf = fetch_daily_fdr(code, start_recent, end_recent)
                    if not ddf.empty:
                        ddf = merge_intraday_into_daily(ddf, live_quotes.get(code), today=as_of_ts)
                        return code, ddf
                except Exception:
                    pass
                return code, None

            with ThreadPoolExecutor(max_workers=io_workers) as pool:
                futs = [pool.submit(_fetch_one, c) for c in recent_candidates]
                for fut in as_completed(futs):
                    c, ddf = fut.result()
                    if ddf is not None and not ddf.empty:
                        daily_recent_map[c] = ddf

    # D-1 오탐 방지: 시장 전체 최신 거래일(target_daily_dt) 산출
    # 당일 장중/장마감 실시간 시세가 1종목이라도 확인되면 target_daily_dt를 당일로 고정
    today_live_confirmed = False
    if not offline and as_of is None and as_of_ts.weekday() < 5:
        for q in live_quotes.values():
            q_dt = _parse_quote_date(str(q.get("traded_at", "")))
            if (
                q_dt == as_of_ts
                and str(q.get("market_status", "")).upper() != "PREOPEN"
                and float(q.get("volume", 0.0) or 0.0) > 0
                and not q.get("is_halted", False)
            ):
                today_live_confirmed = True
                break

    if daily_recent_map:
        max_avail_dt = max(d.index.max() for d in daily_recent_map.values())
        target_daily_dt = as_of_ts if today_live_confirmed else max_avail_dt
    else:
        target_daily_dt = as_of_ts

    rows_daily_ok: list[pd.DataFrame] = []
    rows_daily_ref: list[pd.DataFrame] = []
    rows_weekly_ok: list[pd.DataFrame] = []
    rows_weekly_ref: list[pd.DataFrame] = []
    weekly_eval_map: dict[str, pd.DataFrame] = {}

    for code, sdf in recent_candidates.items():
        mkt = market_map.get(code, "")
        nm = name_map.get(code, "")
        quote = live_quotes.get(code)
        regime_ok = (
            True
            if (ignore_regime or not config.use_market_regime)
            else bool(regime.get(mkt, {}).get("is_bull", True))
        )
        hold_reason = "" if regime_ok else f"{mkt} 20주선 하회"

        ddf = daily_recent_map.get(code)

        # 1) 섹션 2: 일봉 눌림 반등 양봉 (모드 A) — 최신 거래일 일치 종목만 허용(D-1 오탐 차단)
        if ddf is not None and not ddf.empty and ddf.index.max() == target_daily_dt:
            pb_d = detect_daily_pullback_bullish(
                daily_df=ddf,
                weekly_signals=sdf,
                entry_col="final_signal",
                max_lookback_days=max_lookback_days,
                min_body_pct=min_body_pct,
                allow_reclaim_entry=not strict,
                strict_daily_support=config.strict_daily_support,
                first_signal_only=False,
                ticker=code,
                name=nm,
                market=mkt,
                config=config,
            )
            if not pb_d.empty:
                pb_d_latest = pb_d[pb_d["signal_date"] == target_daily_dt].sort_values("entry_date").tail(1).copy()
                if not pb_d_latest.empty:
                    pb_d_latest["hold_reason"] = hold_reason
                    if regime_ok:
                        rows_daily_ok.append(pb_d_latest)
                    else:
                        rows_daily_ref.append(pb_d_latest)

        # 2) 섹션 3: 주봉 눌림 반등 양봉 (모드 B) — 최신 주봉 병합 후 지표(box_top/MA120/EMA224) 재계산
        w_eval = sdf.copy()
        if ddf is not None and not ddf.empty:
            w_recent = resample_to_weekly(ddf)
            w_recent = w_recent[w_recent.index > last_completed_friday]
            if not w_recent.empty:
                for wk_idx, wk_row in w_recent.iterrows():
                    if wk_idx in w_eval.index:
                        for col in (
                            "open",
                            "high",
                            "low",
                            "close",
                            "volume",
                            "fri_volume",
                            "trade_value",
                            "trading_days",
                            "week_start",
                            "week_end",
                        ):
                            if col in wk_row.index and col in w_eval.columns:
                                w_eval.loc[wk_idx, col] = wk_row[col]
                        w_eval.loc[wk_idx, "avg_daily_vol"] = (
                            float(wk_row["volume"]) / max(float(wk_row["trading_days"]), 1.0)
                        )
                        w_eval.loc[wk_idx, "final_signal"] = False
                        w_eval.loc[wk_idx, "filtered_signal"] = False
                    else:
                        new_row = {col: np.nan for col in w_eval.columns}
                        for col in (
                            "open",
                            "high",
                            "low",
                            "close",
                            "volume",
                            "fri_volume",
                            "trade_value",
                            "trading_days",
                            "week_start",
                            "week_end",
                        ):
                            if col in wk_row.index and col in w_eval.columns:
                                new_row[col] = wk_row[col]
                        new_row["avg_daily_vol"] = (
                            float(wk_row["volume"]) / max(float(wk_row["trading_days"]), 1.0)
                        )
                        new_row["final_signal"] = False
                        new_row["filtered_signal"] = False
                        w_eval.loc[wk_idx] = new_row
                w_eval = w_eval.sort_index()
                # 차트 및 판정 정합성 확보: 잠정 주봉의 box_top, sma120, ema224 최신화
                w_eval["box_top"] = compute_kiwoom_box_top(w_eval, period=config.period, r=config.r)
                w_eval["sma120"] = (
                    w_eval["close"]
                    .rolling(window=config.sma_period, min_periods=config.sma_period)
                    .mean()
                )
                w_eval["ema224"] = (
                    w_eval["close"]
                    .ewm(span=config.ema_period, adjust=False, min_periods=config.ema_period)
                    .mean()
                )

                # 당일 개장 확인됐으나 개별 종목 거래량 0(또는 거래정지) 시 전일 거래량 오탐 차단
                if today_live_confirmed and ddf.index.max() < target_daily_dt:
                    w_eval.loc[w_eval.index[-1], "fri_volume"] = 0.0
                elif (
                    quote is not None
                    and today_live_confirmed
                    and (float(quote.get("volume", 0.0) or 0.0) <= 0 or quote.get("is_halted", False))
                ):
                    w_eval.loc[w_eval.index[-1], "fri_volume"] = 0.0

        latest_wk = w_eval.index.max()
        weekly_eval_map[code] = w_eval
        pb_w = detect_weekly_pullback_bullish(
            weekly_signals=w_eval,
            entry_col="final_signal",
            max_lookback_weeks=max_lookback_weeks,
            min_body_pct=min_body_pct,
            allow_reclaim_entry=not strict,
            first_signal_only=False,
            ticker=code,
            name=nm,
            market=mkt,
            config=config,
        )
        if not pb_w.empty:
            pb_w_latest = pb_w[pb_w["signal_date"] == latest_wk].sort_values("entry_date").tail(1).copy()
            if not pb_w_latest.empty:
                pb_w_latest["hold_reason"] = hold_reason
                if regime_ok:
                    rows_weekly_ok.append(pb_w_latest)
                else:
                    rows_weekly_ref.append(pb_w_latest)

    excl_cache: dict[str, list[str]] = {}
    excluded_live: list[dict] = []

    def _finalize(parts: list[pd.DataFrame], split_vol: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not parts:
            return pd.DataFrame(), pd.DataFrame()
        df = score_pullback_dataframe(pd.concat(parts, ignore_index=True), config=config)
        df = df[
            (df["close"] >= config.min_price)
            & (df["close"] <= config.max_price)
            & (df["volume"] >= config.candidate_min_daily_vol)
        ].copy()
        if not offline and not df.empty:
            keep = []
            for _, r in df.iterrows():
                code = str(r["ticker"])
                if code not in excl_cache:
                    reasons = check_candidate_realtime_exclusions(code, quote=live_quotes.get(code))
                    excl_cache[code] = reasons
                    if reasons:
                        excluded_live.append(
                            {"code": code, "name": str(r["name"]), "reasons": reasons}
                        )
                keep.append(len(excl_cache[code]) == 0)
            df = df[keep].copy()
        df = df.sort_values(
            ["pullback_score", "rebound_vol_ratio", "body_pct"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        if not split_vol:
            ref_df = df[df["volume"] >= config.candidate_min_daily_vol].reset_index(drop=True)
            return ref_df, pd.DataFrame()
        main_df = df[df["volume"] >= config.min_daily_vol].reset_index(drop=True)
        cand_df = df[
            (df["volume"] >= config.candidate_min_daily_vol)
            & (df["volume"] < config.min_daily_vol)
        ].reset_index(drop=True)
        return main_df, cand_df

    daily_main, daily_cand = _finalize(rows_daily_ok, split_vol=True)
    daily_ref, _ = _finalize(rows_daily_ref, split_vol=False)
    weekly_main, weekly_cand = _finalize(rows_weekly_ok, split_vol=True)
    weekly_ref, _ = _finalize(rows_weekly_ref, split_vol=False)

    def _attach_charts(df: pd.DataFrame, strategy_label: str, sl_col: str, sl_label: str) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.copy()
        charts: list[str] = []
        for _, r in out.iterrows():
            code = str(r["ticker"])
            w_df = weekly_eval_map.get(code)
            if w_df is None or w_df.empty:
                charts.append("")
                continue
            try:
                b64 = render_weekly_box_chart_b64(
                    w_df,
                    ticker=code,
                    name=str(r["name"]),
                    market=str(r["market"]),
                    grade=f"{r['grade']}등급",
                    score=int(r["pullback_score"]),
                    strategy_label=strategy_label,
                    entry_date=pd.Timestamp(r["entry_date"]),
                    pullback_date=pd.Timestamp(r["signal_date"]),
                    pullback_price=float(r["close"]),
                    box_top_override=float(r["box_top"]),
                    stop_loss_price=float(r[sl_col]),
                    stop_loss_label=sl_label,
                    take_profit_price=float(r["target_price_40"]),
                )
            except Exception:
                b64 = ""
            charts.append(b64)
        out["_chart_b64"] = charts
        return out

    daily_main = _attach_charts(daily_main, "일봉 눌림 반등 (모드 A)", "stop_loss_10", "손절(-10%)")
    daily_cand = _attach_charts(daily_cand, "일봉 눌림 예상후보 (모드 A)", "stop_loss_10", "손절(-10%)")
    daily_ref = _attach_charts(daily_ref, "일봉 눌림 보류 (모드 A)", "stop_loss_10", "손절(-10%)")
    weekly_main = _attach_charts(weekly_main, "주봉 눌림 반등 (모드 B)", "stop_loss_box", "손절(상단)")
    weekly_cand = _attach_charts(weekly_cand, "주봉 눌림 예상후보 (모드 B)", "stop_loss_box", "손절(상단)")
    weekly_ref = _attach_charts(weekly_ref, "주봉 눌림 보류 (모드 B)", "stop_loss_box", "손절(상단)")

    return {
        "as_of": as_of_ts,
        "candidate_count": len(recent_candidates),
        "daily_main": daily_main,
        "daily_cand": daily_cand,
        "daily_ref": daily_ref,
        "weekly_main": weekly_main,
        "weekly_cand": weekly_cand,
        "weekly_ref": weekly_ref,
        "excluded_live": excluded_live,
    }
