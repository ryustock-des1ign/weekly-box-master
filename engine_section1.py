"""섹션 1 엔진: 1차 주봉 박스상단(45,2) 돌파 + 5대 Hard Filter + 종합신뢰도(차트85 + 뉴스·테마15) + 악재주의."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
import html
import json
from pathlib import Path
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from chart_renderer import render_weekly_box_chart_b64
from config import DATA_CACHE_DIR, DEFAULT_CONFIG, KST, MasterConfig
from data_loader import (
    PARQUET_LOAD_MAX_WORKERS,
    fetch_realtime_stock_quotes_batch,
    find_latest_weekly_cache,
    load_weekly_recent_returns,
    parse_num,
    synthesize_provisional_weekly_bar,
)
from universe_filter import (
    apply_basic_price_volume_filter,
    check_candidate_realtime_exclusions,
)


HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
FP_EPS = 1e-9

POSITIVE_NEWS_KEYWORDS: tuple[str, ...] = (
    "수주",
    "실적",
    "호실적",
    "영업이익",
    "흑자전환",
    "공급계약",
    "증설",
    "정책",
    "수혜",
    "신고가",
    "최대",
    "특허",
    "승인",
    "인수",
    "MOU",
    "협약",
    "수출",
    "성장",
    "확대",
    "계약",
)

NEGATIVE_NEWS_KEYWORDS: tuple[str, ...] = (
    "유상증자",
    "횡령",
    "배임",
    "감사의견",
    "적자전환",
    "소송",
    "압수수색",
    "불성실",
    "상장폐지",
    "거래정지",
    "부도",
    "회생",
    "분식회계",
    "영업정지",
)

# 10년 백테스트(Stage 3 최종 1안 395거래) 차트·수급 85점 비례 구간별 실측 참고치
GRADE_REFERENCE_STATS: dict[str, dict[str, float]] = {
    "S등급": {"win_rate": 53.1, "avg_ret": 19.22, "pf": 3.23, "trades": 49},
    "A등급": {"win_rate": 39.8, "avg_ret": 10.61, "pf": 2.03, "trades": 88},
    "B등급": {"win_rate": 25.4, "avg_ret": 2.95, "pf": 1.26, "trades": 71},
    "C등급": {"win_rate": 20.9, "avg_ret": 0.42, "pf": 1.04, "trades": 187},
}


@dataclass(frozen=True)
class NewsThemeResult:
    theme_score: int           # 0~8점
    news_score: int            # 0~7점 (악재 시 0점)
    total_score: int           # 0~15점
    main_themes: str
    news_count_14d: int
    pos_news_count: int
    has_bad_news: bool
    bad_news_keywords: list[str]
    headline: str
    warning_tag: str           # "[악재주의:...]" 또는 ""


@dataclass(frozen=True)
class ChartConfidenceResult:
    chart_score: int           # 0~85점
    chart_grade: str           # S등급/A등급/B등급/C등급
    ref_win_rate: float
    ref_avg_ret: float
    reasons: str


@dataclass(frozen=True)
class TotalConfidenceResult:
    total_score: int           # 0~100점
    chart_score: int           # 0~85점
    news_theme_score: int      # 0~15점
    grade: str                 # S등급/A등급/B등급/C등급
    ref_win_rate: float
    summary_text: str


# =============================================================================
# 1. 키움 원본 박스상단 수식 (기간=45, R=2) 및 주봉 기술적 지표
# =============================================================================
def _compute_kiwoom_box_arrays(
    highs: np.ndarray,
    period: int = 45,
    r: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    키움 주봉 원본 수식의 비트 단위 100% 동치 고속 희소 이벤트 구현:
      TOP = HIGHEST(H, 기간);
      DOUBLE = VALUEWHEN(1, H > TOP(1), H);
      박스상단 = VALUEWHEN(1, BARSSINCE(H > TOP(1)) == (기간 - R), DOUBLE);
    """
    n = len(highs)
    box_top = np.full(n, np.nan, dtype=float)
    bars_since_arr = np.full(n, np.nan, dtype=float)
    double_arr = np.full(n, np.nan, dtype=float)

    if n <= period:
        return box_top, double_arr, bars_since_arr

    win = np.lib.stride_tricks.sliding_window_view(highs[:-1], period)
    top_prev = win.max(axis=1)
    with np.errstate(invalid="ignore"):
        events = np.flatnonzero(highs[period:] > top_prev) + period

    if len(events) == 0:
        return box_top, double_arr, bars_since_arr

    target_bars = period - r
    upd_indices: list[int] = []
    upd_vals: list[float] = []
    n_ev = len(events)
    for k in range(n_ev):
        p = int(events[k])
        nxt = int(events[k + 1]) if k + 1 < n_ev else n
        hp = float(highs[p])
        double_arr[p:nxt] = hp
        bars_since_arr[p:nxt] = np.arange(nxt - p, dtype=float)
        if 0 <= target_bars < (nxt - p):
            upd_indices.append(p + target_bars)
            upd_vals.append(hp)

    n_u = len(upd_indices)
    for k in range(n_u):
        u0 = upd_indices[k]
        u1 = upd_indices[k + 1] if k + 1 < n_u else n
        box_top[u0:u1] = upd_vals[k]

    return box_top, double_arr, bars_since_arr


def _compute_kiwoom_box_top_array(
    highs: np.ndarray,
    period: int = 45,
    r: int = 2,
) -> np.ndarray:
    """DataFrame 할당 없이 box_top 1D numpy 배열만 고속 산출 (사전 스크리닝 전용)."""
    return _compute_kiwoom_box_arrays(highs, period=period, r=r)[0]


def compute_kiwoom_box_state(
    df: pd.DataFrame,
    period: int = 45,
    r: int = 2,
) -> pd.DataFrame:
    """
    키움 주봉 원본 수식 정확 구현:
      TOP = HIGHEST(H, 기간);
      DOUBLE = VALUEWHEN(1, H > TOP(1), H);
      박스상단 = VALUEWHEN(1, BARSSINCE(H > TOP(1)) == (기간 - R), DOUBLE);
    """
    highs = df["high"].to_numpy(dtype=float)
    box_top, double_arr, bars_since_arr = _compute_kiwoom_box_arrays(highs, period=period, r=r)
    return pd.DataFrame(
        {
            "box_top": box_top,
            "double_high": double_arr,
            "bars_since_high": bars_since_arr,
        },
        index=df.index,
    )


def compute_kiwoom_box_top(
    df: pd.DataFrame,
    period: int = 45,
    r: int = 2,
) -> pd.Series:
    return compute_kiwoom_box_state(df, period=period, r=r)["box_top"].rename("box_top")


def add_weekly_indicators(
    weekly_df: pd.DataFrame,
    config: MasterConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """주봉 OHLCV에 키움 박스상단, 장기 이평, 일평균 거래량, 이격률, 수급 지표를 추가."""
    df = weekly_df.copy()

    box_state = compute_kiwoom_box_state(df, period=config.period, r=config.r)
    df["box_top"] = box_state["box_top"]
    df["double_high"] = box_state["double_high"]
    df["bars_since_high"] = box_state["bars_since_high"]

    if "trading_days" in df.columns:
        tdays = df["trading_days"].astype(float).clip(lower=1.0)
    else:
        tdays = pd.Series(5.0, index=df.index, dtype=float)
    df["avg_daily_vol"] = df["volume"] / tdays

    df["sma120"] = (
        df["close"]
        .rolling(window=config.sma_period, min_periods=config.sma_period)
        .mean()
    )
    df["ema224"] = (
        df["close"]
        .ewm(span=config.ema_period, adjust=False, min_periods=config.ema_period)
        .mean()
    )
    df["vol_ma20"] = (
        df["volume"]
        .rolling(window=config.vol_ma_period, min_periods=config.vol_ma_period)
        .mean()
    )
    df["adv_ma20"] = (
        df["avg_daily_vol"]
        .rolling(window=config.vol_ma_period, min_periods=config.vol_ma_period)
        .mean()
    )

    hhv52 = df["high"].rolling(
        window=config.hhv_period, min_periods=config.hhv_min_periods
    ).max()
    df["hhv52_prev"] = hhv52.shift(1)
    df["hhv52_pre"] = hhv52.shift(3)

    prev_close = df["close"].shift(1).replace(0, np.nan)
    open_safe = df["open"].replace(0, np.nan)
    box_safe = df["box_top"].replace(0, np.nan)
    sma120_safe = df["sma120"].replace(0, np.nan)
    ema224_safe = df["ema224"].replace(0, np.nan)
    close_safe = df["close"].replace(0, np.nan)

    df["chg_pct"] = (df["close"] - prev_close) / prev_close
    df["body_pct"] = (df["close"] - open_safe) / open_safe
    df["box_gap"] = (df["close"] - box_safe) / box_safe
    df["disp120"] = (df["close"] - sma120_safe) / sma120_safe
    df["disp224"] = (df["close"] - ema224_safe) / ema224_safe

    df["upper_wick"] = (df["high"] - df["close"]) / close_safe
    df["true_upper_wick"] = (df["high"] - np.maximum(df["open"], df["close"])) / close_safe

    df["ratio_to_52w_high"] = df["close"] / df["hhv52_prev"].replace(0, np.nan)
    df["ratio_to_52w_pre"] = df["close"] / df["hhv52_pre"].replace(0, np.nan)

    adv_ref = df["adv_ma20"].shift(3).replace(0, np.nan)
    df["max3_adv"] = pd.concat(
        [df["avg_daily_vol"].shift(2), df["avg_daily_vol"].shift(1), df["avg_daily_vol"]],
        axis=1,
    ).max(axis=1)
    df["max3_adv_ratio"] = df["max3_adv"] / adv_ref

    if "trade_value" in df.columns:
        df["max3_trade_value"] = pd.concat(
            [df["trade_value"].shift(2), df["trade_value"].shift(1), df["trade_value"]],
            axis=1,
        ).max(axis=1)
    else:
        est_tv = df["close"] * df["volume"]
        df["max3_trade_value"] = pd.concat(
            [est_tv.shift(2), est_tv.shift(1), est_tv],
            axis=1,
        ).max(axis=1)

    return df


# =============================================================================
# 2. 5대 Hard Filter + Soft Score + 1차 주봉 돌파 신호 엔진
# =============================================================================
def _count_prior_same_box_signals(
    df: pd.DataFrame,
    raw_signal: pd.Series,
    lookback: int = 52,
    same_box_tol: float = 0.02,
    min_gap_bars: int = 3,
) -> pd.Series:
    n = len(df)
    counts = np.zeros(n, dtype=int)
    raw_arr = raw_signal.to_numpy(dtype=bool)
    box_arr = df["box_top"].to_numpy(dtype=float)

    prev_sigs: list[int] = []
    for i in range(n):
        prev_sigs = [s for s in prev_sigs if i - s <= lookback]
        bt_i = box_arr[i]
        if not np.isnan(bt_i) and bt_i > 0:
            cnt = 0
            for s in prev_sigs:
                if i - s < min_gap_bars:
                    continue
                bt_s = box_arr[s]
                if not np.isnan(bt_s) and bt_s > 0:
                    if abs(bt_i - bt_s) / bt_s <= same_box_tol:
                        cnt += 1
            counts[i] = cnt
        if raw_arr[i]:
            prev_sigs.append(i)

    return pd.Series(counts, index=df.index, name="prior_same_box_signals")


def compute_soft_score(
    df: pd.DataFrame,
    config: MasterConfig = DEFAULT_CONFIG,
) -> pd.Series:
    """1차 주봉 돌파 Soft Score (100점 만점)."""
    score = pd.Series(0, index=df.index, dtype=int)

    cond1 = (df["sma120"] > df["ema224"]) & (df["sma120"] > df["sma120"].shift(4))
    score = score + cond1.fillna(False).astype(int) * config.score_ma_aligned

    expanding = (df["close"] > df["open"]) & (df["avg_daily_vol"] >= df["avg_daily_vol"].shift(1) * (1.0 - FP_EPS))
    pullback_hold = (df["chg_pct"] >= -0.02 - FP_EPS) & (
        df["avg_daily_vol"] <= 0.6 * df["avg_daily_vol"].shift(2) * (1.0 + FP_EPS)
    )
    cond2 = expanding | pullback_hold
    score = score + cond2.fillna(False).astype(int) * config.score_candle_sig

    vol_ratio = df["max3_adv_ratio"]
    score = score + np.where(
        vol_ratio >= 3.0 - FP_EPS,
        config.score_vol_high,
        np.where(vol_ratio >= 2.0 - FP_EPS, config.score_vol_mid, 0),
    )

    cond4 = (df["box_gap"] >= 0.03 - FP_EPS) & (df["box_gap"] <= 0.25 + FP_EPS)
    score = score + cond4.fillna(False).astype(int) * config.score_box_gap

    cond5 = df["bars_since_high"] >= config.score_consolidation_weeks
    score = score + cond5.fillna(False).astype(int) * config.score_consolidation

    return score.rename("soft_score")


def generate_weekly_signals(
    weekly_df: pd.DataFrame,
    config: MasterConfig = DEFAULT_CONFIG,
    min_soft_score: int | None = None,
) -> pd.DataFrame:
    """주봉 데이터에 대해 raw_signal, 5대 Hard Filter, filtered_signal, soft_score, final_signal 계산."""
    df = add_weekly_indicators(weekly_df, config=config)

    c, o, bt = df["close"], df["open"], df["box_top"]
    breakout_t2 = (c.shift(2) > bt.shift(2)) & (c.shift(3) <= bt.shift(3))
    df["breakout_t2"] = breakout_t2.fillna(False)
    df["raw_signal"] = (
        breakout_t2 & (c.shift(1) > bt.shift(1)) & (c > bt)
    ).fillna(False)

    df["basic_ok"] = apply_basic_price_volume_filter(df, config=config).fillna(False)

    prior_same_cnt = _count_prior_same_box_signals(
        df,
        df["raw_signal"],
        lookback=config.f1_lookback_weeks,
        same_box_tol=config.f1_same_box_tol,
    )
    df["prior_same_box_signals"] = prior_same_cnt
    df["f1_ok"] = (
        (df["ratio_to_52w_pre"] >= config.f1_min_52w_pre_ratio - FP_EPS)
        & (df["ratio_to_52w_high"] >= config.f1_min_52w_t1_ratio - FP_EPS)
        & (prior_same_cnt <= config.f1_max_prior_same_box_signals)
    ).fillna(False)

    vol_up_dump = (
        (c < o)
        & (
            (df["chg_pct"] <= config.f2_bearish_drop_pct + FP_EPS)
            | (df["body_pct"] <= config.f2_bearish_body_pct + FP_EPS)
        )
        & (df["avg_daily_vol"] >= df["avg_daily_vol"].shift(1) * (1.0 - FP_EPS))
    )
    extreme_dump = (
        (c < o)
        & (df["chg_pct"] <= config.f2_extreme_drop_pct + FP_EPS)
        & (
            df["avg_daily_vol"]
            >= config.f2_extreme_drop_min_vol_ratio * df["avg_daily_vol"].shift(1) * (1.0 - FP_EPS)
        )
    )
    df["f2_ok"] = ~(vol_up_dump | extreme_dump).fillna(False)

    df["f3_ok"] = (
        (df["true_upper_wick"] <= config.f3_max_upper_wick + FP_EPS)
        | (df["chg_pct"] >= config.f3_surge_exception_pct - FP_EPS)
    ).fillna(False)

    is_aligned = df["ema224"].isna() | (df["sma120"] >= df["ema224"] * (1.0 - FP_EPS))
    sma120_not_falling = (
        df["sma120"]
        >= df["sma120"].shift(config.f4_sma120_lookback) * config.f4_sma120_min_ratio * (1.0 - FP_EPS)
    )
    strong_breakout_vol = df["max3_adv_ratio"] >= config.f4_strong_vol_mult - FP_EPS
    df["f4_ok"] = (is_aligned | (sma120_not_falling & strong_breakout_vol)).fillna(False)

    vol_ok = (df["max3_adv_ratio"] >= config.f5_min_vol_mult - FP_EPS).fillna(False)
    if config.f5_check_trade_value:
        tv_ok = (df["max3_trade_value"] >= config.f5_min_trade_value - FP_EPS).fillna(False)
        df["f5_ok"] = vol_ok & tv_ok
    else:
        df["f5_ok"] = vol_ok

    df["hard_filters_ok"] = (
        df["f1_ok"] & df["f2_ok"] & df["f3_ok"] & df["f4_ok"] & df["f5_ok"]
    )
    df["filtered_signal"] = df["raw_signal"] & df["basic_ok"] & df["hard_filters_ok"]
    df["soft_score"] = compute_soft_score(df, config=config)

    req_score = config.min_soft_score if min_soft_score is None else min_soft_score
    score_ok = df["soft_score"] >= req_score
    if config.max_box_gap is not None:
        gap_ok = (df["box_gap"] <= config.max_box_gap).fillna(False)
    else:
        gap_ok = pd.Series(True, index=df.index)
    df["final_signal"] = df["filtered_signal"] & score_ok & gap_ok

    return df


# =============================================================================
# 3. 차트·수급 신뢰도 (85점) + 종합 신뢰도 (100점)
# =============================================================================
def grade_from_total_score(score: int) -> str:
    if score >= 85:
        return "S등급"
    if score >= 70:
        return "A등급"
    if score >= 60:
        return "B등급"
    return "C등급"


def grade_from_chart85(chart_score: int) -> str:
    pct = (chart_score / 85.0) * 100.0
    if pct >= 85.0:
        return "S등급"
    if pct >= 70.0:
        return "A등급"
    if pct >= 60.0:
        return "B등급"
    return "C등급"


def compute_chart_confidence_85(
    *,
    bull_candle: bool,
    v0_vs_v1: float,
    box_gap_pct: float,
    sma120: float,
    ema224: float,
    disp120_pct: float,
    t2_adv_ratio: float,
    soft_score: int,
    t2_tv_eok: float,
    market: str,
) -> ChartConfidenceResult:
    score = 0.0
    tags: list[str] = []

    if bull_candle:
        score += 14.0
        if not np.isnan(v0_vs_v1) and v0_vs_v1 >= 1.5:
            score += 13.0
            tags.append(f"수급확장양봉({v0_vs_v1:.1f}x)")
        elif not np.isnan(v0_vs_v1) and v0_vs_v1 >= 1.0:
            score += 8.0
            tags.append(f"양봉·거래증가({v0_vs_v1:.1f}x)")
        elif not np.isnan(v0_vs_v1) and v0_vs_v1 >= 0.6:
            score += 3.0
            tags.append("눌림양봉")
        else:
            tags.append("양봉안착")
    else:
        if not np.isnan(v0_vs_v1) and v0_vs_v1 >= 1.5:
            score += 13.0
        elif not np.isnan(v0_vs_v1) and v0_vs_v1 >= 1.0:
            score += 8.0
        elif not np.isnan(v0_vs_v1) and v0_vs_v1 >= 0.6:
            score += 3.0

    if not np.isnan(box_gap_pct):
        if box_gap_pct >= 30.0:
            score += 24.0
            tags.append(f"강돌파(+{box_gap_pct:.0f}%)")
        elif box_gap_pct >= 20.0:
            score += 19.0
            tags.append(f"여유돌파(+{box_gap_pct:.0f}%)")
        elif box_gap_pct >= 10.0:
            score += 13.0
            tags.append(f"안착(+{box_gap_pct:.0f}%)")
        else:
            score += 2.0

    has_ema = not np.isnan(ema224)
    has_sma = not np.isnan(sma120)
    if has_sma and has_ema and sma120 >= ema224:
        score += 9.0
        tags.append("정배열")
    elif has_sma and not has_ema:
        score += 4.0
        tags.append("120상승")

    if not np.isnan(disp120_pct):
        if disp120_pct >= 60.0:
            score += 8.0
            tags.append(f"강추세(120+{disp120_pct:.0f}%)")
        elif disp120_pct >= 30.0:
            score += 3.0

    if not np.isnan(t2_adv_ratio):
        if t2_adv_ratio <= 3.0:
            score += 9.0
            tags.append(f"2봉전 {t2_adv_ratio:.1f}x")
        elif not np.isnan(v0_vs_v1) and v0_vs_v1 >= 1.0:
            score += 5.0
            tags.append(f"2봉전 {t2_adv_ratio:.1f}x·지속")
        else:
            score += 2.0

    if soft_score >= 65:
        score += 3.0
    elif soft_score >= 60:
        score += 2.0

    if not np.isnan(t2_tv_eok) and t2_tv_eok >= 50.0:
        score += 2.0

    if str(market).upper() == "KOSPI":
        score += 3.0
        tags.append("KOSPI")
    else:
        score += 1.0

    chart_score = int(round(min(max(score, 0.0), 85.0)))
    c_grade = grade_from_chart85(chart_score)
    ref = GRADE_REFERENCE_STATS[c_grade]
    reason_str = "·".join(tags[:4]) if tags else "기본조건통과"

    return ChartConfidenceResult(
        chart_score=chart_score,
        chart_grade=c_grade,
        ref_win_rate=ref["win_rate"],
        ref_avg_ret=ref["avg_ret"],
        reasons=reason_str,
    )


def compute_chart_confidence_from_df(
    sdf: pd.DataFrame,
    pos: int,
    market: str,
) -> ChartConfidenceResult:
    r = sdf.iloc[pos]
    v0_adv = float(r["avg_daily_vol"])
    v1_adv = float(sdf.iloc[pos - 1]["avg_daily_vol"]) if pos >= 1 else np.nan
    v0_vs_v1 = (v0_adv / v1_adv) if (not np.isnan(v1_adv) and v1_adv > 0) else np.nan

    t2_adv = float(sdf.iloc[pos - 2]["avg_daily_vol"]) if pos >= 2 else np.nan
    t3_ma = float(sdf.iloc[pos - 3]["adv_ma20"]) if pos >= 3 else np.nan
    t2_adv_ratio = (
        (t2_adv / t3_ma) if (not np.isnan(t2_adv) and not np.isnan(t3_ma) and t3_ma > 0) else np.nan
    )
    t2_tv_eok = (float(sdf.iloc[pos - 2]["trade_value"]) / 1e8) if pos >= 2 else np.nan

    return compute_chart_confidence_85(
        bull_candle=bool(r["close"] >= r["open"]),
        v0_vs_v1=v0_vs_v1,
        box_gap_pct=float(r["box_gap"]) * 100.0 if pd.notna(r["box_gap"]) else np.nan,
        sma120=float(r["sma120"]) if pd.notna(r["sma120"]) else np.nan,
        ema224=float(r["ema224"]) if pd.notna(r["ema224"]) else np.nan,
        disp120_pct=float(r["disp120"]) * 100.0 if pd.notna(r["disp120"]) else np.nan,
        t2_adv_ratio=t2_adv_ratio,
        soft_score=int(r["soft_score"]) if pd.notna(r["soft_score"]) else 0,
        t2_tv_eok=t2_tv_eok,
        market=market,
    )


def combine_total_confidence(
    chart_res: ChartConfidenceResult,
    nt_res: NewsThemeResult,
) -> TotalConfidenceResult:
    total_score = int(min(max(chart_res.chart_score + nt_res.total_score, 0), 100))
    grade = grade_from_total_score(total_score)
    ref = GRADE_REFERENCE_STATS[grade]

    prefix = f"{nt_res.warning_tag} " if nt_res.warning_tag else ""
    summary_text = f"{prefix}{chart_res.reasons} | {nt_res.headline}"

    return TotalConfidenceResult(
        total_score=total_score,
        chart_score=chart_res.chart_score,
        news_theme_score=nt_res.total_score,
        grade=grade,
        ref_win_rate=ref["win_rate"],
        summary_text=summary_text,
    )


# =============================================================================
# 4. 실시간 경제뉴스(14일) + 네이버 주도 테마 모멘텀 (15점) + 악재주의
# =============================================================================
def fetch_naver_theme_list(
    cache_dir: Path = DATA_CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    meta_dir = cache_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    today_iso = datetime.now().strftime("%Y-%m-%d")
    cache_path = meta_dir / f"leading_themes_{today_iso}.json"
    if use_cache and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, list) and len(raw) > 0:
                return pd.DataFrame(raw)
        except Exception:
            pass

    def _fetch_theme_page(page: int) -> tuple[int, list[dict]]:
        url = f"https://m.stock.naver.com/api/stocks/theme?page={page}&pageSize=100"
        page_rows: list[dict] = []
        try:
            resp = requests.get(url, headers=HEADERS, timeout=8)
            if resp.status_code != 200:
                return page, page_rows
            groups = resp.json().get("groups", [])
            for g in groups:
                total_c = int(g.get("totalCount", 0) or 0)
                rise_c = int(g.get("riseCount", 0) or 0)
                page_rows.append(
                    {
                        "theme_no": int(g["no"]),
                        "theme_name": str(g["name"]),
                        "total_count": total_c,
                        "rise_count": rise_c,
                        "rise_ratio": (rise_c / total_c) if total_c > 0 else 0.0,
                        "day_chg_pct": parse_num(g.get("changeRate")),
                    }
                )
        except Exception:
            pass
        return page, page_rows

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=PARQUET_LOAD_MAX_WORKERS) as pool:
        page_results = sorted(pool.map(_fetch_theme_page, range(1, 6)), key=lambda x: x[0])
    for _pg, pg_rows in page_results:
        if not pg_rows:
            break
        rows.extend(pg_rows)
        if len(pg_rows) < 100:
            break
    if not rows:
        return pd.DataFrame(
            columns=["theme_no", "theme_name", "total_count", "rise_count", "rise_ratio", "day_chg_pct"]
        )
    df_out = pd.DataFrame(rows).drop_duplicates(subset=["theme_no"]).reset_index(drop=True)
    if use_cache and not df_out.empty:
        try:
            records = df_out.where(pd.notna(df_out), None).to_dict(orient="records")
            cache_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return df_out


def load_or_build_theme_members_cache(
    theme_df: pd.DataFrame,
    cache_dir: Path = DATA_CACHE_DIR,
    ttl_days: int = 7,
    max_workers: int = 16,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "naver_theme_members.parquet"
    if cache_path.exists():
        age_days = (time.time() - cache_path.stat().st_mtime) / 86400.0
        if age_days <= ttl_days:
            return pd.read_parquet(cache_path)

    if theme_df.empty:
        return pd.DataFrame(columns=["theme_no", "theme_name", "code"])

    def _fetch_members(theme_no: int, theme_name: str) -> list[dict]:
        out: list[dict] = []
        for page in range(1, 3):
            url = f"https://m.stock.naver.com/api/stocks/theme/{theme_no}?page={page}&pageSize=100"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=6)
                if resp.status_code != 200:
                    break
                stocks = resp.json().get("stocks", [])
                if not stocks:
                    break
                for s in stocks:
                    code = str(s.get("itemCode", "")).zfill(6)
                    if code:
                        out.append({"theme_no": theme_no, "theme_name": theme_name, "code": code})
                if len(stocks) < 100:
                    break
            except Exception:
                break
        return out

    all_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_fetch_members, int(r["theme_no"]), str(r["theme_name"]))
            for _, r in theme_df.iterrows()
        ]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    members_df = (
        pd.DataFrame(all_rows).drop_duplicates(subset=["theme_no", "code"]).reset_index(drop=True)
    )
    if not members_df.empty:
        members_df.to_parquet(cache_path, index=False)
    return members_df


def build_leading_theme_lookup(
    weekly_all: pd.DataFrame | None = None,
    cache_dir: Path = DATA_CACHE_DIR,
    *,
    weekly_map: dict[str, pd.DataFrame] | None = None,
    weekly_cache_path: Path | None = None,
    full_universe_loaded: bool = False,
) -> dict[str, list[dict]]:
    theme_df = fetch_naver_theme_list(cache_dir=cache_dir, use_cache=True)
    if theme_df.empty:
        return {}
    members_df = load_or_build_theme_members_cache(theme_df, cache_dir=cache_dir)
    if members_df.empty:
        return {}

    ret_1w_map: dict[str, float] = {}
    ret_4w_map: dict[str, float] = {}
    wpath = weekly_cache_path or find_latest_weekly_cache(cache_dir=cache_dir)
    if wpath is not None and wpath.exists():
        ret_1w_map, ret_4w_map = load_weekly_recent_returns(
            wpath,
            cache_dir=cache_dir,
            weekly_map=weekly_map,
            full_universe_loaded=full_universe_loaded,
        )
    elif weekly_map:
        for code, grp in weekly_map.items():
            c = grp["close"].to_numpy(dtype=float)
            if len(c) >= 2 and c[-2] > 0:
                ret_1w_map[str(code)] = float((c[-1] / c[-2] - 1.0) * 100.0)
            if len(c) >= 5 and c[-5] > 0:
                ret_4w_map[str(code)] = float((c[-1] / c[-5] - 1.0) * 100.0)
    elif weekly_all is not None and not weekly_all.empty:
        tail_df = weekly_all.sort_values(["code", "date"]).groupby("code", sort=False).tail(6)
        for code, grp in tail_df.groupby("code", sort=False):
            c = grp["close"].to_numpy(dtype=float)
            if len(c) >= 2 and c[-2] > 0:
                ret_1w_map[str(code)] = (c[-1] / c[-2] - 1.0) * 100.0
            if len(c) >= 5 and c[-5] > 0:
                ret_4w_map[str(code)] = (c[-1] / c[-5] - 1.0) * 100.0

    m = members_df.copy()
    m["code"] = m["code"].astype(str).str.zfill(6)
    m["ret_1w"] = m["code"].map(ret_1w_map)
    m["ret_4w"] = m["code"].map(ret_4w_map)
    theme_hist = m.groupby("theme_no", as_index=False).agg(
        avg_ret_1w=("ret_1w", "mean"),
        avg_ret_4w=("ret_4w", "mean"),
    )

    ranked = theme_df.merge(theme_hist, on="theme_no", how="left")
    ranked["day_chg_pct"] = ranked["day_chg_pct"].fillna(0.0)
    ranked["avg_ret_1w"] = ranked["avg_ret_1w"].fillna(0.0)
    ranked["avg_ret_4w"] = ranked["avg_ret_4w"].fillna(0.0)

    ranked["momentum_score"] = (
        0.35 * ranked["avg_ret_4w"].rank(pct=True)
        + 0.30 * ranked["avg_ret_1w"].rank(pct=True)
        + 0.25 * ranked["day_chg_pct"].rank(pct=True)
        + 0.10 * ranked["rise_ratio"].rank(pct=True)
    )
    ranked = ranked.sort_values("momentum_score", ascending=False).reset_index(drop=True)
    n_themes = len(ranked)
    ranked["rank"] = np.arange(1, n_themes + 1)
    ranked["top_pct"] = (ranked["rank"] / max(n_themes, 1)) * 100.0

    theme_info_map: dict[int, dict] = {}
    for _, r in ranked.iterrows():
        theme_info_map[int(r["theme_no"])] = {
            "theme_no": int(r["theme_no"]),
            "theme_name": str(r["theme_name"]),
            "rank": int(r["rank"]),
            "top_pct": float(r["top_pct"]),
            "day_chg_pct": float(r["day_chg_pct"]),
            "avg_ret_4w": float(r["avg_ret_4w"]),
        }

    code_to_themes: dict[str, list[dict]] = {}
    for _, r in members_df.iterrows():
        tinfo = theme_info_map.get(int(r["theme_no"]))
        if tinfo is not None:
            code_to_themes.setdefault(str(r["code"]).zfill(6), []).append(tinfo)

    for code in code_to_themes:
        code_to_themes[code].sort(key=lambda x: x["rank"])

    return code_to_themes


def _clean_title(title: str) -> str:
    t = html.unescape(str(title or "")).strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+-\s+[^-]{2,20}$", "", t).strip()
    return t


def _fetch_naver_stock_news_14d(code: str, cutoff_dt: pd.Timestamp) -> list[dict]:
    articles: list[dict] = []
    for page in range(1, 3):
        url = f"https://m.stock.naver.com/api/news/stock/{code}?page={page}&pageSize=40"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=6)
            if resp.status_code != 200:
                break
            clusters = resp.json()
            if not isinstance(clusters, list) or not clusters:
                break
            oldest_dt = None
            for cl in clusters:
                for it in cl.get("items", []):
                    dt_raw = str(it.get("datetime", ""))
                    if len(dt_raw) < 8:
                        continue
                    try:
                        dt = pd.to_datetime(dt_raw[:12], format="%Y%m%d%H%M")
                    except Exception:
                        try:
                            dt = pd.to_datetime(dt_raw[:8], format="%Y%m%d")
                        except Exception:
                            continue
                    oldest_dt = dt if oldest_dt is None else min(oldest_dt, dt)
                    if dt >= cutoff_dt:
                        title = _clean_title(it.get("titleFull") or it.get("title") or "")
                        if title:
                            articles.append({"dt": dt, "title": title, "source": "naver"})
            if oldest_dt is not None and oldest_dt < cutoff_dt:
                break
        except Exception:
            break
    return articles


def _fetch_google_news_rss_14d(stock_name: str, cutoff_dt: pd.Timestamp) -> list[dict]:
    if not stock_name:
        return []
    q = urllib.parse.quote(f'"{stock_name}" 주식 when:14d')
    url = f"https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
    articles: list[dict] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=6)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        for it in root.findall(".//item")[:40]:
            title = _clean_title(it.findtext("title") or "")
            pub = it.findtext("pubDate") or ""
            if not title or stock_name not in title:
                continue
            try:
                parsed_ts = pd.Timestamp(parsedate_to_datetime(pub))
                dt = (
                    parsed_ts.tz_convert(KST).tz_localize(None)
                    if parsed_ts.tzinfo is not None
                    else parsed_ts
                )
            except Exception:
                dt = pd.Timestamp.now()
            if dt >= cutoff_dt:
                articles.append({"dt": dt, "title": title, "source": "google"})
    except Exception:
        return []
    return articles


def evaluate_news_and_theme(
    code: str,
    stock_name: str,
    code_to_themes: dict[str, list[dict]],
    days: int = 14,
    offline: bool = False,
) -> NewsThemeResult:
    """주도 테마 점수(0~8) + 최근 14일 경제뉴스 점수(0~7) + 악재 안전장치 평가."""
    themes = code_to_themes.get(str(code).zfill(6), [])
    if not themes:
        theme_score = 0
        main_themes_str = "없음"
    else:
        best_pct = themes[0]["top_pct"]
        if best_pct <= 10.0:
            theme_score = 8
        elif best_pct <= 25.0:
            theme_score = 6
        elif best_pct <= 50.0:
            theme_score = 4
        else:
            theme_score = 2
        top_disp = [f"{t['theme_name']}(상위{int(round(t['top_pct']))}%)" for t in themes[:2]]
        main_themes_str = ", ".join(top_disp)

    if offline:
        return NewsThemeResult(
            theme_score=theme_score,
            news_score=0,
            total_score=theme_score,
            main_themes=main_themes_str,
            news_count_14d=0,
            pos_news_count=0,
            has_bad_news=False,
            bad_news_keywords=[],
            headline="오프라인 모드 (뉴스 생략)",
            warning_tag="",
        )

    cutoff_dt = pd.Timestamp.now() - timedelta(days=days)
    articles = _fetch_naver_stock_news_14d(str(code).zfill(6), cutoff_dt)
    if len(articles) < 10:
        articles.extend(_fetch_google_news_rss_14d(stock_name, cutoff_dt))

    seen: set[str] = set()
    unique_articles: list[dict] = []
    for art in sorted(articles, key=lambda x: x["dt"], reverse=True):
        norm_key = re.sub(r"[^가-힣a-zA-Z0-9]", "", art["title"])[:22]
        if not norm_key or norm_key in seen:
            continue
        seen.add(norm_key)
        unique_articles.append(art)

    news_count = len(unique_articles)

    name_tokens = [stock_name] if stock_name else []
    stripped = re.sub(
        r"(홀딩스|지주|코퍼레이션|제약|바이오|전자|산업)$", "", stock_name or ""
    ).strip()
    if len(stripped) >= 2 and stripped not in name_tokens:
        name_tokens.append(stripped)

    def _mentions_stock(title: str) -> bool:
        return any(tok in title for tok in name_tokens)

    pos_direct: list[dict] = []
    pos_general: list[dict] = []
    direct_articles: list[dict] = []
    bad_articles: list[dict] = []
    bad_kw_hits: list[str] = []

    for art in unique_articles:
        title = art["title"]
        is_direct = _mentions_stock(title)
        if is_direct:
            direct_articles.append(art)
        matched_bad = [kw for kw in NEGATIVE_NEWS_KEYWORDS if kw in title]
        if matched_bad and is_direct:
            bad_articles.append(art)
            for kw in matched_bad:
                if kw not in bad_kw_hits:
                    bad_kw_hits.append(kw)
        elif any(kw in title for kw in POSITIVE_NEWS_KEYWORDS):
            if is_direct:
                pos_direct.append(art)
            else:
                pos_general.append(art)

    has_bad = len(bad_articles) > 0
    pos_count = len(pos_direct) + len(pos_general)

    if has_bad:
        news_score = 0
        warning_tag = f"[악재주의:{','.join(bad_kw_hits[:2])}]"
        rep_headline = bad_articles[0]["title"]
    else:
        warning_tag = ""
        if news_count >= 15:
            freq_pts = 4
        elif news_count >= 8:
            freq_pts = 3
        elif news_count >= 3:
            freq_pts = 2
        elif news_count >= 1:
            freq_pts = 1
        else:
            freq_pts = 0

        if pos_count >= 4:
            pos_pts = 3
        elif pos_count >= 2:
            pos_pts = 2
        elif pos_count >= 1:
            pos_pts = 1
        else:
            pos_pts = 0

        news_score = min(freq_pts + pos_pts, 7)
        if pos_direct:
            rep_headline = pos_direct[0]["title"]
        elif direct_articles:
            rep_headline = direct_articles[0]["title"]
        elif pos_general:
            rep_headline = pos_general[0]["title"]
        elif unique_articles:
            rep_headline = unique_articles[0]["title"]
        else:
            rep_headline = "최근 14일 주요 기사 없음"

    if len(rep_headline) > 42:
        rep_headline = rep_headline[:41].rstrip() + "…"

    total_nt = min(theme_score + news_score, 15)

    return NewsThemeResult(
        theme_score=theme_score,
        news_score=news_score,
        total_score=total_nt,
        main_themes=main_themes_str,
        news_count_14d=news_count,
        pos_news_count=pos_count,
        has_bad_news=has_bad,
        bad_news_keywords=bad_kw_hits,
        headline=rep_headline,
        warning_tag=warning_tag,
    )


# =============================================================================
# 5. 섹션 1 실시간 스크리닝 통합 실행
# =============================================================================
def format_ma_alignment(sma120: float, ema224: float) -> str:
    if np.isnan(ema224):
        return "224미산출(120유효)" if not np.isnan(sma120) else "이평미산출"
    if np.isnan(sma120):
        return "120미산출"
    if sma120 >= ema224:
        return "정배열(120≥224)"
    return "역배열(120<224)"


def load_cached_prescreen_s1_codes(
    last_completed_friday: pd.Timestamp,
    cache_meta: dict | None,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
) -> set[str] | None:
    """Parquet 메타 지문(file_size/num_rows)이 일치하는 당주 섹션1 사전후보 캐시가 있으면 코드 집합 반환."""
    if not cache_meta:
        return None
    fri_str = last_completed_friday.strftime("%Y-%m-%d")
    cache_path = cache_dir / "meta" / f"prescreen_s1_{fri_str}_p{config.period}_r{config.r}.json"
    if not cache_path.exists():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            isinstance(raw, dict)
            and raw.get("friday") == fri_str
            and int(raw.get("num_rows", -1)) == int(cache_meta.get("num_rows", -2))
            and int(raw.get("file_size", -1)) == int(cache_meta.get("file_size", -2))
            and isinstance(raw.get("codes"), list)
        ):
            return {str(c).zfill(6) for c in raw["codes"]}
    except Exception:
        return None
    return None


def prescreen_t2_t1_candidates(
    weekly_map: dict[str, pd.DataFrame],
    valid_codes: set[str],
    last_completed_friday: pd.Timestamp,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path | None = None,
    cache_meta: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """직전 확정 주봉(t-3, t-2, t-1) 기준으로 2봉전 돌파 + 1봉전 유지 사전 후보 고속 선별."""
    candidates: dict[str, pd.DataFrame] = {}
    cache_path: Path | None = None
    fri_str = last_completed_friday.strftime("%Y-%m-%d")
    if cache_dir is not None:
        meta_dir = cache_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        cache_path = meta_dir / f"prescreen_s1_{fri_str}_p{config.period}_r{config.r}.json"
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                meta_match = (
                    cache_meta is not None
                    and int(raw.get("num_rows", -1)) == int(cache_meta.get("num_rows", -2))
                    and int(raw.get("file_size", -1)) == int(cache_meta.get("file_size", -2))
                )
                size_match = int(raw.get("map_size", -1)) == len(weekly_map)
                if (
                    isinstance(raw, dict)
                    and raw.get("friday") == fri_str
                    and (meta_match or size_match)
                    and isinstance(raw.get("codes"), list)
                ):
                    for code in raw["codes"]:
                        if code in valid_codes:
                            g = weekly_map.get(code)
                            if g is not None and not g.empty:
                                candidates[code] = g[g.index <= last_completed_friday]
                    return candidates
            except Exception:
                pass

    all_matched: list[str] = []
    for code, g in weekly_map.items():
        if g is None or g.empty:
            continue
        g_comp = g[g.index <= last_completed_friday]
        if len(g_comp) < config.period + 5:
            continue
        if (last_completed_friday - g_comp.index[-1]).days > 10:
            continue
        bt = _compute_kiwoom_box_top_array(
            g_comp["high"].to_numpy(dtype=float), period=config.period, r=config.r
        )
        c = g_comp["close"].to_numpy(dtype=float)
        if np.isnan(bt[-1]) or np.isnan(bt[-2]) or np.isnan(bt[-3]):
            continue
        if (c[-3] <= bt[-3]) and (c[-2] > bt[-2]) and (c[-1] > bt[-1]):
            all_matched.append(code)
            if code in valid_codes:
                candidates[code] = g_comp

    if cache_path is not None:
        try:
            payload = {
                "friday": fri_str,
                "map_size": len(weekly_map),
                "codes": sorted(all_matched),
            }
            if cache_meta is not None:
                payload["num_rows"] = int(cache_meta.get("num_rows", 0))
                payload["file_size"] = int(cache_meta.get("file_size", 0))
            cache_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
    return candidates


def run_section1_scan(
    *,
    weekly_all: pd.DataFrame | None = None,
    weekly_map: dict[str, pd.DataFrame],
    universe_df: pd.DataFrame,
    regime: dict[str, dict],
    now_dt: pd.Timestamp,
    ignore_regime: bool = False,
    dry_run: bool = False,
    offline: bool = False,
    min_soft_score: int | None = None,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    cache_meta: dict | None = None,
    weekly_cache_path: Path | None = None,
    full_universe_loaded: bool = False,
) -> dict:
    """
    섹션 1 (1차 주봉 박스상단 돌파) 실시간 스캔 실행:
      - 반환: buy_df(매수 포착), watch_df(55k~69.9k 예상 후보), ref_df(국면 보류/참고),
              excluded_live(실시간 2차 제외 목록), cand_count, price_col
      - 뉴스·공시·PNG 차트 렌더링은 최종 통과 종목(BUY/VOL_WATCH/HOLD_REF)에만 실행
    """
    today_date = now_dt.normalize()
    this_week_monday = today_date - timedelta(days=today_date.weekday())
    this_week_friday = this_week_monday + timedelta(days=4)
    last_completed_friday = this_week_friday - timedelta(days=7)
    time_hhmm = now_dt.strftime("%H:%M")
    price_col = f"현재가({time_hhmm})"
    req_score = config.min_soft_score if min_soft_score is None else min_soft_score

    valid_codes = set(universe_df["code"].astype(str).str.zfill(6).tolist())
    name_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["name"]))
    market_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["market"]))

    # 오프라인 모드에서는 캐시의 마지막 주봉을 기준주로 삼음
    if offline:
        if cache_meta and cache_meta.get("max_date") is not None:
            max_dt = pd.Timestamp(cache_meta["max_date"])
        elif weekly_all is not None and not weekly_all.empty:
            max_dt = pd.Timestamp(weekly_all["date"].max())
        elif weekly_map:
            max_dt = max(pd.Timestamp(df.index.max()) for df in weekly_map.values() if not df.empty)
        else:
            max_dt = last_completed_friday
        eval_last_completed = max_dt - timedelta(days=7)
    else:
        eval_last_completed = last_completed_friday

    prescreened = prescreen_t2_t1_candidates(
        weekly_map=weekly_map,
        valid_codes=valid_codes,
        last_completed_friday=eval_last_completed,
        config=config,
        cache_dir=cache_dir,
        cache_meta=cache_meta,
    )
    cand_codes = list(prescreened.keys())
    print(
        f"[섹션 1 스캔] 2봉전 돌파 + 1봉전 유지 사전 후보: {len(cand_codes)}종목 -> "
        f"잠정 주봉 합성 및 뉴스·테마 분석 중...",
        flush=True,
    )

    live_quotes = (
        {} if (offline or not cand_codes) else fetch_realtime_stock_quotes_batch(cand_codes, batch_size=40)
    )
    # 당일 주도테마 메타 JSON을 하루 1회만 조회·캐싱 (당일 재실행 시 네트워크 0회 즉시 재사용)
    if not offline:
        fetch_naver_theme_list(cache_dir=cache_dir, use_cache=True)

    # 당일 실시간 시세 기준 가격범위(2,500~300,000) 또는 최소 거래량(55,000주) 미달 종목은
    # 불필요한 일봉 FDR 호출을 사전 생략 (dry_run=False일 때 100% 수학적 동치)
    active_cand_codes: list[str] = []
    for c_code in cand_codes:
        if offline or dry_run:
            active_cand_codes.append(c_code)
            continue
        q = live_quotes.get(c_code)
        if q is not None and not q.get("is_halted", False):
            q_px = float(q.get("close", np.nan))
            q_vol = float(q.get("volume", np.nan))
            q_status = str(q.get("market_status", "")).upper()
            if q_status != "PREOPEN" and not np.isnan(q_px) and not np.isnan(q_vol):
                if not (config.min_price <= q_px <= config.max_price):
                    continue
                if q_vol < config.candidate_min_daily_vol:
                    continue
        active_cand_codes.append(c_code)

    io_workers = min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers)))

    def _eval_signal(code: str) -> dict | None:
        """1단계: 잠정 주봉 합성 + 기술적 필터 통과 여부 판정 (뉴스/공시/차트 호출 없음)."""
        hist_w = prescreened[code]
        quote = live_quotes.get(code)
        if offline:
            full_w = weekly_map.get(code)
            if full_w is None or full_w.empty or len(full_w) <= len(hist_w):
                return None
            combined = full_w.sort_index()
        else:
            prov_w = synthesize_provisional_weekly_bar(
                code=code,
                this_week_monday=this_week_monday,
                this_week_friday=this_week_friday,
                today_date=today_date,
                live_quote=quote,
            )
            if prov_w is None or prov_w.empty:
                return None
            combined = pd.concat([hist_w, prov_w])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()

        sdf = generate_weekly_signals(combined, config=config, min_soft_score=req_score)
        row = sdf.iloc[-1]

        if not bool(row["raw_signal"]):
            return None

        cur_price = float(row["close"])
        fri_vol = float(row["fri_volume"])
        box_top = float(row["box_top"])
        soft_score = int(row["soft_score"])
        hard_ok = bool(row["hard_filters_ok"])

        price_ok = config.min_price <= cur_price <= config.max_price
        if not dry_run and not (price_ok and hard_ok):
            return None

        mkt = market_map.get(code, "KOSPI")
        stock_name = name_map.get(code, quote.get("name", "") if quote else "")
        regime_ok = (
            True
            if (ignore_regime or not config.use_market_regime)
            else bool(regime.get(mkt, {}).get("is_bull", True))
        )

        if (
            regime_ok
            and price_ok
            and hard_ok
            and soft_score >= req_score
            and fri_vol >= config.min_daily_vol
        ):
            bucket = "BUY"
        elif (
            regime_ok
            and price_ok
            and hard_ok
            and soft_score >= req_score
            and (config.candidate_min_daily_vol <= fri_vol < config.min_daily_vol)
        ):
            bucket = "VOL_WATCH"
        elif (price_ok and hard_ok and fri_vol >= config.candidate_min_daily_vol) or dry_run:
            bucket = "HOLD_REF"
        else:
            return None

        return {
            "code": code,
            "stock_name": stock_name,
            "mkt": mkt,
            "quote": quote,
            "sdf": sdf,
            "row": row,
            "bucket": bucket,
            "cur_price": cur_price,
            "fri_vol": fri_vol,
            "box_top": box_top,
            "soft_score": soft_score,
            "hard_ok": hard_ok,
            "price_ok": price_ok,
            "regime_ok": regime_ok,
        }

    stage1_passed: list[dict] = []
    if active_cand_codes:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            futs = [pool.submit(_eval_signal, c) for c in active_cand_codes]
            for fut in as_completed(futs):
                st1 = fut.result()
                if st1 is not None:
                    stage1_passed.append(st1)

    # 최종 통과 후보가 1종목 이상 있을 때만 주도테마 랭킹·공시·뉴스·PNG 차트 실행
    code_to_themes: dict[str, list[dict]] = {}
    if stage1_passed and not offline:
        code_to_themes = build_leading_theme_lookup(
            weekly_all=weekly_all,
            cache_dir=cache_dir,
            weekly_map=weekly_map,
            weekly_cache_path=weekly_cache_path,
            full_universe_loaded=full_universe_loaded,
        )

    def _enrich_passed(st1: dict) -> dict:
        """2단계: 최종 통과 종목 한정 실시간 공시 제외 검증 + 뉴스·테마 평가 + PNG 차트 렌더링."""
        code = st1["code"]
        stock_name = st1["stock_name"]
        mkt = st1["mkt"]
        quote = st1["quote"]
        sdf = st1["sdf"]
        row = st1["row"]
        bucket = st1["bucket"]
        cur_price = st1["cur_price"]
        fri_vol = st1["fri_vol"]
        box_top = st1["box_top"]
        soft_score = st1["soft_score"]
        hard_ok = st1["hard_ok"]
        price_ok = st1["price_ok"]
        regime_ok = st1["regime_ok"]

        t2_adv = float(sdf.iloc[-3]["avg_daily_vol"]) if len(sdf) >= 3 else np.nan
        ref_adv_ma20 = float(sdf.iloc[-4]["adv_ma20"]) if len(sdf) >= 4 else np.nan
        t2_vol_mult = (
            (t2_adv / ref_adv_ma20)
            if (not np.isnan(t2_adv) and not np.isnan(ref_adv_ma20) and ref_adv_ma20 > 0)
            else np.nan
        )

        if not offline:
            excl_reasons = check_candidate_realtime_exclusions(
                code=code,
                quote=quote or {},
                recent_avg_daily_vol=ref_adv_ma20,
            )
            if excl_reasons:
                return {
                    "excluded": True,
                    "code": code,
                    "name": name_map.get(code, ""),
                    "reasons": excl_reasons,
                }

        chart_res = compute_chart_confidence_from_df(sdf, pos=len(sdf) - 1, market=mkt)
        nt_res = evaluate_news_and_theme(
            code=code,
            stock_name=stock_name,
            code_to_themes=code_to_themes,
            days=14,
            offline=offline,
        )
        total_res = combine_total_confidence(chart_res, nt_res)

        today_trade_value = (
            float(quote["trade_value"])
            if (quote and not np.isnan(quote.get("trade_value", np.nan)) and quote.get("trade_value", 0) > 0)
            else cur_price * fri_vol
        )

        sl_mult = 1.0 + config.section1_stop_loss_pct  # 0.85
        stop_loss_px = max(box_top, cur_price * sl_mult)
        take_profit_px = cur_price * (1.0 + config.take_profit_pct)

        hold_reason: list[str] = []
        if not regime_ok:
            hold_reason.append(f"{mkt} 20주선 하회")
        if not price_ok:
            hold_reason.append(f"가격범위외({int(cur_price):,})")
        if not hard_ok:
            failed_h = [
                k
                for k, col in [("F1", "f1_ok"), ("F2", "f2_ok"), ("F3", "f3_ok"), ("F4", "f4_ok"), ("F5", "f5_ok")]
                if not bool(row[col])
            ]
            hold_reason.append(f"Hard미달({'/'.join(failed_h)})")
        if soft_score < req_score:
            hold_reason.append(f"점수미달({soft_score}<{req_score})")
        if fri_vol < config.min_daily_vol:
            hold_reason.append(f"거래량미달({int(fri_vol):,})")

        q_time = (
            quote.get("traded_at", "")[11:16]
            if quote and len(str(quote.get("traded_at", ""))) >= 16
            else time_hhmm
        )

        strat_lbl = (
            "1차 주봉 돌파"
            if bucket == "BUY"
            else ("1차 주봉 돌파(거래량후보)" if bucket == "VOL_WATCH" else "1차 주봉 돌파(참고/보류)")
        )
        try:
            chart_b64 = render_weekly_box_chart_b64(
                sdf,
                ticker=code,
                name=stock_name,
                market=mkt,
                grade=total_res.grade,
                score=total_res.total_score,
                strategy_label=strat_lbl,
                entry_date=sdf.index[-1],
                stop_loss_price=stop_loss_px,
                stop_loss_label="손절(-15%)",
                take_profit_price=take_profit_px,
            )
        except Exception:
            chart_b64 = ""

        return {
            "excluded": False,
            "bucket": bucket,
            "code": code,
            "name": stock_name,
            "_chart_b64": chart_b64,
            "등급": total_res.grade,
            "종합신뢰도": total_res.total_score,
            "차트점수(85)": total_res.chart_score,
            "뉴스·테마(15)": f"{total_res.news_theme_score} (테{nt_res.theme_score}+뉴{nt_res.news_score})",
            "_news_theme_num": total_res.news_theme_score,
            "소속 주요테마": nt_res.main_themes,
            "최근14일 뉴스건수": f"{nt_res.news_count_14d}건",
            "_news_cnt_num": nt_res.news_count_14d,
            "핵심 근거 / 대표 뉴스 헤드라인": total_res.summary_text,
            "참고 승률": f"{total_res.ref_win_rate:.1f}%",
            "종목명(코드)": f"{stock_name} ({code})",
            "시장": mkt,
            "Soft Score": soft_score,
            price_col: int(round(cur_price)),
            "현재가": int(round(cur_price)),
            "당일 누적거래량": int(round(fri_vol)),
            "당일 거래대금(억)": round(today_trade_value / 1e8, 1),
            "박스상단": int(round(box_top)),
            "1차 손절가": int(round(stop_loss_px)),
            "목표 익절가": int(round(take_profit_px)),
            "120/224주 배열": format_ma_alignment(float(row["sma120"]), float(row["ema224"])),
            "2봉전 거래량 배수": round(t2_vol_mult, 2) if not np.isnan(t2_vol_mult) else np.nan,
            "_t2_vol_sort": float(t2_vol_mult) if not np.isnan(t2_vol_mult) else -1.0,
            "_today_tv_sort": float(today_trade_value),
            "악재경고": nt_res.warning_tag,
            "박스괴리율(%)": round(float(row["box_gap"]) * 100.0, 2),
            "손절폭(%)": round((stop_loss_px / cur_price - 1.0) * 100.0, 2),
            "시세시각": q_time,
            "보류사유": ", ".join(hold_reason),
        }

    buy_rows: list[dict] = []
    watch_rows: list[dict] = []
    ref_rows: list[dict] = []
    excluded_live: list[dict] = []

    if stage1_passed:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            futs = [pool.submit(_enrich_passed, st1) for st1 in stage1_passed]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                if res.get("excluded"):
                    excluded_live.append(res)
                elif res["bucket"] == "BUY":
                    buy_rows.append(res)
                elif res["bucket"] == "VOL_WATCH":
                    watch_rows.append(res)
                else:
                    ref_rows.append(res)

    def _to_sorted_df(rows: list[dict]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame()
        df = (
            pd.DataFrame(rows)
            .sort_values(
                by=["종합신뢰도", "차트점수(85)", "_t2_vol_sort", "_today_tv_sort"],
                ascending=[False, False, False, False],
            )
            .reset_index(drop=True)
        )
        df.insert(0, "순위", range(1, len(df) + 1))
        return df

    return {
        "buy_df": _to_sorted_df(buy_rows),
        "watch_df": _to_sorted_df(watch_rows),
        "ref_df": _to_sorted_df(ref_rows),
        "excluded_live": excluded_live,
        "cand_count": len(cand_codes),
        "price_col": price_col,
    }
