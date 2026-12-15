"""
주봉 박스상단(weekly_box_master) 과거 백데이터 전수 분석 및 API/가상매매 최적 익절·손절 도출 모듈.

- 기존 data_cache(Parquet)만 읽기 전용 재사용 (재수집 금지, 외부 폴더 무접근)
- 경량 Parquet 병렬 로딩(max_workers <= 4)으로 메모리 보호
- 0봉 오차 · 미래참조(Look-ahead Bias) 완전 차단:
    * 신호 확정(주봉/일봉 종가) 후 익영업일 시가(Next Trading Day Open) 진입 기준
    * 트레일링 스탑은 전일까지의 확정 고점(prev_peak_high)만 참조
    * 장중 익절·손절 동시 터치 시 보수적으로 손절 우선 체결
    * 왕복 거래비용 0.30%(수수료+세금+슬리피지) 전 거래·분할청산 일괄 반영
- 산출물:
    * reports/weekly_backtest_analysis.html (순백색 #FFFFFF 대시보드)
    * config/optimal_trading_rules.json (API·가상매매 연동 설정)
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import html as html_lib
from io import BytesIO
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DATA_CACHE_DIR,
    DEFAULT_CONFIG,
    KST,
    PROJECT_ROOT,
    REPORTS_DIR,
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
    MasterConfig,
)
from data_loader import (
    PARQUET_LOAD_MAX_WORKERS,
    load_daily_signaled_cache,
    load_index_regime_cache,
    load_weekly_universe_cache,
    split_weekly_universe_to_map,
)
from engine_pullback import (
    detect_daily_pullback_bullish,
    detect_weekly_box_entries_with_regime,
    detect_weekly_pullback_bullish,
    score_pullback_dataframe,
)


FP_EPS = 1e-9
ROUND_TRIP_COST = 0.0030          # 왕복 거래비용 0.30% (수수료 + 세금 + 슬리피지)
MAX_HOLD_WEEKS = 20
MAX_HOLD_TRADING_DAYS = 100       # 20주 ≈ 100거래일
PORTFOLIO_SLOTS = 5               # MDD 산출용 현실적 포트폴리오 분산 슬롯(종목당 20%)
RECENT_YEARS = 3

OPTIMAL_RULES_JSON_PATH = PROJECT_ROOT / "config" / "optimal_trading_rules.json"
ANALYSIS_HTML_PATH = REPORTS_DIR / "weekly_backtest_analysis.html"

SECTION_ORDER: tuple[str, ...] = (
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
)

SECTION_LABELS: dict[str, str] = {
    STRATEGY_SECTION1: "섹션 1 · 1차 주봉 돌파",
    STRATEGY_SECTION2: "섹션 2 · 일봉 눌림 반등 (모드 A)",
    STRATEGY_SECTION3: "섹션 3 · 주봉 눌림 반등 (모드 B)",
}

SECTION_SHORT_LABELS: dict[str, str] = {
    STRATEGY_SECTION1: "섹션1 주봉돌파",
    STRATEGY_SECTION2: "섹션2 일봉눌림",
    STRATEGY_SECTION3: "섹션3 주봉눌림",
}


# =============================================================================
# 1. 청산 규칙 명세 & 전략 그리드 정의
# =============================================================================
@dataclass(frozen=True)
class ExitRuleSpec:
    rule_id: str
    category: str                      # BASELINE / A_FIXED / B_STRUCTURE / C_PARTIAL_TRAIL / D_TIME_STOP
    label: str
    stop_loss_type: str                # fixed_pct / daily_up_close / weekly_up_close / max_up_or_fixed_daily / max_up_or_fixed_weekly
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    partial_tp_pct: float | None = None
    partial_tp_ratio: float = 0.0
    trailing_stop_pct: float | None = None
    post_partial_up_exit: str | None = None  # None / daily_up_close / weekly_up_close
    move_sl_to_breakeven: bool = False
    time_stop_weeks: int | None = None
    time_stop_min_ret_pct: float = 0.0
    max_hold_days: int = MAX_HOLD_TRADING_DAYS


def build_exit_rule_grid(section: str) -> list[ExitRuleSpec]:
    """요청된 A/B/C/D 청산 규칙 조합 + 기존 Baseline 규칙 그리드 생성."""
    rules: list[ExitRuleSpec] = []

    # 0. 기존 엔진 기본 규칙 (Baseline 비교 기준선)
    if section == STRATEGY_SECTION1:
        rules.append(
            ExitRuleSpec(
                rule_id="BASE_S1_CURRENT",
                category="BASELINE",
                label="[기존 기준] 익절 +40% / 손절 max(주봉UP, -15%)",
                stop_loss_type="max_up_or_fixed_weekly",
                stop_loss_pct=-0.15,
                take_profit_pct=0.40,
            )
        )
    elif section == STRATEGY_SECTION2:
        rules.append(
            ExitRuleSpec(
                rule_id="BASE_S2_CURRENT",
                category="BASELINE",
                label="[기존 기준] 익절 +40% / 손절 max(일봉UP, -10%)",
                stop_loss_type="max_up_or_fixed_daily",
                stop_loss_pct=-0.10,
                take_profit_pct=0.40,
            )
        )
    else:
        rules.append(
            ExitRuleSpec(
                rule_id="BASE_S3_CURRENT",
                category="BASELINE",
                label="[기존 기준] 익절 +40% / 손절 주봉UP 이탈 단독",
                stop_loss_type="weekly_up_close",
                stop_loss_pct=None,
                take_profit_pct=0.40,
            )
        )

    # (A) 고정 익절 (+10%, +15%, +20%, +30%, +40%) x 고정 손절 (-5%, -7%, -10%)
    for tp in (0.10, 0.15, 0.20, 0.30, 0.40):
        for sl in (-0.05, -0.07, -0.10):
            tp_i = int(round(tp * 100))
            sl_i = int(round(abs(sl) * 100))
            rules.append(
                ExitRuleSpec(
                    rule_id=f"A_TP{tp_i}_SL{sl_i}",
                    category="A_FIXED",
                    label=f"[A 고정] 익절 +{tp_i}% / 손절 -{sl_i}%",
                    stop_loss_type="fixed_pct",
                    stop_loss_pct=sl,
                    take_profit_pct=tp,
                )
            )

    # (B) 차트 구조 손절: 주봉 종가 UP 이탈 vs 일봉 종가 UP 이탈
    for sl_type, sl_tag in (
        ("weekly_up_close", "주봉UP 이탈"),
        ("daily_up_close", "일봉UP 이탈"),
    ):
        short_tag = "WUP" if sl_type == "weekly_up_close" else "DUP"
        for tp in (0.20, 0.30, 0.40, None):
            tp_lbl = f"+{int(round(tp * 100))}%" if tp is not None else "20주보유"
            tp_key = f"TP{int(round(tp * 100))}" if tp is not None else "HOLD20W"
            rules.append(
                ExitRuleSpec(
                    rule_id=f"B_{short_tag}_{tp_key}",
                    category="B_STRUCTURE",
                    label=f"[B 구조] {sl_tag} 손절 / 익절 {tp_lbl}",
                    stop_loss_type=sl_type,
                    stop_loss_pct=None,
                    take_profit_pct=tp,
                )
            )

    # (C) 분할 익절(1차 +10% 또는 +15% 50%) + 잔여 트레일링(-7%/-10%) 또는 UP 이탈
    init_sl_options = [
        ("fixed_pct", -0.07, "초기SL -7%", "SL7"),
        ("fixed_pct", -0.10, "초기SL -10%", "SL10"),
        ("daily_up_close", None, "초기SL 일봉UP", "DUP"),
        ("weekly_up_close", None, "초기SL 주봉UP", "WUP"),
        ("max_up_or_fixed_daily", -0.10, "초기SL max(일봉UP,-10%)", "MDU10"),
        ("max_up_or_fixed_weekly", -0.10, "초기SL max(주봉UP,-10%)", "MWU10"),
    ]
    for p_tp in (0.10, 0.15):
        ptp_i = int(round(p_tp * 100))
        for sl_type, sl_pct, sl_lbl, sl_key in init_sl_options:
            # C-1: 잔여 고점 대비 -7% / -10% 트레일링 스탑
            for tr in (-0.07, -0.10):
                tr_i = int(round(abs(tr) * 100))
                rules.append(
                    ExitRuleSpec(
                        rule_id=f"C_P{ptp_i}_{sl_key}_TR{tr_i}",
                        category="C_PARTIAL_TRAIL",
                        label=f"[C 분할+트레일] +{ptp_i}% 50%익절 / {sl_lbl} / 잔여 고점-{tr_i}%",
                        stop_loss_type=sl_type,
                        stop_loss_pct=sl_pct,
                        partial_tp_pct=p_tp,
                        partial_tp_ratio=0.50,
                        trailing_stop_pct=tr,
                        post_partial_up_exit=None,
                    )
                )
                # 본전보호(BE) 병행 버전 (핵심 초기SL만)
                if sl_key in ("SL10", "DUP", "WUP"):
                    rules.append(
                        ExitRuleSpec(
                            rule_id=f"C_P{ptp_i}_{sl_key}_TR{tr_i}_BE",
                            category="C_PARTIAL_TRAIL",
                            label=f"[C 분할+트레일+본전] +{ptp_i}% 50%익절 / {sl_lbl} / 잔여 max(본전,고점-{tr_i}%)",
                            stop_loss_type=sl_type,
                            stop_loss_pct=sl_pct,
                            partial_tp_pct=p_tp,
                            partial_tp_ratio=0.50,
                            trailing_stop_pct=tr,
                            post_partial_up_exit=None,
                            move_sl_to_breakeven=True,
                        )
                    )

            # C-2: 잔여 UP 이탈 단독 청산 (주봉UP / 일봉UP)
            if sl_key in ("SL10", "DUP", "WUP", "MDU10", "MWU10"):
                post_up = "daily_up_close" if "D" in sl_key else "weekly_up_close"
                post_lbl = "일봉UP 이탈" if post_up == "daily_up_close" else "주봉UP 이탈"
                rules.append(
                    ExitRuleSpec(
                        rule_id=f"C_P{ptp_i}_{sl_key}_UPEXIT",
                        category="C_PARTIAL_TRAIL",
                        label=f"[C 분할+UP] +{ptp_i}% 50%익절 / {sl_lbl} / 잔여 {post_lbl}",
                        stop_loss_type=sl_type,
                        stop_loss_pct=sl_pct,
                        partial_tp_pct=p_tp,
                        partial_tp_ratio=0.50,
                        trailing_stop_pct=None,
                        post_partial_up_exit=post_up,
                    )
                )
                # C-3: 잔여 트레일링(-10%) + UP 이탈 복합
                rules.append(
                    ExitRuleSpec(
                        rule_id=f"C_P{ptp_i}_{sl_key}_TR10_UP",
                        category="C_PARTIAL_TRAIL",
                        label=f"[C 분할+복합] +{ptp_i}% 50%익절 / {sl_lbl} / 잔여 고점-10%·{post_lbl}",
                        stop_loss_type=sl_type,
                        stop_loss_pct=sl_pct,
                        partial_tp_pct=p_tp,
                        partial_tp_ratio=0.50,
                        trailing_stop_pct=-0.10,
                        post_partial_up_exit=post_up,
                    )
                )

    # (D) 시간 손절 병행 비교 (8주 / 12주 경과 후 수익 미달 < +3% 또는 <= 0% 시 청산)
    d_base_templates = [
        ("A_TP20_SL10", "fixed_pct", -0.10, 0.20, None, 0.0, None, None, False, "고정+20%/-10%"),
        ("A_TP30_SL10", "fixed_pct", -0.10, 0.30, None, 0.0, None, None, False, "고정+30%/-10%"),
        ("B_WUP_TP40", "weekly_up_close", None, 0.40, None, 0.0, None, None, False, "주봉UP/+40%"),
        ("B_DUP_TP30", "daily_up_close", None, 0.30, None, 0.0, None, None, False, "일봉UP/+30%"),
        ("C_P15_SL10_TR10", "fixed_pct", -0.10, None, 0.15, 0.50, -0.10, None, False, "분할+15%/SL-10%/TR-10%"),
        ("C_P15_WUP_TR10", "weekly_up_close", None, None, 0.15, 0.50, -0.10, None, False, "분할+15%/주봉UP/TR-10%"),
        ("C_P15_DUP_TR10", "daily_up_close", None, None, 0.15, 0.50, -0.10, None, False, "분할+15%/일봉UP/TR-10%"),
        ("C_P15_SL10_TR10_BE", "fixed_pct", -0.10, None, 0.15, 0.50, -0.10, None, True, "분할+15%/SL-10%/TR-10%+본전"),
        ("C_P15_WUP_UPEXIT", "weekly_up_close", None, None, 0.15, 0.50, None, "weekly_up_close", False, "분할+15%/주봉UP유지"),
        ("C_P10_WUP_TR10", "weekly_up_close", None, None, 0.10, 0.50, -0.10, None, False, "분할+10%/주봉UP/TR-10%"),
    ]
    for base_id, sl_t, sl_p, tp_p, ptp, pratio, tr, pup, be, b_lbl in d_base_templates:
        for ts_w in (8, 12):
            for min_ret, ret_tag in ((0.0, "0"), (0.03, "3")):
                rules.append(
                    ExitRuleSpec(
                        rule_id=f"D_{base_id}_TS{ts_w}W_R{ret_tag}",
                        category="D_TIME_STOP",
                        label=f"[D 시간손절 {ts_w}주<{ret_tag}%] {b_lbl}",
                        stop_loss_type=sl_t,
                        stop_loss_pct=sl_p,
                        take_profit_pct=tp_p,
                        partial_tp_pct=ptp,
                        partial_tp_ratio=pratio,
                        trailing_stop_pct=tr,
                        post_partial_up_exit=pup,
                        move_sl_to_breakeven=be,
                        time_stop_weeks=ts_w,
                        time_stop_min_ret_pct=min_ret,
                    )
                )

    return rules


# =============================================================================
# 2. 일봉 경로 전처리 및 미래참조 없는 트레이드 시뮬레이터
# =============================================================================
def precompute_week_end_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """각 거래일이 해당 ISO 주차(연도, 주차)의 마지막 거래일인지 여부 (휴장일 포함 정확 판별)."""
    n = len(dates)
    if n == 0:
        return np.zeros(0, dtype=bool)
    iso = dates.isocalendar()
    yw = iso["year"].to_numpy(dtype=np.int64) * 100 + iso["week"].to_numpy(dtype=np.int64)
    mask = np.ones(n, dtype=bool)
    if n > 1:
        mask[:-1] = yw[:-1] != yw[1:]
    return mask


def prepare_daily_arrays(daily_df: pd.DataFrame) -> dict[str, Any]:
    """일봉 DataFrame을 고속 NumPy 배열 딕셔너리로 변환."""
    df = daily_df.sort_index()
    dates = pd.DatetimeIndex(df.index)
    return {
        "dates": dates,
        "dates_i8": dates.asi8,
        "open": df["open"].to_numpy(dtype=float),
        "high": df["high"].to_numpy(dtype=float),
        "low": df["low"].to_numpy(dtype=float),
        "close": df["close"].to_numpy(dtype=float),
        "volume": df["volume"].to_numpy(dtype=float),
        "is_week_end": precompute_week_end_mask(dates),
    }


def compute_forward_path_metrics(
    daily_arr: dict[str, Any],
    signal_date: pd.Timestamp,
    signal_close: float,
    box_top: float,
    max_hold_days: int = MAX_HOLD_TRADING_DAYS,
) -> dict[str, Any] | None:
    """
    신호 확정일(signal_date) 익영업일 시가(Next Trading Day Open) 진입 기준,
    최대 보유 20주(100거래일) 동안의 MFE/MAE/구간수익률/UP이탈일 산출 (0봉 오차, 미래참조 없음).
    """
    dates = daily_arr["dates"]
    sig_ts = pd.Timestamp(signal_date).normalize()
    start_idx = int(dates.searchsorted(sig_ts, side="right"))
    if start_idx >= len(dates):
        return None

    end_idx = min(start_idx + max_hold_days, len(dates))
    opens = daily_arr["open"][start_idx:end_idx]
    highs = daily_arr["high"][start_idx:end_idx]
    lows = daily_arr["low"][start_idx:end_idx]
    closes = daily_arr["close"][start_idx:end_idx]
    wk_ends = daily_arr["is_week_end"][start_idx:end_idx]
    fwd_dates = dates[start_idx:end_idx]

    if len(opens) == 0:
        return None

    entry_price = float(opens[0])
    if np.isnan(entry_price) or entry_price <= 0:
        entry_price = float(closes[0])
    if np.isnan(entry_price) or entry_price <= 0:
        return None

    entry_date = pd.Timestamp(fwd_dates[0])
    n_days = len(closes)

    # MFE / MAE (진입 시가 대비)
    high_rets = (highs / entry_price - 1.0) * 100.0
    low_rets = (lows / entry_price - 1.0) * 100.0
    close_rets = (closes / entry_price - 1.0) * 100.0

    mfe_pos = int(np.nanargmax(high_rets))
    mae_pos = int(np.nanargmin(low_rets))
    mfe_pct = float(high_rets[mfe_pos])
    mae_pct = float(low_rets[mae_pos])
    mfe_days = mfe_pos + 1
    mae_days = mae_pos + 1
    mfe_weeks = round(mfe_days / 5.0, 1)
    mae_weeks = round(mae_days / 5.0, 1)

    # MFE 도달 전까지 겪은 최대 역행(흔들기 폭)
    mae_before_mfe_pct = float(np.nanmin(low_rets[: mfe_pos + 1]))

    # 고정 기간 종가 수익률
    def _ret_at(day_n: int) -> float:
        idx = min(day_n, n_days) - 1
        return float(close_rets[idx]) if idx >= 0 else np.nan

    ret_4w = _ret_at(20)
    ret_8w = _ret_at(40)
    ret_12w = _ret_at(60)
    ret_20w = _ret_at(max_hold_days)

    # 일봉/주봉 종가 박스상단(UP) 이탈일 탐색
    daily_up_broken_idx = np.flatnonzero(closes < box_top * (1.0 - FP_EPS))
    daily_up_broken_day = int(daily_up_broken_idx[0] + 1) if len(daily_up_broken_idx) > 0 else np.nan

    weekly_up_broken_idx = np.flatnonzero(wk_ends & (closes < box_top * (1.0 - FP_EPS)))
    weekly_up_broken_day = int(weekly_up_broken_idx[0] + 1) if len(weekly_up_broken_idx) > 0 else np.nan

    # 경로 기반 객관적 성공/실패 판정:
    #   성공(True): 주봉 UP 이탈 또는 -10% 급락 전에 MFE +15% 이상 선도달
    #   실패(False): +15% 도달 전에 주봉 UP 또는 -10% 손절선에 먼저 닿거나, 20주 내 +15% 미달
    tp15_hits = np.flatnonzero(highs >= entry_price * (1.15 - FP_EPS))
    sl10_hits = np.flatnonzero(lows <= entry_price * (0.90 + FP_EPS))
    first_tp15 = int(tp15_hits[0]) if len(tp15_hits) > 0 else 10**9
    first_sl10 = int(sl10_hits[0]) if len(sl10_hits) > 0 else 10**9
    first_wup = int(weekly_up_broken_idx[0]) if len(weekly_up_broken_idx) > 0 else 10**9
    first_fail_bar = min(first_sl10, first_wup)

    # 같은 날 동시 도달 시 보수적으로 실패(손절 우선) 처리
    path_success = bool(first_tp15 < first_fail_bar)

    overnight_gap_pct = (
        ((entry_price - signal_close) / signal_close) * 100.0
        if (not np.isnan(signal_close) and signal_close > 0)
        else 0.0
    )

    return {
        "entry_date": entry_date,
        "entry_price": entry_price,
        "overnight_gap_pct": overnight_gap_pct,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "hold_days_avail": n_days,
        "mfe_pct": mfe_pct,
        "mfe_days": mfe_days,
        "mfe_weeks": mfe_weeks,
        "mae_pct": mae_pct,
        "mae_days": mae_days,
        "mae_weeks": mae_weeks,
        "mae_before_mfe_pct": mae_before_mfe_pct,
        "ret_4w_pct": ret_4w,
        "ret_8w_pct": ret_8w,
        "ret_12w_pct": ret_12w,
        "ret_20w_pct": ret_20w,
        "daily_up_broken_day": daily_up_broken_day,
        "weekly_up_broken_day": weekly_up_broken_day,
        "is_success": path_success,
    }


def simulate_trade_exit(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    is_week_end: np.ndarray,
    *,
    entry_price: float,
    box_top: float,
    rule: ExitRuleSpec,
    round_trip_cost: float = ROUND_TRIP_COST,
) -> dict[str, Any]:
    """
    단일 트레이드 일봉 경로 시뮬레이션 (미래참조 0, 보수적 체결, 왕복비용 0.30% 반영).
    - opens[0] == entry_price (익영업일 시가 진입)
    - 트레일링 스탑은 전일까지 확정된 peak_high 기준(인과성 100%)
    - 동일 봉 내 TP·SL 동시 도달 시 보수적으로 SL 우선 체결
    """
    n = min(len(closes), rule.max_hold_days)
    if n <= 0 or entry_price <= 0:
        return {
            "net_ret_pct": -round_trip_cost * 100.0,
            "gross_ret_pct": 0.0,
            "hold_days": 0,
            "hold_weeks": 0.0,
            "exit_reason": "NO_DATA",
            "partial_triggered": False,
        }

    rem_w = 1.0
    net_sum = 0.0
    gross_sum = 0.0
    partial_done = False
    peak_high = float(entry_price)
    exit_day = n
    exit_reason = "MAX_HOLD_20W"

    tp_full_px = (
        entry_price * (1.0 + rule.take_profit_pct) if rule.take_profit_pct is not None else None
    )
    tp1_px = (
        entry_price * (1.0 + rule.partial_tp_pct)
        if (rule.partial_tp_pct is not None and rule.partial_tp_ratio > 0)
        else None
    )
    fixed_sl_px = (
        entry_price * (1.0 + rule.stop_loss_pct) if rule.stop_loss_pct is not None else None
    )

    def _sell(weight: float, px: float) -> None:
        nonlocal rem_w, net_sum, gross_sum
        w = min(weight, rem_w)
        if w <= 0:
            return
        g_ret = (px / entry_price) - 1.0
        gross_sum += w * g_ret
        net_sum += w * (g_ret - round_trip_cost)
        rem_w = max(0.0, rem_w - w)

    for i in range(n):
        o = float(opens[i])
        h = float(highs[i])
        l = float(lows[i])
        c = float(closes[i])
        wk_end = bool(is_week_end[i])
        day_num = i + 1

        if np.isnan(c) or c <= 0:
            continue
        if np.isnan(o) or o <= 0:
            o = c
        if np.isnan(h) or h <= 0:
            h = max(o, c)
        if np.isnan(l) or l <= 0:
            l = min(o, c)

        # 1. 당일 개장 시점 기준 유효 장중 손절가 (전일까지의 peak_high만 사용 -> 미래참조 차단)
        active_intraday_sl: float | None = None
        if not partial_done:
            if rule.stop_loss_type in (
                "fixed_pct",
                "max_up_or_fixed_daily",
                "max_up_or_fixed_weekly",
            ):
                active_intraday_sl = fixed_sl_px
        else:
            cands: list[float] = []
            if rule.trailing_stop_pct is not None:
                cands.append(peak_high * (1.0 + rule.trailing_stop_pct))
            if rule.move_sl_to_breakeven:
                cands.append(entry_price)
            if (
                not cands
                and rule.post_partial_up_exit is None
                and rule.stop_loss_type
                in ("fixed_pct", "max_up_or_fixed_daily", "max_up_or_fixed_weekly")
                and fixed_sl_px is not None
            ):
                cands.append(fixed_sl_px)
            if cands:
                active_intraday_sl = max(cands)

        # 2. 시가 갭 체결 판정 (진입일 i==0은 시가가 곧 매수가이므로 제외)
        if i >= 1:
            if active_intraday_sl is not None and o <= active_intraday_sl * (1.0 + FP_EPS):
                _sell(rem_w, o)
                exit_day = day_num
                exit_reason = "TRAIL_SL_GAP" if partial_done else "FIXED_SL_GAP"
                break

            if not partial_done and tp1_px is not None and o >= tp1_px * (1.0 - FP_EPS):
                _sell(rule.partial_tp_ratio, o)
                partial_done = True
                peak_high = max(peak_high, o)
                if rem_w <= FP_EPS:
                    exit_day = day_num
                    exit_reason = "PARTIAL_TP_FULL"
                    break

            if tp_full_px is not None and o >= tp_full_px * (1.0 - FP_EPS) and rem_w > FP_EPS:
                _sell(rem_w, o)
                exit_day = day_num
                exit_reason = "TAKE_PROFIT_GAP"
                break

        # 3. 장중 저가/고가 체결 판정 (동시 도달 시 손절 우선 — 보수적 체결)
        sl_hit = active_intraday_sl is not None and l <= active_intraday_sl * (1.0 + FP_EPS)
        tp1_hit = (not partial_done) and (tp1_px is not None) and (h >= tp1_px * (1.0 - FP_EPS))
        tp_full_hit = (tp_full_px is not None) and (h >= tp_full_px * (1.0 - FP_EPS))

        if sl_hit:
            _sell(rem_w, active_intraday_sl)  # type: ignore[arg-type]
            exit_day = day_num
            exit_reason = "TRAIL_SL" if partial_done else "FIXED_SL"
            break

        if tp1_hit:
            _sell(rule.partial_tp_ratio, tp1_px)  # type: ignore[arg-type]
            partial_done = True
            peak_high = max(peak_high, tp1_px)  # type: ignore[arg-type]
            if rem_w <= FP_EPS:
                exit_day = day_num
                exit_reason = "PARTIAL_TP_FULL"
                break

        if tp_full_hit and rem_w > FP_EPS:
            _sell(rem_w, tp_full_px)  # type: ignore[arg-type]
            exit_day = day_num
            exit_reason = "TAKE_PROFIT"
            break

        # 4. 종가 기준 차트 구조 손절 (박스상단선 UP 하향 이탈)
        if rem_w > FP_EPS:
            check_up_today = False
            up_tag = ""
            if not partial_done:
                if rule.stop_loss_type in ("daily_up_close", "max_up_or_fixed_daily"):
                    check_up_today = True
                    up_tag = "DAILY_UP_SL"
                elif wk_end and rule.stop_loss_type in ("weekly_up_close", "max_up_or_fixed_weekly"):
                    check_up_today = True
                    up_tag = "WEEKLY_UP_SL"
            else:
                if rule.post_partial_up_exit == "daily_up_close":
                    check_up_today = True
                    up_tag = "POST_DAILY_UP_EXIT"
                elif wk_end and rule.post_partial_up_exit == "weekly_up_close":
                    check_up_today = True
                    up_tag = "POST_WEEKLY_UP_EXIT"

            if check_up_today and c < box_top * (1.0 - FP_EPS):
                _sell(rem_w, c)
                exit_day = day_num
                exit_reason = up_tag
                break

        # 5. 시간 손절 (8주/12주 경과 후 수익 미달 시 종가 청산)
        if (
            rem_w > FP_EPS
            and rule.time_stop_weeks is not None
            and day_num == rule.time_stop_weeks * 5
        ):
            cur_ret = (c / entry_price) - 1.0
            if cur_ret < rule.time_stop_min_ret_pct - FP_EPS:
                _sell(rem_w, c)
                exit_day = day_num
                exit_reason = f"TIME_STOP_{rule.time_stop_weeks}W"
                break

        # 6. 장 마감 후 고점 갱신 (익일 트레일링 스탑 기준)
        if h > peak_high:
            peak_high = h

    if rem_w > FP_EPS:
        last_close = float(closes[n - 1])
        _sell(rem_w, last_close)
        exit_day = n
        exit_reason = "PARTIAL_THEN_20W" if partial_done else "MAX_HOLD_20W"

    return {
        "net_ret_pct": net_sum * 100.0,
        "gross_ret_pct": gross_sum * 100.0,
        "hold_days": exit_day,
        "hold_weeks": round(exit_day / 5.0, 1),
        "exit_reason": exit_reason,
        "partial_triggered": partial_done,
    }


# =============================================================================
# 3. 성과 지표 산출 (승률, 평균수익률, 손익비, PF, MDD, 기대값)
# =============================================================================
def compute_portfolio_mdd(
    net_rets_pct: np.ndarray,
    slot_weight: float = 1.0 / PORTFOLIO_SLOTS,
) -> float:
    """
    시간순 정렬된 거래 수익률(%) 배열로부터 포트폴리오(종목당 slot_weight=20% 5분할 복리)
    최대낙폭(MDD, 음수 %) 산출.
    """
    if len(net_rets_pct) == 0:
        return 0.0
    r = np.asarray(net_rets_pct, dtype=float) / 100.0
    factors = np.clip(1.0 + slot_weight * r, 0.01, None)
    equity = np.concatenate(([1.0], np.cumprod(factors)))
    running_peak = np.maximum.accumulate(equity)
    dd = (equity / running_peak - 1.0) * 100.0
    return float(np.min(dd))


def compute_strategy_metrics(
    net_rets_pct: np.ndarray,
    hold_days: np.ndarray,
) -> dict[str, float | int]:
    """단일 청산 규칙의 핵심 퀀트 성과 지표 산출."""
    n = len(net_rets_pct)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "avg_ret_pct": 0.0,
            "median_ret_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "mdd_pct": 0.0,
            "seq_mdd_100_pct": 0.0,
            "expectancy_pct": 0.0,
            "avg_hold_weeks": 0.0,
        }

    r = np.asarray(net_rets_pct, dtype=float)
    wins = r[r > 0]
    losses = r[r <= 0]

    win_rate = len(wins) / n
    loss_rate = 1.0 - win_rate
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0

    gross_profit = float(np.sum(wins)) if len(wins) > 0 else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) > 0 else 0.0

    if gross_loss > FP_EPS:
        pf = gross_profit / gross_loss
    elif gross_profit > 0:
        pf = 99.0
    else:
        pf = 0.0

    payoff = (avg_win / abs(avg_loss)) if abs(avg_loss) > FP_EPS else (99.0 if avg_win > 0 else 0.0)
    expectancy = win_rate * avg_win + loss_rate * avg_loss
    mdd_5slot = compute_portfolio_mdd(r, slot_weight=1.0 / PORTFOLIO_SLOTS)
    mdd_100 = compute_portfolio_mdd(r, slot_weight=1.0)

    return {
        "trades": int(n),
        "win_rate_pct": round(win_rate * 100.0, 2),
        "avg_ret_pct": round(float(np.mean(r)), 2),
        "median_ret_pct": round(float(np.median(r)), 2),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "payoff_ratio": round(float(payoff), 2),
        "profit_factor": round(float(pf), 2),
        "mdd_pct": round(mdd_5slot, 2),
        "seq_mdd_100_pct": round(mdd_100, 2),
        "expectancy_pct": round(float(expectancy), 2),
        "avg_hold_weeks": round(float(np.mean(hold_days)) / 5.0, 1) if len(hold_days) > 0 else 0.0,
    }


# =============================================================================
# 4. 과거 전수 신호 추출 + 진입 특징 + 20주 경로 지표 산출
# =============================================================================
def _classify_market_regime(index_gap_pct: float, is_bull: bool) -> str:
    if not is_bull or (not np.isnan(index_gap_pct) and index_gap_pct < 0):
        return "약세전환(20주선 하회)"
    if np.isnan(index_gap_pct):
        return "강세장(이격미산출)"
    if index_gap_pct >= 5.0:
        return "강세확장(+5%↑)"
    return "완만강세(0~+5%)"


def _lookup_regime_features(
    regime_df: pd.DataFrame,
    market: str,
    dt: pd.Timestamp,
) -> tuple[bool, float]:
    """신호 시점(dt 이전 최신 확정 주봉, 미래참조 없음)의 지수 국면 및 20주선 이격률(%) 조회."""
    if regime_df is None or regime_df.empty:
        return True, np.nan
    mkt_u = str(market).upper()
    prefix = "kospi" if mkt_u == "KOSPI" else "kosdaq"
    c_col = f"{prefix}_close"
    s_col = f"{prefix}_sma20"
    b_col = f"{prefix}_bull"
    if b_col not in regime_df.columns:
        return True, np.nan

    sub = regime_df.loc[: pd.Timestamp(dt)]
    if sub.empty:
        return True, np.nan
    row = sub.iloc[-1]
    is_bull = bool(row[b_col]) if pd.notna(row[b_col]) else True
    gap = np.nan
    if c_col in row.index and s_col in row.index and pd.notna(row[c_col]) and pd.notna(row[s_col]):
        if float(row[s_col]) > 0:
            gap = (float(row[c_col]) / float(row[s_col]) - 1.0) * 100.0
    return is_bull, gap


def extract_all_historical_signals(
    *,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    max_hold_days: int = MAX_HOLD_TRADING_DAYS,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any]]:
    """
    로컬 data_cache 전 종목에서 섹션1(1차 주봉 돌파), 섹션2(일봉 눌림), 섹션3(주봉 눌림)
    포착 신호를 전수 추출하고, 진입 시점 특징 및 20주(100거래일) MFE/MAE 지표를 결합한다.
    """
    t0 = time.perf_counter()
    workers = min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers)))

    univ_path = cache_dir / "krx_universe_filtered.parquet"
    if not univ_path.exists():
        raise FileNotFoundError(f"유니버스 캐시가 없습니다: {univ_path}")
    univ = pd.read_parquet(univ_path)
    univ["code"] = univ["code"].astype(str).str.zfill(6)
    mkt_map = dict(zip(univ["code"], univ["market"]))
    name_map = dict(zip(univ["code"], univ["name"]))
    valid_codes = univ["code"].tolist()

    regime_df = load_index_regime_cache(config=config, cache_dir=cache_dir)
    weekly_all, wpath = load_weekly_universe_cache(
        config=config,
        cache_dir=cache_dir,
        keep_recent_weeks=None,
        max_workers=workers,
    )
    wmap = split_weekly_universe_to_map(weekly_all)
    weekly_max_dt = pd.Timestamp(weekly_all["date"].max()) if not weekly_all.empty else pd.NaT
    weekly_min_dt = pd.Timestamp(weekly_all["date"].min()) if not weekly_all.empty else pd.NaT
    del weekly_all

    # 1단계: 전 종목 섹션 1(1차 주봉 돌파) + 섹션 3(주봉 눌림) 스캔
    s1_raw_records: list[dict[str, Any]] = []
    s3_parts: list[pd.DataFrame] = []
    sdf_cache: dict[str, pd.DataFrame] = {}
    s1_entry_feat_map: dict[tuple[str, pd.Timestamp], dict[str, Any]] = {}

    for code in valid_codes:
        wdf = wmap.get(code)
        if wdf is None or len(wdf) < config.period + 10:
            continue
        mkt = str(mkt_map.get(code, ""))
        nm = str(name_map.get(code, code))
        sdf = detect_weekly_box_entries_with_regime(
            wdf,
            market=mkt,
            regime_df=regime_df,
            config=config,
            min_soft_score=config.min_soft_score,
            use_market_regime=config.use_market_regime,
        )
        sig_positions = np.flatnonzero(sdf["final_signal"].fillna(False).to_numpy(dtype=bool))
        if len(sig_positions) == 0:
            continue

        sdf_cache[code] = sdf
        for pos in sig_positions:
            r = sdf.iloc[pos]
            wk_dt = pd.Timestamp(sdf.index[pos])
            sig_dt = (
                pd.Timestamp(r["week_end"])
                if ("week_end" in r.index and pd.notna(r["week_end"]))
                else wk_dt
            )
            t2_adv = float(sdf.iloc[pos - 2]["avg_daily_vol"]) if pos >= 2 else np.nan
            t3_ma = float(sdf.iloc[pos - 3]["adv_ma20"]) if pos >= 3 else np.nan
            t2_vol_mult = (
                (t2_adv / t3_ma)
                if (not np.isnan(t2_adv) and not np.isnan(t3_ma) and t3_ma > 0)
                else np.nan
            )
            sma120 = float(r["sma120"]) if pd.notna(r["sma120"]) else np.nan
            ema224 = float(r["ema224"]) if pd.notna(r["ema224"]) else np.nan
            ma_aligned = bool(
                (not np.isnan(sma120))
                and (np.isnan(ema224) or sma120 >= ema224 * (1.0 - FP_EPS))
            )
            is_bull, idx_gap = _lookup_regime_features(regime_df, mkt, wk_dt)

            feat = {
                "t2_vol_mult": t2_vol_mult,
                "max3_adv_ratio": float(r["max3_adv_ratio"]) if pd.notna(r["max3_adv_ratio"]) else np.nan,
                "disp120_pct": float(r["disp120"]) * 100.0 if pd.notna(r["disp120"]) else np.nan,
                "disp224_pct": float(r["disp224"]) * 100.0 if pd.notna(r["disp224"]) else np.nan,
                "ma_aligned": ma_aligned,
                "soft_score": int(r["soft_score"]) if pd.notna(r["soft_score"]) else 0,
                "chart85": float(r["entry_chart85"]) if pd.notna(r["entry_chart85"]) else np.nan,
                "chart_grade": str(r["entry_chart_grade"]) if pd.notna(r["entry_chart_grade"]) else "",
            }
            s1_entry_feat_map[(code, wk_dt)] = feat

            s1_raw_records.append(
                {
                    "section": STRATEGY_SECTION1,
                    "ticker": code,
                    "name": nm,
                    "market": mkt,
                    "signal_date": sig_dt,
                    "signal_week_date": wk_dt,
                    "signal_close": float(r["close"]),
                    "box_top": float(r["box_top"]),
                    "box_gap_pct": float(r["box_gap"]) * 100.0 if pd.notna(r["box_gap"]) else np.nan,
                    "t2_vol_mult": t2_vol_mult,
                    "max3_adv_ratio": feat["max3_adv_ratio"],
                    "disp120_pct": feat["disp120_pct"],
                    "disp224_pct": feat["disp224_pct"],
                    "ma_aligned": ma_aligned,
                    "market_bull": is_bull,
                    "index_sma20_gap_pct": idx_gap,
                    "market_regime_label": _classify_market_regime(idx_gap, is_bull),
                    "upper_wick_pct": float(r["true_upper_wick"]) * 100.0 if pd.notna(r["true_upper_wick"]) else np.nan,
                    "body_pct": float(r["body_pct"]) * 100.0 if pd.notna(r["body_pct"]) else np.nan,
                    "soft_score": feat["soft_score"],
                    "chart85": feat["chart85"],
                    "pullback_score": np.nan,
                    "grade": feat["chart_grade"].replace("등급", ""),
                    "pullback_vol_ratio": np.nan,
                    "rebound_vol_ratio": np.nan,
                    "support_touch_dist_pct": np.nan,
                    "weeks_since_s1": 0,
                }
            )

        # 섹션 3: 주봉 눌림 반등 양봉 (모드 B)
        pb_w = detect_weekly_pullback_bullish(
            weekly_signals=sdf,
            entry_col="final_signal",
            max_lookback_weeks=config.max_lookback_weeks,
            min_body_pct=config.min_body_pct,
            allow_reclaim_entry=config.allow_reclaim_entry,
            first_signal_only=True,
            prior_tp_pct=config.prior_tp_invalidation_pct,
            ticker=code,
            name=nm,
            market=mkt,
            config=config,
        )
        if not pb_w.empty:
            s3_parts.append(pb_w)

    # 2단계: 포착 종목 한정 일봉 Parquet 경량 병렬 로드 (max_workers <= 4)
    signaled_codes = sorted(sdf_cache.keys())
    dmap_raw = load_daily_signaled_cache(
        signaled_codes,
        config=config,
        cache_dir=cache_dir,
        min_date=None,
        max_workers=workers,
    )
    daily_arr_map: dict[str, dict[str, Any]] = {
        c: prepare_daily_arrays(ddf) for c, ddf in dmap_raw.items() if not ddf.empty
    }

    # 3단계: 섹션 2 (일봉 눌림 반등 양봉, 모드 A) 추출
    s2_parts: list[pd.DataFrame] = []
    for code, sdf in sdf_cache.items():
        ddf = dmap_raw.get(code)
        if ddf is None or ddf.empty:
            continue
        pb_d = detect_daily_pullback_bullish(
            daily_df=ddf,
            weekly_signals=sdf,
            entry_col="final_signal",
            max_lookback_days=config.max_lookback_days,
            min_body_pct=config.min_body_pct,
            allow_reclaim_entry=config.allow_reclaim_entry,
            strict_daily_support=config.strict_daily_support,
            first_signal_only=True,
            prior_tp_pct=config.prior_tp_invalidation_pct,
            ticker=code,
            name=str(name_map.get(code, code)),
            market=str(mkt_map.get(code, "")),
            config=config,
        )
        if not pb_d.empty:
            s2_parts.append(pb_d)
    del dmap_raw

    def _build_pullback_records(parts: list[pd.DataFrame], section_id: str) -> list[dict[str, Any]]:
        if not parts:
            return []
        df = score_pullback_dataframe(pd.concat(parts, ignore_index=True), config=config)
        df = df[
            (df["close"] >= config.min_price)
            & (df["close"] <= config.max_price)
            & (df["volume"] >= config.min_daily_vol)
        ].reset_index(drop=True)

        recs: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            code = str(r["ticker"]).zfill(6)
            mkt = str(r["market"])
            sig_dt_raw = pd.Timestamp(r["signal_date"])
            s1_entry_wk = pd.Timestamp(r["entry_date"])
            sdf = sdf_cache.get(code)

            # 섹션3의 경우 실제 마지막 거래일(week_end)을 신호 확정일로 사용 (0봉 오차)
            if section_id == STRATEGY_SECTION3 and sdf is not None and sig_dt_raw in sdf.index:
                wrow = sdf.loc[sig_dt_raw]
                sig_dt = (
                    pd.Timestamp(wrow["week_end"])
                    if ("week_end" in wrow.index and pd.notna(wrow["week_end"]))
                    else sig_dt_raw
                )
            else:
                sig_dt = sig_dt_raw

            # 신호 시점(또는 직전 확정 주봉)의 MA120/EMA224 이격률 산출 (미래참조 차단)
            disp120_pct = np.nan
            disp224_pct = np.nan
            ma_aligned = True
            if sdf is not None and not sdf.empty:
                w_upto = sdf.loc[:sig_dt_raw] if section_id == STRATEGY_SECTION3 else sdf[sdf.index <= sig_dt]
                if not w_upto.empty:
                    wr = w_upto.iloc[-1]
                    sma120 = float(wr["sma120"]) if pd.notna(wr["sma120"]) else np.nan
                    ema224 = float(wr["ema224"]) if pd.notna(wr["ema224"]) else np.nan
                    c_now = float(r["close"])
                    if not np.isnan(sma120) and sma120 > 0:
                        disp120_pct = (c_now / sma120 - 1.0) * 100.0
                    if not np.isnan(ema224) and ema224 > 0:
                        disp224_pct = (c_now / ema224 - 1.0) * 100.0
                    ma_aligned = bool(
                        (not np.isnan(sma120))
                        and (np.isnan(ema224) or sma120 >= ema224 * (1.0 - FP_EPS))
                    )

            parent_feat = s1_entry_feat_map.get((code, s1_entry_wk), {})
            is_bull, idx_gap = _lookup_regime_features(regime_df, mkt, sig_dt)

            # 라이브 run_pullback_scan과 동일하게 국면 필터 적용 시 약세장 보류 신호 제외 여부:
            # config.use_market_regime=True이면 라이브 섹션2/3 메인 포착은 market_bull=True만 진입!
            if config.use_market_regime and not is_bull:
                continue

            recs.append(
                {
                    "section": section_id,
                    "ticker": code,
                    "name": str(r["name"]),
                    "market": mkt,
                    "signal_date": sig_dt,
                    "signal_week_date": sig_dt_raw,
                    "signal_close": float(r["close"]),
                    "box_top": float(r["box_top"]),
                    "box_gap_pct": float(r["dist_from_box_top_pct"]) * 100.0,
                    "t2_vol_mult": parent_feat.get("t2_vol_mult", np.nan),
                    "max3_adv_ratio": parent_feat.get("max3_adv_ratio", np.nan),
                    "disp120_pct": disp120_pct,
                    "disp224_pct": disp224_pct,
                    "ma_aligned": ma_aligned,
                    "market_bull": is_bull,
                    "index_sma20_gap_pct": idx_gap,
                    "market_regime_label": _classify_market_regime(idx_gap, is_bull),
                    "upper_wick_pct": float(r["upper_wick_pct"]) * 100.0 if pd.notna(r["upper_wick_pct"]) else np.nan,
                    "body_pct": float(r["body_pct"]) * 100.0 if pd.notna(r["body_pct"]) else np.nan,
                    "soft_score": int(r.get("entry_soft_score", 0)),
                    "chart85": float(r.get("entry_chart85", np.nan)),
                    "pullback_score": int(r["pullback_score"]),
                    "grade": str(r["grade"]),
                    "pullback_vol_ratio": float(r["pullback_vol_ratio"]) if pd.notna(r["pullback_vol_ratio"]) else np.nan,
                    "rebound_vol_ratio": float(r["rebound_vol_ratio"]) if pd.notna(r["rebound_vol_ratio"]) else np.nan,
                    "support_touch_dist_pct": float(r["support_touch_dist_pct"]) * 100.0
                    if pd.notna(r["support_touch_dist_pct"])
                    else np.nan,
                    "weeks_since_s1": int(r.get("weeks_since_entry", 0)),
                }
            )
        return recs

    s2_raw_records = _build_pullback_records(s2_parts, STRATEGY_SECTION2)
    s3_raw_records = _build_pullback_records(s3_parts, STRATEGY_SECTION3)

    # 4단계: 모든 포착 신호에 대해 익영업일 시가 진입 + 20주(100거래일) MFE/MAE 경로 결합
    all_raw = s1_raw_records + s2_raw_records + s3_raw_records
    enriched: list[dict[str, Any]] = []
    for rec in all_raw:
        darr = daily_arr_map.get(rec["ticker"])
        if darr is None:
            continue
        fwd = compute_forward_path_metrics(
            daily_arr=darr,
            signal_date=rec["signal_date"],
            signal_close=rec["signal_close"],
            box_top=rec["box_top"],
            max_hold_days=max_hold_days,
        )
        if fwd is None:
            continue
        rec_full = {**rec, **fwd}
        enriched.append(rec_full)

    signals_df = pd.DataFrame(enriched)
    if not signals_df.empty:
        signals_df = signals_df.sort_values(
            ["section", "entry_date", "ticker"]
        ).reset_index(drop=True)

    daily_max_dt = (
        max(d["dates"][-1] for d in daily_arr_map.values()) if daily_arr_map else pd.NaT
    )
    elapsed = time.perf_counter() - t0
    meta = {
        "weekly_cache_file": wpath.name,
        "weekly_min_date": weekly_min_dt.strftime("%Y-%m-%d") if pd.notna(weekly_min_dt) else "",
        "weekly_max_date": weekly_max_dt.strftime("%Y-%m-%d") if pd.notna(weekly_max_dt) else "",
        "daily_max_date": daily_max_dt.strftime("%Y-%m-%d") if pd.notna(daily_max_dt) else "",
        "signal_min_date": (
            signals_df["signal_date"].min().strftime("%Y-%m-%d") if not signals_df.empty else ""
        ),
        "signal_max_date": (
            signals_df["signal_date"].max().strftime("%Y-%m-%d") if not signals_df.empty else ""
        ),
        "recent_3y_cutoff": (
            (daily_max_dt - timedelta(days=365 * RECENT_YEARS)).strftime("%Y-%m-%d")
            if pd.notna(daily_max_dt)
            else "2023-12-08"
        ),
        "universe_count": len(valid_codes),
        "signaled_unique_tickers": len(signaled_codes),
        "daily_coverage_tickers": len(daily_arr_map),
        "extract_elapsed_sec": round(elapsed, 2),
    }
    return signals_df, daily_arr_map, meta


# =============================================================================
# 5. 성공 vs 실패 통계 비교 · 공통 실패 원인 TOP 5 · 대표 TOP 10
# =============================================================================
def build_success_failure_comparison(sec_df: pd.DataFrame) -> pd.DataFrame:
    """성공 사례 vs 실패 사례의 주요 지표 평균·중앙값 비교표 생성."""
    succ = sec_df[sec_df["is_success"]]
    fail = sec_df[~sec_df["is_success"]]

    metrics_spec = [
        ("mfe_pct", "20주 최대 상승률 (MFE, %)"),
        ("mfe_weeks", "최대 수익 도달 주수 (주)"),
        ("mae_pct", "20주 최대 하락률 (MAE, %)"),
        ("mae_weeks", "최대 하락 도달 주수 (주)"),
        ("mae_before_mfe_pct", "고점 도달 전 최대 흔들기 (%)"),
        ("ret_20w_pct", "20주 단순 보유 수익률 (%)"),
        ("t2_vol_mult", "2봉전 돌파 거래량 배수 (x)"),
        ("box_gap_pct", "박스 상단선(UP) 대비 이격률 (%)"),
        ("disp120_pct", "MA120 이격률 (%)"),
        ("disp224_pct", "EMA224 이격률 (%)"),
        ("index_sma20_gap_pct", "시장 지수 20주선 이격률 (%)"),
        ("overnight_gap_pct", "익영업일 시가 갭 (%)"),
        ("upper_wick_pct", "진입 봉 윗꼬리 비율 (%)"),
    ]
    if sec_df["pullback_score"].notna().any():
        metrics_spec.extend(
            [
                ("pullback_score", "눌림목 신뢰도 점수 (점)"),
                ("pullback_vol_ratio", "눌림 구간 거래량 비율 (x)"),
                ("rebound_vol_ratio", "반등 양봉 거래량 배수 (x)"),
                ("support_touch_dist_pct", "박스상단 지지 밀착도 (%)"),
            ]
        )

    rows: list[dict[str, Any]] = []
    for col, label in metrics_spec:
        if col not in sec_df.columns:
            continue
        s_vals = pd.to_numeric(succ[col], errors="coerce").dropna()
        f_vals = pd.to_numeric(fail[col], errors="coerce").dropna()
        if s_vals.empty and f_vals.empty:
            continue
        s_mean = float(s_vals.mean()) if not s_vals.empty else np.nan
        s_med = float(s_vals.median()) if not s_vals.empty else np.nan
        f_mean = float(f_vals.mean()) if not f_vals.empty else np.nan
        f_med = float(f_vals.median()) if not f_vals.empty else np.nan
        rows.append(
            {
                "metric_key": col,
                "metric_label": label,
                "succ_mean": round(s_mean, 2) if pd.notna(s_mean) else np.nan,
                "succ_median": round(s_med, 2) if pd.notna(s_med) else np.nan,
                "fail_mean": round(f_mean, 2) if pd.notna(f_mean) else np.nan,
                "fail_median": round(f_med, 2) if pd.notna(f_med) else np.nan,
                "diff_mean": round(s_mean - f_mean, 2)
                if (pd.notna(s_mean) and pd.notna(f_mean))
                else np.nan,
                "diff_median": round(s_med - f_med, 2)
                if (pd.notna(s_med) and pd.notna(f_med))
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def extract_top_failure_causes(all_df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    전수 데이터에서 실측 실패율·위험 상승폭(Lift)·발생 빈도를 종합해 '공통 실패 원인 TOP 5' 도출.
    """
    if all_df.empty:
        return []
    base_fail_rate = float((~all_df["is_success"]).mean()) * 100.0
    total_fail = int((~all_df["is_success"]).sum())
    if total_fail == 0:
        return []

    candidates: list[tuple[str, str, pd.Series]] = [
        (
            "박스 상단선(UP) 밀착 미달·과도 이격 (UP 대비 +15% 초과 추격)",
            "이미 박스 상단에서 +15% 이상 멀어진 구간 진입 시 손절폭 과대 및 되돌림 압력 급증",
            all_df["box_gap_pct"] > 15.0,
        ),
        (
            "박스 상단선(UP) 초근접 취약 안착 (UP 대비 +5% 미만)",
            "돌파 직후 완충 여력이 부족해 작은 흔들림에도 박스 상단선 하향 이탈 발생",
            all_df["box_gap_pct"] < 5.0,
        ),
        (
            "익영업일 시가 과도 갭상승 추격 (+3% 이상 갭 출발)",
            "신호 확정 다음날 시가가 +3% 이상 갭상승 출발 시 단기 차익실현 매물에 직격",
            all_df["overnight_gap_pct"] >= 3.0,
        ),
        (
            "익영업일 시가 약세 갭하락 출발 (-1.5% 이하 약세 시가)",
            "전일 종가 대비 매수세 실종으로 시가부터 밀리며 박스 상단 지지선 붕괴 가속",
            all_df["overnight_gap_pct"] <= -1.5,
        ),
        (
            "장기이평(MA120) 역배열 또는 과열 (MA120<EMA224 또는 이격 +60%↑)",
            "장기 추세 역배열 매물대 저항 또는 단기 급등 과열로 상승 탄력 조기 소진",
            (~all_df["ma_aligned"]) | (all_df["disp120_pct"] >= 60.0),
        ),
        (
            "2봉전 돌파 거래량 과열(5배↑) 또는 빈약(1.5배 미만)",
            "초단기 세력 소진성 거래폭발(5배↑) 또는 수급 뒷받침 부족(1.5배↓)으로 후속 매수 부재",
            (all_df["t2_vol_mult"] >= 5.0) | (all_df["t2_vol_mult"] < 1.5),
        ),
        (
            "진입 주봉/일봉 긴 윗꼬리 매물 출회 (윗꼬리 5% 이상)",
            "신호 확정 봉에서 이미 강한 상단 차익 매물이 확인되어 후속 돌파 실패 빈번",
            all_df["upper_wick_pct"] >= 5.0,
        ),
        (
            "시장 지수 과열 구간 진입 (KOSPI/KOSDAQ 20주선 +8%↑ 과열)",
            "시장 지수가 20주선 대비 지나치게 이격된 고점권에서 진입 시 지수 조정에 동반 하락",
            all_df["index_sma20_gap_pct"] >= 8.0,
        ),
        (
            "시장 지수 20주선 아슬아슬한 경계 (20주선 이격 +2% 미만)",
            "지수 상승 추세가 약화되는 변곡점 진입 시 시장 하락 전환과 함께 동반 손절",
            all_df["index_sma20_gap_pct"] < 2.0,
        ),
        (
            "코스닥(KOSDAQ) 중소형 변동성 확대 종목",
            "KOSPI 대비 변동성이 커 박스 상단선 지지 테스트 과정에서 급락 이탈 빈도 상승",
            all_df["market"].astype(str).str.upper() == "KOSDAQ",
        ),
    ]

    scored: list[dict[str, Any]] = []
    for title, desc, mask in candidates:
        m = mask.fillna(False)
        cnt = int(m.sum())
        if cnt < 20:
            continue
        fail_cnt = int((~all_df.loc[m, "is_success"]).sum())
        fail_rate = (fail_cnt / cnt) * 100.0
        lift = fail_rate - base_fail_rate
        if lift <= 0.5:
            continue
        fail_share = (fail_cnt / total_fail) * 100.0
        avg_mae = float(all_df.loc[m, "mae_pct"].mean())
        # 빈도(fail_share)와 위험 상승폭(lift)을 균형 있게 반영해 핵심 실패 원인 순위화
        impact_score = lift * np.sqrt(fail_share)
        scored.append(
            {
                "cause": title,
                "description": desc,
                "sample_count": cnt,
                "fail_count": fail_cnt,
                "fail_rate_pct": round(fail_rate, 1),
                "base_fail_rate_pct": round(base_fail_rate, 1),
                "lift_pp": round(lift, 1),
                "fail_share_pct": round(fail_share, 1),
                "avg_mae_pct": round(avg_mae, 1),
                "_impact": float(impact_score),
            }
        )

    scored.sort(key=lambda x: x["_impact"], reverse=True)
    top5 = scored[:5]
    for rank, item in enumerate(top5, start=1):
        item["rank"] = rank
        item.pop("_impact", None)
    return top5


# =============================================================================
# 6. 섹션별 청산 전략 그리드 백테스트 및 최적 1안 선정
# =============================================================================
def evaluate_rules_for_section(
    sec_df: pd.DataFrame,
    daily_arr_map: dict[str, dict[str, Any]],
    rules: list[ExitRuleSpec],
    *,
    recent_3y_cutoff: str,
    round_trip_cost: float = ROUND_TRIP_COST,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    단일 섹션의 모든 포착 신호에 대해 전체 청산 규칙 그리드를 시뮬레이션하고
    전략별 성과표(full + recent 3y)와 규칙별 트레이드 상세 결과를 반환한다.
    """
    sec_sorted = sec_df.sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    recent_ts = pd.Timestamp(recent_3y_cutoff)
    is_recent_mask = (sec_sorted["signal_date"] >= recent_ts).to_numpy(dtype=bool)

    # 트레이드별 일봉 슬라이스 사전 추출 (반복 조회 오버헤드 제거)
    trade_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for _, row in sec_sorted.iterrows():
        darr = daily_arr_map[row["ticker"]]
        s_i = int(row["start_idx"])
        e_i = int(row["end_idx"])
        trade_slices.append(
            (
                darr["open"][s_i:e_i],
                darr["high"][s_i:e_i],
                darr["low"][s_i:e_i],
                darr["close"][s_i:e_i],
                darr["is_week_end"][s_i:e_i],
                float(row["entry_price"]),
                float(row["box_top"]),
            )
        )

    summary_rows: list[dict[str, Any]] = []
    trade_results_by_rule: dict[str, pd.DataFrame] = {}

    for rule in rules:
        net_rets = np.empty(len(trade_slices), dtype=float)
        gross_rets = np.empty(len(trade_slices), dtype=float)
        h_days = np.empty(len(trade_slices), dtype=int)
        reasons: list[str] = []
        partials: list[bool] = []

        for idx, (o, h, l, c, wk, ep, bt) in enumerate(trade_slices):
            sim = simulate_trade_exit(
                o,
                h,
                l,
                c,
                wk,
                entry_price=ep,
                box_top=bt,
                rule=rule,
                round_trip_cost=round_trip_cost,
            )
            net_rets[idx] = sim["net_ret_pct"]
            gross_rets[idx] = sim["gross_ret_pct"]
            h_days[idx] = sim["hold_days"]
            reasons.append(sim["exit_reason"])
            partials.append(sim["partial_triggered"])

        m_full = compute_strategy_metrics(net_rets, h_days)
        m_3y = compute_strategy_metrics(net_rets[is_recent_mask], h_days[is_recent_mask])

        # 종합 점수(선정 기준):
        # 기대값(Expectancy) x Profit Factor / MDD 패널티 x 최근3년 안정성 보정
        mdd_abs = max(abs(float(m_full["mdd_pct"])), 2.0)
        pf_capped = min(float(m_full["profit_factor"]), 4.5)
        exp_val = float(m_full["expectancy_pct"])
        wr_bonus = 0.85 + 0.30 * (float(m_full["win_rate_pct"]) / 100.0)
        r3_pf = float(m_3y["profit_factor"])
        r3_exp = float(m_3y["expectancy_pct"])
        if exp_val <= 0 or pf_capped <= 1.0:
            composite_score = -999.0 + exp_val
        else:
            r3_mult = 1.0 if (r3_exp > 0 and r3_pf >= 1.2) else (0.75 if r3_exp > 0 else 0.40)
            composite_score = (exp_val * np.sqrt(pf_capped) * wr_bonus / (mdd_abs ** 0.55)) * r3_mult * 10.0

        summary_rows.append(
            {
                "rule_id": rule.rule_id,
                "category": rule.category,
                "label": rule.label,
                "trades": m_full["trades"],
                "win_rate_pct": m_full["win_rate_pct"],
                "avg_ret_pct": m_full["avg_ret_pct"],
                "median_ret_pct": m_full["median_ret_pct"],
                "avg_win_pct": m_full["avg_win_pct"],
                "avg_loss_pct": m_full["avg_loss_pct"],
                "payoff_ratio": m_full["payoff_ratio"],
                "profit_factor": m_full["profit_factor"],
                "mdd_pct": m_full["mdd_pct"],
                "seq_mdd_100_pct": m_full["seq_mdd_100_pct"],
                "expectancy_pct": m_full["expectancy_pct"],
                "avg_hold_weeks": m_full["avg_hold_weeks"],
                "recent3y_trades": m_3y["trades"],
                "recent3y_win_rate_pct": m_3y["win_rate_pct"],
                "recent3y_avg_ret_pct": m_3y["avg_ret_pct"],
                "recent3y_pf": m_3y["profit_factor"],
                "recent3y_mdd_pct": m_3y["mdd_pct"],
                "composite_score": round(float(composite_score), 3),
            }
        )

        tr_df = pd.DataFrame(
            {
                "net_ret_pct": net_rets,
                "gross_ret_pct": gross_rets,
                "hold_days": h_days,
                "hold_weeks": np.round(h_days / 5.0, 1),
                "exit_reason": reasons,
                "partial_triggered": partials,
            }
        )
        trade_results_by_rule[rule.rule_id] = tr_df

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["composite_score", "profit_factor", "expectancy_pct"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return summary_df, trade_results_by_rule


def select_optimal_rule(
    summary_df: pd.DataFrame,
    rules_by_id: dict[str, ExitRuleSpec],
) -> tuple[ExitRuleSpec, dict[str, Any]]:
    """
    A/B/C/D 후보군 중 종합 리스크대비 성과(기대값·PF·MDD·최근3년 안정성) 1위 규칙 선정.
    (Baseline 제외 후보군 우선 비교하되, Baseline이 압도적이면 Baseline도 비교 표시)
    """
    non_base = summary_df[summary_df["category"] != "BASELINE"]
    target_df = non_base if not non_base.empty else summary_df
    best_row = target_df.iloc[0].to_dict()
    return rules_by_id[str(best_row["rule_id"])], best_row


# =============================================================================
# 7. 순백색(#FFFFFF) 고대비 차트 렌더링 (Base64 PNG)
# =============================================================================
def _init_white_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    candidates = ["Malgun Gothic", "NanumGothic", "AppleGothic", "Gulim", "Dotum"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    picked = next((c for c in candidates if c in available), "DejaVu Sans")
    matplotlib.rcParams["font.family"] = picked
    matplotlib.rcParams["axes.unicode_minus"] = False
    return Figure, FigureCanvasAgg


def _fig_to_b64(fig, FigureCanvasAgg) -> str:
    canvas = FigureCanvasAgg(fig)
    buf = BytesIO()
    canvas.print_png(buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_mfe_mae_chart_b64(signals_df: pd.DataFrame) -> str:
    """섹션별 성공/실패 MFE vs MAE 산점도 (순백색 #FFFFFF 배경)."""
    Figure, FigureCanvasAgg = _init_white_matplotlib()
    fig = Figure(figsize=(12.2, 4.0), dpi=130, facecolor="#FFFFFF")

    for i, sec in enumerate(SECTION_ORDER, start=1):
        ax = fig.add_subplot(1, 3, i)
        ax.set_facecolor("#FFFFFF")
        sub = signals_df[signals_df["section"] == sec]
        succ = sub[sub["is_success"]]
        fail = sub[~sub["is_success"]]

        if not fail.empty:
            ax.scatter(
                fail["mae_pct"].clip(-50, 5),
                fail["mfe_pct"].clip(-5, 150),
                s=18,
                alpha=0.55,
                color="#2563EB",
                edgecolors="none",
                label=f"실패 ({len(fail)})",
            )
        if not succ.empty:
            ax.scatter(
                succ["mae_pct"].clip(-50, 5),
                succ["mfe_pct"].clip(-5, 150),
                s=22,
                alpha=0.70,
                color="#DC2626",
                edgecolors="none",
                label=f"성공 ({len(succ)})",
            )
        ax.axhline(15.0, color="#059669", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.axvline(-10.0, color="#D97706", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.set_title(SECTION_SHORT_LABELS[sec], fontsize=10.5, fontweight="bold", color="#111827")
        ax.set_xlabel("최대 하락률 MAE (%)", fontsize=8.5, color="#374151")
        if i == 1:
            ax.set_ylabel("최대 상승률 MFE (%)", fontsize=8.5, color="#374151")
        ax.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1")
        ax.tick_params(colors="#374151", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")
        ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    fig.suptitle(
        "섹션별 20주(100거래일) MFE vs MAE 분포 (점선: +15% 목표 / -10% 손절 기준)",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return _fig_to_b64(fig, FigureCanvasAgg)


def render_equity_comparison_chart_b64(
    section_results: dict[str, dict[str, Any]],
) -> str:
    """섹션별 기존 Baseline vs 최적 1안 누적 자산곡선(5분할 20% 복리, 순백색 #FFFFFF 배경)."""
    Figure, FigureCanvasAgg = _init_white_matplotlib()
    fig = Figure(figsize=(12.2, 4.0), dpi=130, facecolor="#FFFFFF")

    slot_w = 1.0 / PORTFOLIO_SLOTS
    for i, sec in enumerate(SECTION_ORDER, start=1):
        ax = fig.add_subplot(1, 3, i)
        ax.set_facecolor("#FFFFFF")
        sres = section_results[sec]
        sec_df = sres["sec_df"]
        best_id = sres["optimal_rule"].rule_id
        base_id = sres["baseline_row"]["rule_id"]

        dates = pd.to_datetime(sec_df["entry_date"]).to_numpy()
        best_r = sres["trade_results"][best_id]["net_ret_pct"].to_numpy(dtype=float) / 100.0
        base_r = sres["trade_results"][base_id]["net_ret_pct"].to_numpy(dtype=float) / 100.0

        eq_best = np.cumprod(np.clip(1.0 + slot_w * best_r, 0.01, None)) * 100.0
        eq_base = np.cumprod(np.clip(1.0 + slot_w * base_r, 0.01, None)) * 100.0

        ax.plot(dates, eq_base, color="#64748B", linewidth=1.4, linestyle="--", label="기존 기준선")
        ax.plot(dates, eq_best, color="#DC2626", linewidth=2.0, label="최적 1안")
        ax.axhline(100.0, color="#94A3B8", linewidth=0.8, linestyle=":")
        ax.set_title(
            f"{SECTION_SHORT_LABELS[sec]} (PF {sres['optimal_metrics']['profit_factor']:.2f})",
            fontsize=10.2,
            fontweight="bold",
            color="#111827",
        )
        if i == 1:
            ax.set_ylabel("누적 자산지수 (시작=100)", fontsize=8.5, color="#374151")
        ax.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1")
        ax.tick_params(colors="#374151", labelsize=7.5, rotation=20)
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")
        ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    fig.suptitle(
        "섹션별 기존 기준선 vs 최적 청산 1안 누적 성과 비교 (종목당 20% 5분할 복리, 비용 0.30% 반영)",
        fontsize=11.3,
        fontweight="bold",
        color="#111827",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return _fig_to_b64(fig, FigureCanvasAgg)


# =============================================================================
# 8. JSON 설정 저장 (config/optimal_trading_rules.json)
# =============================================================================
def build_optimal_rules_json_payload(
    section_results: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    top_failure_causes: list[dict[str, Any]],
) -> dict[str, Any]:
    """가상매매·API 연동용 config/optimal_trading_rules.json 페이로드 생성."""
    sections_payload: dict[str, Any] = {}
    for sec in SECTION_ORDER:
        sres = section_results[sec]
        rule: ExitRuleSpec = sres["optimal_rule"]
        opt_m: dict[str, Any] = sres["optimal_metrics"]
        base_m: dict[str, Any] = sres["baseline_row"]

        sections_payload[sec] = {
            "section_name": SECTION_LABELS[sec],
            "selected_rule_id": rule.rule_id,
            "selected_rule_label": rule.label,
            "category": rule.category,
            "entry": {
                "price_basis": "next_trading_day_open",
                "price_basis_kr": "신호 확정 종가 확인 후 익영업일 시가 진입",
                "avoid_overnight_gap_above_pct": 3.0,
                "max_box_gap_recommended_pct": 25.0,
            },
            "exit_rules": {
                "take_profit_pct": (
                    round(rule.take_profit_pct * 100.0, 2) if rule.take_profit_pct is not None else None
                ),
                "partial_take_profit_enabled": bool(
                    rule.partial_tp_pct is not None and rule.partial_tp_ratio > 0
                ),
                "partial_take_profit_pct": (
                    round(rule.partial_tp_pct * 100.0, 2) if rule.partial_tp_pct is not None else None
                ),
                "partial_take_profit_ratio": round(rule.partial_tp_ratio, 2),
                "stop_loss_type": rule.stop_loss_type,
                "stop_loss_pct": (
                    round(rule.stop_loss_pct * 100.0, 2) if rule.stop_loss_pct is not None else None
                ),
                "trailing_stop_pct": (
                    round(rule.trailing_stop_pct * 100.0, 2) if rule.trailing_stop_pct is not None else None
                ),
                "post_partial_up_exit": rule.post_partial_up_exit,
                "move_sl_to_breakeven": bool(rule.move_sl_to_breakeven),
                "time_stop_weeks": rule.time_stop_weeks,
                "time_stop_min_ret_pct": (
                    round(rule.time_stop_min_ret_pct * 100.0, 2)
                    if rule.time_stop_weeks is not None
                    else None
                ),
                "max_hold_weeks": int(round(rule.max_hold_days / 5)),
                "max_hold_trading_days": int(rule.max_hold_days),
                "round_trip_cost_pct": round(ROUND_TRIP_COST * 100.0, 2),
            },
            "backtest_metrics_full": {
                "trades": int(opt_m["trades"]),
                "win_rate_pct": float(opt_m["win_rate_pct"]),
                "avg_ret_pct": float(opt_m["avg_ret_pct"]),
                "median_ret_pct": float(opt_m["median_ret_pct"]),
                "payoff_ratio": float(opt_m["payoff_ratio"]),
                "profit_factor": float(opt_m["profit_factor"]),
                "mdd_5slot_pct": float(opt_m["mdd_pct"]),
                "mdd_100pct_seq_pct": float(opt_m["seq_mdd_100_pct"]),
                "expectancy_pct": float(opt_m["expectancy_pct"]),
                "avg_hold_weeks": float(opt_m["avg_hold_weeks"]),
            },
            "backtest_metrics_recent_3y": {
                "trades": int(opt_m["recent3y_trades"]),
                "win_rate_pct": float(opt_m["recent3y_win_rate_pct"]),
                "avg_ret_pct": float(opt_m["recent3y_avg_ret_pct"]),
                "profit_factor": float(opt_m["recent3y_pf"]),
                "mdd_5slot_pct": float(opt_m["recent3y_mdd_pct"]),
            },
            "baseline_comparison": {
                "baseline_rule_id": str(base_m["rule_id"]),
                "baseline_label": str(base_m["label"]),
                "baseline_win_rate_pct": float(base_m["win_rate_pct"]),
                "baseline_avg_ret_pct": float(base_m["avg_ret_pct"]),
                "baseline_profit_factor": float(base_m["profit_factor"]),
                "baseline_mdd_5slot_pct": float(base_m["mdd_pct"]),
            },
        }

    total_signals = sum(int(section_results[s]["optimal_metrics"]["trades"]) for s in SECTION_ORDER)
    return {
        "schema_version": "1.0",
        "generated_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "project": "weekly_box_master",
        "analysis_meta": {
            "signal_period": f"{meta['signal_min_date']} ~ {meta['signal_max_date']}",
            "data_cache_end": meta["daily_max_date"],
            "recent_3y_cutoff": meta["recent_3y_cutoff"],
            "total_signals": total_signals,
            "entry_price_basis": "next_trading_day_open",
            "max_hold_weeks": MAX_HOLD_WEEKS,
            "max_hold_trading_days": MAX_HOLD_TRADING_DAYS,
            "round_trip_cost_pct": round(ROUND_TRIP_COST * 100.0, 2),
            "portfolio_slots_for_mdd": PORTFOLIO_SLOTS,
        },
        "paper_trading": {
            "initial_capital_krw": 15_000_000,
            "position_weight_pct": 50.0,
            "slot_budget_krw": 7_500_000,
            "max_concurrent_positions": 2,
            "allow_duplicate_ticker": False,
            "round_trip_cost_pct": 0.3,
            "buy_cost_pct": 0.05,
            "sell_cost_pct": 0.25,
            "entry_gap_filter": {
                "enabled": True,
                "max_gap_up_pct": 3.0,
                "max_gap_down_pct": -1.5,
            },
            "broker_mode": "paper",
            "live_order_blocked": True,
            "positions_file": "data/paper_positions.json",
            "mock_positions_file": "logs/weekly_master_positions.json",
            "ledger_file": "logs/paper_ledger_weekly.csv",
            "report_file": "reports/latest_weekly_paper_report.html",
        },
        "mock_trading": {
            "strategy_id": "weekly_box_master",
            "mode": "MOCK",
            "base_url": "https://mockapi.kiwoom.com",
            "live_order_blocked": True,
            "strategy_budget_krw": 15_000_000,
            "per_stock_budget_krw": 7_500_000,
            "max_concurrent_positions": 2,
            "position_weight_pct": 50.0,
            "isolate_strategy_positions": True,
            "positions_ledger_file": "logs/weekly_master_positions.json",
        },
        "common_failure_causes_top5": top_failure_causes,
        "sections": sections_payload,
    }


# =============================================================================
# 9. 순백색(#FFFFFF) 대시보드 HTML 리포트 생성
# =============================================================================
def _fmt_num(val: Any, suffix: str = "", signed: bool = False, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    f = float(val)
    if signed:
        return f"{f:+.{digits}f}{suffix}"
    return f"{f:.{digits}f}{suffix}"


def _val_cls(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return "up" if float(val) > 0 else ("down" if float(val) < 0 else "")


def _render_top10_table(df: pd.DataFrame, is_success_table: bool) -> str:
    if df.empty:
        return '<div class="empty-box">해당 데이터가 없습니다.</div>'
    rows_html: list[str] = []
    for idx, (_, r) in enumerate(df.iterrows(), start=1):
        ret_col = r.get("opt_net_ret_pct", np.nan)
        t2_v = _fmt_num(r.get("t2_vol_mult"), "x", digits=1)
        bgap = _fmt_num(r.get("box_gap_pct"), "%", signed=True, digits=1)
        d120 = _fmt_num(r.get("disp120_pct"), "%", signed=True, digits=1)
        ogap = _fmt_num(r.get("overnight_gap_pct"), "%", signed=True, digits=1)
        sig_d = pd.Timestamp(r["signal_date"]).strftime("%Y-%m-%d")
        ent_d = pd.Timestamp(r["entry_date"]).strftime("%Y-%m-%d")
        badge = '<span class="pill-ok">성공</span>' if is_success_table else '<span class="pill-fail">실패</span>'
        rows_html.append(
            f"<tr>"
            f"<td class='ctr bold'>{idx}</td>"
            f"<td class='ctr'>{badge}</td>"
            f"<td class='bold'>{html_lib.escape(str(r['name']))}<div class='sub'>{html_lib.escape(str(r['ticker']))} · {html_lib.escape(str(r['market']))}</div></td>"
            f"<td class='ctr'>{sig_d}<div class='sub'>진입 {ent_d}</div></td>"
            f"<td class='num'>{int(round(float(r['entry_price']))):,}원<div class='sub'>UP {int(round(float(r['box_top']))):,}원</div></td>"
            f"<td class='num up bold'>{_fmt_num(r['mfe_pct'], '%', signed=True, digits=1)}<div class='sub'>{_fmt_num(r['mfe_weeks'], '주', digits=1)}</div></td>"
            f"<td class='num down'>{_fmt_num(r['mae_pct'], '%', signed=True, digits=1)}<div class='sub'>{_fmt_num(r['mae_weeks'], '주', digits=1)}</div></td>"
            f"<td class='num bold {_val_cls(ret_col)}'>{_fmt_num(ret_col, '%', signed=True, digits=1)}<div class='sub'>{html_lib.escape(str(r.get('opt_exit_reason', '')))}</div></td>"
            f"<td class='num'>{bgap} / {d120}<div class='sub'>2봉전 {t2_v} · 갭 {ogap}</div></td>"
            f"<td class='ctr'>{html_lib.escape(str(r['market_regime_label']))}</td>"
            f"</tr>"
        )
    return (
        "<div class='table-wrap'><table>"
        "<thead><tr>"
        "<th>순위</th><th>구분</th><th>종목</th><th>신호/진입일</th><th>진입가 / UP</th>"
        "<th>MFE (도달주)</th><th>MAE (도달주)</th><th>최적1안 순수익</th>"
        "<th>UP이격 / MA120이격</th><th>시장국면</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def render_backtest_analysis_html(
    *,
    signals_df: pd.DataFrame,
    section_results: dict[str, dict[str, Any]],
    top_failure_causes: list[dict[str, Any]],
    meta: dict[str, Any],
    mfe_mae_chart_b64: str,
    equity_chart_b64: str,
) -> str:
    """순백색(#FFFFFF) 대시보드 스타일의 전수 백테스트 분석 HTML 리포트 생성."""
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    total_cnt = len(signals_df)
    total_succ = int(signals_df["is_success"].sum()) if not signals_df.empty else 0
    total_wr = (total_succ / total_cnt * 100.0) if total_cnt > 0 else 0.0

    # 섹션별 최적 1안 요약 카드
    opt_cards_html: list[str] = []
    for sec in SECTION_ORDER:
        sres = section_results[sec]
        rule: ExitRuleSpec = sres["optimal_rule"]
        om = sres["optimal_metrics"]
        bm = sres["baseline_row"]
        opt_cards_html.append(
            f"""
            <div class="opt-card">
              <div class="opt-head">
                <span class="sec-tag">{html_lib.escape(SECTION_LABELS[sec])}</span>
                <span class="opt-cat">{html_lib.escape(rule.category)}</span>
              </div>
              <div class="opt-rule">{html_lib.escape(rule.label)}</div>
              <div class="opt-metrics">
                <div><span class="m-lbl">승률</span><strong>{om['win_rate_pct']:.1f}%</strong></div>
                <div><span class="m-lbl">평균/기대값</span><strong class="{_val_cls(om['expectancy_pct'])}">{om['expectancy_pct']:+.2f}%</strong></div>
                <div><span class="m-lbl">손익비</span><strong>{om['payoff_ratio']:.2f}</strong></div>
                <div><span class="m-lbl">Profit Factor</span><strong class="up">{om['profit_factor']:.2f}</strong></div>
                <div><span class="m-lbl">포트 MDD(5분할)</span><strong class="down">{om['mdd_pct']:.2f}%</strong></div>
                <div><span class="m-lbl">최근3년 PF</span><strong>{om['recent3y_pf']:.2f} ({om['recent3y_trades']}건)</strong></div>
              </div>
              <div class="opt-base">
                기존 기준선 대비: PF {bm['profit_factor']:.2f} → <strong>{om['profit_factor']:.2f}</strong> ·
                MDD {bm['mdd_pct']:.2f}% → <strong>{om['mdd_pct']:.2f}%</strong> ·
                평균보유 {om['avg_hold_weeks']:.1f}주
              </div>
            </div>
            """
        )

    # 공통 실패 원인 TOP 5 테이블
    fail_rows_html: list[str] = []
    for item in top_failure_causes:
        fail_rows_html.append(
            f"<tr>"
            f"<td class='ctr bold'>TOP {item['rank']}</td>"
            f"<td class='bold'>{html_lib.escape(item['cause'])}<div class='sub'>{html_lib.escape(item['description'])}</div></td>"
            f"<td class='num'>{item['sample_count']}건 ({item['fail_count']}건 실패)</td>"
            f"<td class='num down bold'>{item['fail_rate_pct']:.1f}%</td>"
            f"<td class='num down'>+{item['lift_pp']:.1f}%p</td>"
            f"<td class='num'>{item['fail_share_pct']:.1f}%</td>"
            f"<td class='num down'>{item['avg_mae_pct']:.1f}%</td>"
            f"</tr>"
        )

    # 섹션별 상세 탭 패널
    sec_panels_html: list[str] = []
    for sec in SECTION_ORDER:
        sres = section_results[sec]
        sec_df = sres["sec_df"]
        cmp_df: pd.DataFrame = sres["comparison_df"]
        sum_df: pd.DataFrame = sres["summary_df"]
        opt_id = sres["optimal_rule"].rule_id
        base_id = sres["baseline_row"]["rule_id"]

        # 1) 성공 vs 실패 비교표
        cmp_rows: list[str] = []
        for _, cr in cmp_df.iterrows():
            cmp_rows.append(
                f"<tr>"
                f"<td class='bold'>{html_lib.escape(str(cr['metric_label']))}</td>"
                f"<td class='num up'>{_fmt_num(cr['succ_mean'])}</td>"
                f"<td class='num up'>{_fmt_num(cr['succ_median'])}</td>"
                f"<td class='num down'>{_fmt_num(cr['fail_mean'])}</td>"
                f"<td class='num down'>{_fmt_num(cr['fail_median'])}</td>"
                f"<td class='num bold {_val_cls(cr['diff_mean'])}'>{_fmt_num(cr['diff_mean'], signed=True)}</td>"
                f"</tr>"
            )

        # 2) 청산 전략별 성과표: Baseline + 각 카테고리별 상위 대표 전략(최대 25행)
        picked_ids: list[str] = [base_id, opt_id]
        for cat in ("A_FIXED", "B_STRUCTURE", "C_PARTIAL_TRAIL", "D_TIME_STOP"):
            cat_top = sum_df[sum_df["category"] == cat].head(6)["rule_id"].tolist()
            for rid in cat_top:
                if rid not in picked_ids:
                    picked_ids.append(rid)
        disp_sum = sum_df[sum_df["rule_id"].isin(picked_ids)].copy()
        disp_sum["_ord"] = disp_sum["rule_id"].apply(
            lambda x: 0 if x == opt_id else (1 if x == base_id else 2)
        )
        disp_sum = disp_sum.sort_values(["_ord", "composite_score"], ascending=[True, False])

        strat_rows: list[str] = []
        for _, sr in disp_sum.iterrows():
            is_opt = sr["rule_id"] == opt_id
            is_base = sr["rule_id"] == base_id
            tr_cls = "row-opt" if is_opt else ("row-base" if is_base else "")
            tag = (
                "<span class='pill-opt'>★ 최적 1안</span> "
                if is_opt
                else ("<span class='pill-base'>기존 기준</span> " if is_base else "")
            )
            strat_rows.append(
                f"<tr class='{tr_cls}'>"
                f"<td>{tag}{html_lib.escape(str(sr['label']))}</td>"
                f"<td class='ctr'>{html_lib.escape(str(sr['category']))}</td>"
                f"<td class='num'>{sr['win_rate_pct']:.1f}%</td>"
                f"<td class='num bold {_val_cls(sr['avg_ret_pct'])}'>{sr['avg_ret_pct']:+.2f}%</td>"
                f"<td class='num {_val_cls(sr['median_ret_pct'])}'>{sr['median_ret_pct']:+.2f}%</td>"
                f"<td class='num'>{sr['payoff_ratio']:.2f}</td>"
                f"<td class='num bold up'>{sr['profit_factor']:.2f}</td>"
                f"<td class='num down'>{sr['mdd_pct']:.2f}%</td>"
                f"<td class='num bold {_val_cls(sr['expectancy_pct'])}'>{sr['expectancy_pct']:+.2f}%</td>"
                f"<td class='num'>{sr['avg_hold_weeks']:.1f}주</td>"
                f"<td class='num'>{sr['recent3y_pf']:.2f} / {sr['recent3y_avg_ret_pct']:+.1f}%</td>"
                f"</tr>"
            )

        # 3) 대표 성공 TOP 10 / 대표 실패 TOP 10
        opt_tr = sres["trade_results"][opt_id]
        merged = sec_df.reset_index(drop=True).copy()
        merged["opt_net_ret_pct"] = opt_tr["net_ret_pct"].to_numpy()
        merged["opt_exit_reason"] = opt_tr["exit_reason"].to_numpy()

        top10_succ = (
            merged[merged["is_success"]]
            .sort_values(["mfe_pct", "opt_net_ret_pct"], ascending=[False, False])
            .head(10)
        )
        top10_fail = (
            merged[~merged["is_success"]]
            .sort_values(["mae_pct", "opt_net_ret_pct"], ascending=[True, True])
            .head(10)
        )

        succ_cnt = int(sec_df["is_success"].sum())
        fail_cnt = len(sec_df) - succ_cnt
        succ_pct = (succ_cnt / len(sec_df) * 100.0) if len(sec_df) > 0 else 0.0

        sec_panels_html.append(
            f"""
            <section class="panel sec-panel" id="panel_{sec}">
              <div class="sec-head">
                <h2>{html_lib.escape(SECTION_LABELS[sec])}</h2>
                <div class="sec-sub">총 {len(sec_df)}건 · 경로성공 {succ_cnt}건 ({succ_pct:.1f}%) · 실패 {fail_cnt}건 ({100.0 - succ_pct:.1f}%)</div>
              </div>

              <h3>1) 성공 사례 vs 실패 사례 평균·중앙값 비교표</h3>
              <div class="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>비교 지표</th><th>성공 평균</th><th>성공 중앙값</th>
                      <th>실패 평균</th><th>실패 중앙값</th><th>평균 차이 (성공-실패)</th>
                    </tr>
                  </thead>
                  <tbody>{''.join(cmp_rows)}</tbody>
                </table>
              </div>

              <h3>2) 청산 전략군 (A 고정 · B 구조 · C 분할/트레일 · D 시간손절) 성과 비교표</h3>
              <div class="note-line">왕복 거래비용 0.30% 반영 · 익영업일 시가 진입 · MDD는 5분할(종목당 20%) 시간순 복리 포트폴리오 기준 · 전체 {len(sum_df)}개 조합 중 핵심 상위 비교</div>
              <div class="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>청산 전략</th><th>유형</th><th>승률</th><th>평균 수익률</th><th>중앙값</th>
                      <th>손익비</th><th>PF</th><th>MDD(5분할)</th><th>기대값</th><th>평균보유</th><th>최근3년 PF/수익</th>
                    </tr>
                  </thead>
                  <tbody>{''.join(strat_rows)}</tbody>
                </table>
              </div>

              <h3>3) 대표 성공 TOP 10</h3>
              {_render_top10_table(top10_succ, True)}

              <h3>4) 대표 실패 TOP 10</h3>
              {_render_top10_table(top10_fail, False)}
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>주봉 박스상단 백데이터 전수 분석 및 최적 익절·손절 리포트</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --panel: #FFFFFF;
    --subbg: #F8FAFC;
    --border: #E2E8F0;
    --text: #111827;
    --muted: #475569;
    --up: #DC2626;
    --down: #2563EB;
    --ok: #059669;
    --warn: #D97706;
    --accent: #1D4ED8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: #FFFFFF; color: var(--text);
    font-family: "Malgun Gothic", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1480px; margin: 0 auto; background: #FFFFFF; }}
  header {{
    border-bottom: 2px solid #111827; padding-bottom: 14px; margin-bottom: 18px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 10px;
  }}
  h1 {{ margin: 0; font-size: 1.55rem; color: #111827; letter-spacing: -0.02em; }}
  h2 {{ margin: 0; font-size: 1.18rem; color: #111827; }}
  h3 {{ margin: 18px 0 8px 0; font-size: 0.98rem; color: #1E293B; }}
  .meta {{ font-size: 0.84rem; color: var(--muted); margin-top: 4px; }}
  .badge-clean {{
    font-size: 0.78rem; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
  }}

  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #FFFFFF; border: 1px solid var(--border); border-top: 3px solid #1D4ED8; border-radius: 8px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 0.78rem; color: var(--muted); }}
  .kpi-val {{ font-size: 1.32rem; font-weight: 800; margin-top: 3px; color: #111827; }}
  .kpi-sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 3px; }}

  .opt-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .opt-card {{
    background: #FFFFFF; border: 1px solid #CBD5E1; border-left: 5px solid #059669;
    border-radius: 10px; padding: 14px 16px;
  }}
  .opt-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .sec-tag {{ font-weight: 800; font-size: 0.92rem; color: #111827; }}
  .opt-cat {{ font-size: 0.72rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }}
  .opt-rule {{ font-size: 0.95rem; font-weight: 700; color: #065F46; margin-bottom: 10px; }}
  .opt-metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; background: #F8FAFC; padding: 9px 10px; border-radius: 8px; border: 1px solid #E2E8F0; }}
  .m-lbl {{ display: block; font-size: 0.72rem; color: var(--muted); }}
  .opt-metrics strong {{ font-size: 0.95rem; }}
  .opt-base {{ font-size: 0.78rem; color: var(--muted); margin-top: 8px; }}

  .panel {{
    background: #FFFFFF; border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 18px;
  }}
  .sec-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    padding-bottom: 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
  }}
  .sec-sub {{ font-size: 0.84rem; color: var(--muted); font-weight: 600; }}
  .note-line {{ font-size: 0.79rem; color: var(--muted); margin-bottom: 8px; }}

  .chart-box {{ margin: 12px 0; text-align: center; background: #FFFFFF; }}
  .chart-box img {{ width: 100%; max-width: 1360px; height: auto; border: 1px solid var(--border); border-radius: 8px; background: #FFFFFF; }}

  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .tab-btn {{
    background: #FFFFFF; color: #1E293B; border: 1px solid #CBD5E1; border-radius: 8px;
    padding: 8px 14px; font-size: 0.85rem; font-weight: 700; cursor: pointer;
  }}
  .tab-btn.active {{ background: #1D4ED8; color: #FFFFFF; border-color: #1D4ED8; }}
  .hidden {{ display: none; }}

  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; min-width: 860px; background: #FFFFFF; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ background: #F8FAFC; color: #334155; font-weight: 700; text-align: center; border-top: 1px solid #CBD5E1; }}
  tr:hover td {{ background: #F8FAFC; }}
  tr.row-opt td {{ background: #ECFDF5; font-weight: 600; }}
  tr.row-base td {{ background: #FEFCE8; }}

  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .ctr {{ text-align: center; }}
  .bold {{ font-weight: 700; }}
  .sub {{ font-size: 0.73rem; color: var(--muted); font-weight: 400; margin-top: 2px; }}
  .up {{ color: var(--up); }}
  .down {{ color: var(--down); }}
  .pill-opt {{ background: #059669; color: #FFFFFF; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
  .pill-base {{ background: #D97706; color: #FFFFFF; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
  .pill-ok {{ background: #FEE2E2; color: #B91C1C; padding: 2px 7px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill-fail {{ background: #DBEAFE; color: #1D4ED8; padding: 2px 7px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .empty-box {{ padding: 20px; text-align: center; color: var(--muted); background: #F8FAFC; border-radius: 8px; }}
  footer {{ text-align: center; font-size: 0.78rem; color: var(--muted); margin-top: 20px; padding-top: 12px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>주봉 박스상단 백데이터 전수 분석 및 최적 익절·손절 리포트</h1>
      <div class="meta">
        분석 기간: {html_lib.escape(meta['signal_min_date'])} ~ {html_lib.escape(meta['signal_max_date'])} (일봉 추적 ~{html_lib.escape(meta['daily_max_date'])}) ·
        진입 기준: 익영업일 시가 (0봉 오차·미래참조 차단) · 최대 보유 20주(100거래일) · 왕복비용 0.30% · 생성 {now_str}
      </div>
    </div>
    <span class="badge-clean">순백색 #FFFFFF 분석 대시보드</span>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">전수 분석 총 포착 건수</div>
      <div class="kpi-val">{total_cnt:,}건</div>
      <div class="kpi-sub">유니버스 {meta['universe_count']:,}종목 · 일봉 커버리지 {meta['daily_coverage_tickers']}/{meta['signaled_unique_tickers']} (100%)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">전체 경로 성공률 (손절전 +15%↑)</div>
      <div class="kpi-val up">{total_wr:.1f}%</div>
      <div class="kpi-sub">성공 {total_succ:,}건 / 실패 {total_cnt - total_succ:,}건</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">섹션별 표본 구성</div>
      <div class="kpi-val">S1 {len(section_results[STRATEGY_SECTION1]['sec_df'])} · S2 {len(section_results[STRATEGY_SECTION2]['sec_df'])} · S3 {len(section_results[STRATEGY_SECTION3]['sec_df'])}</div>
      <div class="kpi-sub">최근 3년({html_lib.escape(meta['recent_3y_cutoff'])}~) 별도 안정성 검증 포함</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">API·가상매매 설정 저장</div>
      <div class="kpi-val" style="font-size:1.0rem;">config/optimal_trading_rules.json</div>
      <div class="kpi-sub">왕복 거래비용 0.30% · 보수적 손절우선 체결</div>
    </div>
  </div>

  <div class="opt-grid">
    {''.join(opt_cards_html)}
  </div>

  <section class="panel">
    <div class="sec-head">
      <h2>시각화 요약: MFE vs MAE 분포 및 누적 자산곡선 비교</h2>
      <div class="sec-sub">순백색(#FFFFFF) 고대비 차트</div>
    </div>
    <div class="chart-box"><img src="data:image/png;base64,{mfe_mae_chart_b64}" alt="MFE vs MAE"></div>
    <div class="chart-box"><img src="data:image/png;base64,{equity_chart_b64}" alt="Equity Curve Comparison"></div>
  </section>

  <section class="panel">
    <div class="sec-head">
      <h2>공통 실패 원인 TOP 5 (전 섹션 전수 실증)</h2>
      <div class="sec-sub">기준 전체 실패율 {100.0 - total_wr:.1f}% 대비 위험 상승폭(Lift) 및 발생 비중 기준</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>순위</th><th>공통 실패 원인</th><th>해당 표본(실패건수)</th>
            <th>실패율</th><th>기준대비 상승</th><th>전체 실패 중 비중</th><th>평균 MAE</th>
          </tr>
        </thead>
        <tbody>{''.join(fail_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('all', this)">전체 섹션 보기</button>
    <button class="tab-btn" onclick="showTab('panel_{STRATEGY_SECTION1}', this)">섹션 1 · 1차 주봉 돌파</button>
    <button class="tab-btn" onclick="showTab('panel_{STRATEGY_SECTION2}', this)">섹션 2 · 일봉 눌림 (모드 A)</button>
    <button class="tab-btn" onclick="showTab('panel_{STRATEGY_SECTION3}', this)">섹션 3 · 주봉 눌림 (모드 B)</button>
  </div>

  {''.join(sec_panels_html)}

  <footer>weekly_box_master 과거 백데이터 전수 분석 · 기존 data_cache 재사용 · 신규 모듈 weekly_backtest_analyzer.py</footer>
</div>
<script>
  function showTab(target, btn) {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    document.querySelectorAll('.sec-panel').forEach(p => {{
      if (target === 'all' || p.id === target) p.classList.remove('hidden');
      else p.classList.add('hidden');
    }});
  }}
</script>
</body>
</html>
"""


# =============================================================================
# 10. 통합 실행 오케스트레이터 & CLI
# =============================================================================
def run_full_backtest_analysis(
    *,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    html_out_path: Path = ANALYSIS_HTML_PATH,
    json_out_path: Path = OPTIMAL_RULES_JSON_PATH,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    round_trip_cost: float = ROUND_TRIP_COST,
) -> dict[str, Any]:
    """전수 추출 -> 성공/실패 분석 -> A/B/C/D 청산 백테스트 -> HTML & JSON 저장 일괄 실행."""
    t_start = time.perf_counter()
    signals_df, daily_arr_map, meta = extract_all_historical_signals(
        config=config,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )

    top_failure_causes = extract_top_failure_causes(signals_df)
    section_results: dict[str, dict[str, Any]] = {}

    for sec in SECTION_ORDER:
        sec_df = signals_df[signals_df["section"] == sec].sort_values(
            ["entry_date", "ticker"]
        ).reset_index(drop=True)
        rules = build_exit_rule_grid(sec)
        rules_by_id = {r.rule_id: r for r in rules}
        summary_df, trade_results = evaluate_rules_for_section(
            sec_df=sec_df,
            daily_arr_map=daily_arr_map,
            rules=rules,
            recent_3y_cutoff=meta["recent_3y_cutoff"],
            round_trip_cost=round_trip_cost,
        )
        opt_rule, opt_metrics = select_optimal_rule(summary_df, rules_by_id)
        base_rows = summary_df[summary_df["category"] == "BASELINE"]
        baseline_row = (
            base_rows.iloc[0].to_dict() if not base_rows.empty else summary_df.iloc[0].to_dict()
        )
        comp_df = build_success_failure_comparison(sec_df)

        section_results[sec] = {
            "sec_df": sec_df,
            "comparison_df": comp_df,
            "summary_df": summary_df,
            "trade_results": trade_results,
            "optimal_rule": opt_rule,
            "optimal_metrics": opt_metrics,
            "baseline_row": baseline_row,
        }

    # 차트 렌더링 & 리포트/JSON 저장
    mfe_b64 = render_mfe_mae_chart_b64(signals_df)
    eq_b64 = render_equity_comparison_chart_b64(section_results)
    html_str = render_backtest_analysis_html(
        signals_df=signals_df,
        section_results=section_results,
        top_failure_causes=top_failure_causes,
        meta=meta,
        mfe_mae_chart_b64=mfe_b64,
        equity_chart_b64=eq_b64,
    )

    html_out_path.parent.mkdir(parents=True, exist_ok=True)
    html_out_path.write_text(html_str, encoding="utf-8")

    json_payload = build_optimal_rules_json_payload(
        section_results=section_results,
        meta=meta,
        top_failure_causes=top_failure_causes,
    )
    json_out_path.parent.mkdir(parents=True, exist_ok=True)
    json_out_path.write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    return {
        "meta": meta,
        "signals_df": signals_df,
        "section_results": section_results,
        "top_failure_causes": top_failure_causes,
        "json_payload": json_payload,
        "html_path": html_out_path,
        "json_path": json_out_path,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="weekly_box_master 과거 백데이터 전수 분석 및 최적 익절·손절 규칙 도출"
    )
    parser.add_argument("--max-workers", type=int, default=PARQUET_LOAD_MAX_WORKERS)
    parser.add_argument("--html-out", type=Path, default=ANALYSIS_HTML_PATH)
    parser.add_argument("--json-out", type=Path, default=OPTIMAL_RULES_JSON_PATH)
    args = parser.parse_args()

    res = run_full_backtest_analysis(
        html_out_path=args.html_out,
        json_out_path=args.json_out,
        max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, args.max_workers)),
    )
    meta = res["meta"]
    print(
        f"[완료] 총 {len(res['signals_df'])}건 분석 ({meta['signal_min_date']} ~ {meta['signal_max_date']}, "
        f"소요 {res['elapsed_sec']}s)"
    )
    for sec in SECTION_ORDER:
        sres = res["section_results"][sec]
        om = sres["optimal_metrics"]
        bm = sres["baseline_row"]
        print(
            f"  - {SECTION_LABELS[sec]} ({om['trades']}건): {sres['optimal_rule'].label} | "
            f"승률 {om['win_rate_pct']}% · 평균 {om['avg_ret_pct']:+.2f}% · 손익비 {om['payoff_ratio']} · "
            f"PF {om['profit_factor']} (기존 {bm['profit_factor']}) · MDD {om['mdd_pct']}% (기존 {bm['mdd_pct']}%) · "
            f"최근3년 PF {om['recent3y_pf']}"
        )
    print(f"  - HTML 리포트: {res['html_path']}")
    print(f"  - JSON 설정:   {res['json_path']}")


if __name__ == "__main__":
    main()
