"""신규 백데이터 전수 분석 및 청산 시뮬레이터(weekly_backtest_analyzer.py) 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import STRATEGY_SECTION1, STRATEGY_SECTION2, STRATEGY_SECTION3
import weekly_backtest_analyzer as wba


def _make_daily_df(rows: list[tuple[str, float, float, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df["trade_value"] = df["close"] * df["volume"]
    return df.set_index("date").sort_index()


def test_zero_lookahead_next_day_open_entry_and_mfe_mae():
    """신호 확정 종가 익영업일 시가 진입 및 MFE/MAE/도달주수 0봉 오차 검증."""
    ddf = _make_daily_df(
        [
            # 신호 확정 금요일 (진입 전 — MFE/MAE에 절대 포함되면 안 됨)
            ("2025-01-03", 9600, 15000, 9000, 10000, 100000),
            # 익영업일 월요일 시가 10,200원 진입 (day 1)
            ("2025-01-06", 10200, 10710, 9996, 10500, 120000),   # high +5%, low -2%
            ("2025-01-07", 10500, 11220, 9690, 11000, 110000),   # high +10%, low -5% (MAE before MFE)
            ("2025-01-08", 11000, 12240, 10800, 12000, 150000),  # high +20% (MFE, day 3)
            ("2025-01-09", 12000, 12100, 9180, 11500, 130000),   # low -10% (MAE after MFE, day 4)
            ("2025-01-10", 11500, 11800, 11200, 11730, 100000),  # close +15% (day 5)
        ]
    )
    darr = wba.prepare_daily_arrays(ddf)
    fwd = wba.compute_forward_path_metrics(
        daily_arr=darr,
        signal_date=pd.Timestamp("2025-01-03"),
        signal_close=10000.0,
        box_top=9500.0,
        max_hold_days=100,
    )
    assert fwd is not None
    assert fwd["entry_date"] == pd.Timestamp("2025-01-06")
    assert fwd["entry_price"] == pytest.approx(10200.0)
    assert fwd["overnight_gap_pct"] == pytest.approx(2.0)
    assert fwd["mfe_pct"] == pytest.approx(20.0)
    assert fwd["mfe_days"] == 3
    assert fwd["mae_pct"] == pytest.approx(-10.0)
    assert fwd["mae_days"] == 4
    assert fwd["mae_before_mfe_pct"] == pytest.approx(-5.0)
    assert fwd["is_success"] is True


def test_conservative_intraday_sl_priority_and_round_trip_cost():
    """동일 봉 내 TP/SL 동시 터치 시 보수적 손절 우선 + 왕복비용 0.30% + 부동소수점 경계 검증."""
    # 케이스 1: Day 2에 +20% TP(12,000)와 -10% SL(9,000) 동시 도달 -> 보수적 SL 우선
    opens = np.array([10000.0, 10000.0])
    highs = np.array([10500.0, 12500.0])
    lows = np.array([9800.0, 8900.0])
    closes = np.array([10200.0, 11500.0])
    wk_ends = np.array([False, True])

    rule = wba.ExitRuleSpec(
        rule_id="TEST_FIXED",
        category="A_FIXED",
        label="TP+20/SL-10",
        stop_loss_type="fixed_pct",
        stop_loss_pct=-0.10,
        take_profit_pct=0.20,
    )
    res = wba.simulate_trade_exit(
        opens, highs, lows, closes, wk_ends,
        entry_price=10000.0,
        box_top=9200.0,
        rule=rule,
        round_trip_cost=0.003,
    )
    assert res["exit_reason"] == "FIXED_SL"
    assert res["gross_ret_pct"] == pytest.approx(-10.0, abs=1e-6)
    assert res["net_ret_pct"] == pytest.approx(-10.3, abs=1e-6)

    # 케이스 2: 부동소수점 경계 정확 TP 도달 (10000 * 1.10 = 11000.000000000002)
    opens2 = np.array([10000.0, 10200.0])
    highs2 = np.array([10300.0, 11000.0 * (1.0 - 1e-11)])
    lows2 = np.array([9900.0, 10100.0])
    closes2 = np.array([10200.0, 10900.0])
    rule_tp10 = wba.ExitRuleSpec(
        rule_id="TEST_TP10",
        category="A_FIXED",
        label="TP+10/SL-7",
        stop_loss_type="fixed_pct",
        stop_loss_pct=-0.07,
        take_profit_pct=0.10,
    )
    res2 = wba.simulate_trade_exit(
        opens2, highs2, lows2, closes2, wk_ends,
        entry_price=10000.0,
        box_top=9200.0,
        rule=rule_tp10,
        round_trip_cost=0.003,
    )
    assert res2["exit_reason"] == "TAKE_PROFIT"
    assert res2["net_ret_pct"] == pytest.approx(9.7, abs=1e-6)


def test_structure_stop_daily_vs_weekly_up_close_and_holiday_week_end():
    """일봉 UP 이탈 vs 주봉 UP 이탈 (금요일 휴장 시 목요일 주봉 확정 처리 포함) 정합성 검증."""
    # 2025-05-02(금) 휴장 가정 -> 2025-05-01(목)이 해당 주차 마지막 거래일(is_week_end=True)
    ddf = _make_daily_df(
        [
            ("2025-04-28", 10000, 10100, 9800, 9900, 100000),  # 월: 유지
            ("2025-04-29", 9900, 9950, 9100, 9200, 100000),    # 화: 일봉 종가 UP(9500) 이탈!
            ("2025-04-30", 9300, 9700, 9250, 9600, 100000),    # 수: 회복
            ("2025-05-01", 9600, 9900, 9550, 9800, 100000),    # 목(주말전 최종일): UP 상회 마감
            ("2025-05-05", 9800, 12100, 9750, 12000, 150000),  # 차주 월: +20% 익절 도달
        ]
    )
    darr = wba.prepare_daily_arrays(ddf)
    assert list(darr["is_week_end"]) == [False, False, False, True, True]

    rule_daily = wba.ExitRuleSpec(
        rule_id="B_DUP", category="B_STRUCTURE", label="Daily UP",
        stop_loss_type="daily_up_close", take_profit_pct=0.20,
    )
    rule_weekly = wba.ExitRuleSpec(
        rule_id="B_WUP", category="B_STRUCTURE", label="Weekly UP",
        stop_loss_type="weekly_up_close", take_profit_pct=0.20,
    )

    r_d = wba.simulate_trade_exit(
        darr["open"], darr["high"], darr["low"], darr["close"], darr["is_week_end"],
        entry_price=10000.0, box_top=9500.0, rule=rule_daily, round_trip_cost=0.003,
    )
    r_w = wba.simulate_trade_exit(
        darr["open"], darr["high"], darr["low"], darr["close"], darr["is_week_end"],
        entry_price=10000.0, box_top=9500.0, rule=rule_weekly, round_trip_cost=0.003,
    )
    assert r_d["exit_reason"] == "DAILY_UP_SL"
    assert r_d["hold_days"] == 2
    assert r_d["net_ret_pct"] == pytest.approx(-8.3, abs=1e-6)

    assert r_w["exit_reason"] == "TAKE_PROFIT"
    assert r_w["hold_days"] == 5
    assert r_w["net_ret_pct"] == pytest.approx(19.7, abs=1e-6)


def test_partial_take_profit_and_causal_trailing_stop():
    """분할 익절(1차 +15% 50%) 후 전일 고점 기준 트레일링 스탑(-10%) 미래참조 차단 검증."""
    # Day 1: 진입 10,000 -> 고가 11,600 (+15% 50% 익절 체결, 당일 peak_high=11,600 갱신)
    # Day 2: 고가 13,000, 저가 11,000 -> 전일 peak 11,600의 -10%는 10,440이므로 미이탈! (미래참조면 13000*0.9=11700에 오탐)
    # Day 3: 저가 11,600 -> 전일 peak 13,000의 -10%인 11,700 이탈 -> 잔여 50% 11,700(+17%) 청산!
    opens = np.array([10000.0, 11500.0, 12800.0])
    highs = np.array([11600.0, 13000.0, 12900.0])
    lows = np.array([9900.0, 11000.0, 11600.0])
    closes = np.array([11500.0, 12800.0, 11650.0])
    wk_ends = np.array([False, False, True])

    rule = wba.ExitRuleSpec(
        rule_id="C_PARTIAL",
        category="C_PARTIAL_TRAIL",
        label="+15% 50% / TR-10%",
        stop_loss_type="fixed_pct",
        stop_loss_pct=-0.10,
        partial_tp_pct=0.15,
        partial_tp_ratio=0.50,
        trailing_stop_pct=-0.10,
    )
    res = wba.simulate_trade_exit(
        opens, highs, lows, closes, wk_ends,
        entry_price=10000.0, box_top=9000.0, rule=rule, round_trip_cost=0.003,
    )
    assert res["partial_triggered"] is True
    assert res["exit_reason"] == "TRAIL_SL"
    assert res["hold_days"] == 3
    # 50% at +15% + 50% at +17% = gross +16.0%, net +15.7%
    assert res["gross_ret_pct"] == pytest.approx(16.0, abs=1e-6)
    assert res["net_ret_pct"] == pytest.approx(15.7, abs=1e-6)


def test_time_stop_exit_at_8w_and_12w():
    """시간 손절(8주 경과 시 수익 미달 청산) 정상 작동 검증."""
    n = 65
    opens = np.full(n, 10100.0)
    opens[0] = 10000.0
    highs = np.full(n, 10200.0)
    lows = np.full(n, 9950.0)
    closes = np.full(n, 10100.0)  # +1.0% 횡보 유지
    wk_ends = np.zeros(n, dtype=bool)
    wk_ends[4::5] = True

    rule_ts8_r3 = wba.ExitRuleSpec(
        rule_id="D_TS8_R3", category="D_TIME_STOP", label="TS8<3%",
        stop_loss_type="weekly_up_close", take_profit_pct=0.40,
        time_stop_weeks=8, time_stop_min_ret_pct=0.03,
    )
    rule_ts8_r0 = wba.ExitRuleSpec(
        rule_id="D_TS8_R0", category="D_TIME_STOP", label="TS8<0%",
        stop_loss_type="weekly_up_close", take_profit_pct=0.40,
        time_stop_weeks=8, time_stop_min_ret_pct=0.0,
    )

    r1 = wba.simulate_trade_exit(
        opens, highs, lows, closes, wk_ends,
        entry_price=10000.0, box_top=9500.0, rule=rule_ts8_r3, round_trip_cost=0.003,
    )
    r2 = wba.simulate_trade_exit(
        opens, highs, lows, closes, wk_ends,
        entry_price=10000.0, box_top=9500.0, rule=rule_ts8_r0, round_trip_cost=0.003,
    )
    assert r1["exit_reason"] == "TIME_STOP_8W"
    assert r1["hold_days"] == 40
    assert r1["net_ret_pct"] == pytest.approx(0.7, abs=1e-6)

    assert r2["exit_reason"] == "MAX_HOLD_20W"
    assert r2["hold_days"] == 65


def test_metrics_calculation_and_generated_artifacts():
    """성과 지표 계산 정확성 및 생성된 HTML/JSON 산출물 스키마 검증."""
    rets = np.array([20.0, -10.0, 10.0, -5.0])
    hdays = np.array([20, 10, 15, 5])
    m = wba.compute_strategy_metrics(rets, hdays)
    assert m["trades"] == 4
    assert m["win_rate_pct"] == pytest.approx(50.0)
    assert m["avg_ret_pct"] == pytest.approx(3.75)
    assert m["expectancy_pct"] == pytest.approx(3.75)
    assert m["profit_factor"] == pytest.approx(2.0)
    assert m["payoff_ratio"] == pytest.approx(2.0)
    assert m["mdd_pct"] < 0.0

    # 실제 생성된 산출물 검증
    json_path = Path(wba.OPTIMAL_RULES_JSON_PATH)
    html_path = Path(wba.ANALYSIS_HTML_PATH)
    assert json_path.exists(), f"JSON 파일이 없습니다: {json_path}"
    assert html_path.exists(), f"HTML 파일이 없습니다: {html_path}"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["analysis_meta"]["round_trip_cost_pct"] == pytest.approx(0.3)
    assert payload["analysis_meta"]["total_signals"] > 0
    assert len(payload["common_failure_causes_top5"]) == 5
    for sec in (STRATEGY_SECTION1, STRATEGY_SECTION2, STRATEGY_SECTION3):
        assert sec in payload["sections"]
        sec_obj = payload["sections"][sec]
        assert sec_obj["exit_rules"]["round_trip_cost_pct"] == pytest.approx(0.3)
        assert sec_obj["backtest_metrics_full"]["profit_factor"] > 1.0
        assert sec_obj["backtest_metrics_full"]["expectancy_pct"] > 0.0

    html_text = html_path.read_text(encoding="utf-8")
    assert "background: #FFFFFF" in html_text
    assert "공통 실패 원인 TOP 5" in html_text
    assert "대표 성공 TOP 10" in html_text
    assert "대표 실패 TOP 10" in html_text
    assert "data:image/png;base64," in html_text
