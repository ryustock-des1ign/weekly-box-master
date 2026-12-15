"""가상매매 엔진(weekly_paper_trader.py), 브로커 어댑터(broker_adapter.py), 무창 실행기 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from broker_adapter import (
    KiwoomApiAdapter,
    LiveOrderBlockedError,
    OrderRequest,
    PaperBrokerAdapter,
    create_broker_adapter,
)
from config import (
    PROJECT_ROOT,
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
)
import weekly_paper_trader as wpt


def _make_trader() -> wpt.WeeklyPaperTrader:
    cfg = wpt.load_paper_trading_config()
    return wpt.WeeklyPaperTrader(cfg)


def test_15m_2slot_allocation_and_no_duplicate_ticker():
    """전략 배정 총액 1,500만 원 / 종목당 750만 원(50%) / 최대 2종목 제한 및 중복 진입 차단 검증."""
    trader = _make_trader()
    assert trader.cfg.initial_capital_krw == 15_000_000
    assert trader.cfg.position_weight_pct == pytest.approx(50.0)
    assert trader.cfg.slot_budget_krw == 7_500_000
    assert trader.cfg.max_concurrent_positions == 2

    # 4개 종목 동시 신호 + 000001 중복 신호 -> 최대 2종목만 체결
    tickers = [f"00000{i}" for i in range(1, 5)]
    bars = {
        t: {"open": 10000.0, "high": 10200.0, "low": 9900.0, "close": 10100.0, "is_week_end": False}
        for t in tickers
    }
    sigs = [
        {
            "section": STRATEGY_SECTION1,
            "ticker": t,
            "name": f"종목{idx}",
            "market": "KOSPI",
            "signal_date": "2026-01-02",
            "signal_close": 10000.0,
            "box_top": 9200.0,
            "score": 80 - idx,
        }
        for idx, t in enumerate(tickers)
    ]
    # 중복 종목 추가
    sigs.append(dict(sigs[0], section=STRATEGY_SECTION2, score=99))

    ev = trader.process_trading_day("2026-01-05", bars, sigs)
    assert len(ev["new_entries"]) == 2
    assert len(trader.positions) == 2
    assert "000003" not in trader.positions  # 3번째 종목은 2종목 한도 초과로 미진입

    # 종목당 약 750만 원(매수수수료 0.05% 포함 <= 7,500,000원), 합계 <= 15,000,000원 확인
    total_invested = 0
    for pos in trader.positions.values():
        invested = int(round(pos.initial_qty * pos.entry_price)) + pos.buy_fee_total_krw
        assert 7_400_000 <= invested <= 7_500_000
        total_invested += invested
    assert total_invested <= 15_000_000

    # 익일 이미 보유 중인 000001 재신호 -> 중복 진입 차단 확인
    ev2 = trader.process_trading_day(
        "2026-01-06",
        bars,
        [dict(sigs[0], signal_date="2026-01-05")],
    )
    assert len(ev2["new_entries"]) == 0
    assert len(trader.positions) == 2


def test_opening_gap_filter_plus3_and_minus1_5_skipped():
    """시가 갭 필터(+3.0% 이상 / -1.5% 이하) 보류(GAP_SKIPPED) 및 정상 범위 진입 검증."""
    trader = _make_trader()
    bars = {
        "000100": {"open": 10300.0, "high": 10400.0, "low": 10100.0, "close": 10200.0, "is_week_end": False},  # +3.0% 보류
        "000200": {"open": 9850.0, "high": 9900.0, "low": 9700.0, "close": 9800.0, "is_week_end": False},     # -1.5% 보류
        "000300": {"open": 10120.0, "high": 10300.0, "low": 10050.0, "close": 10200.0, "is_week_end": False},  # +1.2% 통과
    }
    sigs = [
        {"section": STRATEGY_SECTION1, "ticker": "000100", "name": "갭상승종목", "market": "KOSPI", "signal_date": "2026-01-02", "signal_close": 10000.0, "box_top": 9000.0, "score": 90},
        {"section": STRATEGY_SECTION1, "ticker": "000200", "name": "갭하락종목", "market": "KOSDAQ", "signal_date": "2026-01-02", "signal_close": 10000.0, "box_top": 9000.0, "score": 85},
        {"section": STRATEGY_SECTION1, "ticker": "000300", "name": "정상종목", "market": "KOSPI", "signal_date": "2026-01-02", "signal_close": 10000.0, "box_top": 9000.0, "score": 80},
    ]

    ev = trader.process_trading_day("2026-01-05", bars, sigs)
    assert len(ev["new_entries"]) == 1
    assert ev["new_entries"][0]["ticker"] == "000300"
    assert len(ev["gap_skipped"]) == 2
    skipped_codes = {g["ticker"]: g for g in ev["gap_skipped"]}
    assert skipped_codes["000100"]["status"] == "GAP_SKIPPED"
    assert skipped_codes["000200"]["status"] == "GAP_SKIPPED"
    assert "추격 방지" in skipped_codes["000100"]["reason"]
    assert "약세 회피" in skipped_codes["000200"]["reason"]


def test_section1_partial_tp15_then_remaining_weekly_up_exit():
    """섹션 1: +15% 50% 분할익절 -> 주중 UP 이탈 버팀 -> 주봉 마감 UP 이탈 시 잔여 50% 청산 + 원장 0원 오차 검증."""
    trader = _make_trader()
    sig = [
        {
            "section": STRATEGY_SECTION1,
            "ticker": "100001",
            "name": "돌파테스트",
            "market": "KOSPI",
            "signal_date": "2026-01-02",
            "signal_close": 10000.0,
            "box_top": 9500.0,
            "score": 85,
        }
    ]

    # Day 1 (월): 시가 10,000 진입 -> 장중 +15%(11,500) 도달 -> 50% 분할익절!
    ev1 = trader.process_trading_day(
        "2026-01-05",
        {"100001": {"open": 10000.0, "high": 11600.0, "low": 9950.0, "close": 11400.0, "is_week_end": False}},
        sig,
    )
    assert len(ev1["new_entries"]) == 1
    assert len(ev1["exits"]) == 1
    assert "1차분할익절" in ev1["exits"][0]["청산사유"]
    assert "100001" in trader.positions
    pos = trader.positions["100001"]
    assert pos.partial_tp_done is True
    assert pos.remaining_weight == pytest.approx(0.5, abs=0.01)

    # Day 2 (화, 주중): 종가 9,300 < UP(9,500)이지만 주봉 마감이 아니므로 보유 유지!
    ev2 = trader.process_trading_day(
        "2026-01-06",
        {"100001": {"open": 10200.0, "high": 10300.0, "low": 9200.0, "close": 9300.0, "is_week_end": False}},
    )
    assert len(ev2["exits"]) == 0
    assert "100001" in trader.positions

    # Day 3 (금, 주봉 마감): 종가 9,200 < UP(9,500) -> 잔여 50% 전량 청산!
    ev3 = trader.process_trading_day(
        "2026-01-09",
        {"100001": {"open": 9400.0, "high": 9450.0, "low": 9100.0, "close": 9200.0, "is_week_end": True}},
    )
    assert len(ev3["exits"]) == 1
    assert ev3["exits"][0]["청산사유"] == "잔여주봉UP이탈청산"
    assert "100001" not in trader.positions

    # 정확 원화 회계 정합성: 포지션 0개일 때 현금 == 초기원금 + 원장 순손익 합계 (±0원!)
    ledger_pnl_sum = sum(int(r["원화순손익(원)"]) for r in trader.ledger_rows)
    assert trader.cash_krw == trader.cfg.initial_capital_krw + ledger_pnl_sum
    assert trader.realized_pnl_krw == ledger_pnl_sum


def test_time_stop_8w_section2_and_12w_section1():
    """섹션 2(8주 < 0% 시간손절) 및 섹션 1(12주 < +3% 시간손절) 정확 작동 검증."""
    trader = _make_trader()
    sigs = [
        {
            "section": STRATEGY_SECTION2,
            "ticker": "200001",
            "name": "일봉눌림횡보",
            "market": "KOSPI",
            "signal_date": "2026-01-02",
            "signal_close": 10000.0,
            "box_top": 9000.0,
            "score": 80,
        },
        {
            "section": STRATEGY_SECTION1,
            "ticker": "100002",
            "name": "돌파횡보",
            "market": "KOSPI",
            "signal_date": "2026-01-02",
            "signal_close": 10000.0,
            "box_top": 9000.0,
            "score": 80,
        },
    ]

    dates = pd.bdate_range("2026-01-05", periods=65)
    s2_exit_day = None
    s1_exit_day = None
    for idx, dt in enumerate(dates, start=1):
        d_str = dt.strftime("%Y-%m-%d")
        is_wk = (idx % 5 == 0)
        bars = {
            # 섹션2: -1% 수준 횡보 (UP 9000은 미이탈, 8주=40거래일 시점 < 0% -> 시간손절)
            "200001": {
                "open": 10000.0 if idx == 1 else 9900.0,
                "high": 10100.0,
                "low": 9800.0,
                "close": 9900.0,
                "is_week_end": is_wk,
            },
            # 섹션1: +1% 수준 횡보 (UP 9000 미이탈, +15% 미달, 12주=60거래일 시점 < +3% -> 시간손절)
            "100002": {
                "open": 10000.0 if idx == 1 else 10100.0,
                "high": 10200.0,
                "low": 9950.0,
                "close": 10100.0,
                "is_week_end": is_wk,
            },
        }
        ev = trader.process_trading_day(d_str, bars, sigs if idx == 1 else None)
        for ex in ev["exits"]:
            if ex["종목코드"] == "200001":
                s2_exit_day = (idx, ex["청산사유"])
            if ex["종목코드"] == "100002":
                s1_exit_day = (idx, ex["청산사유"])

    assert s2_exit_day == (40, "시간손절(8주<0%)")
    assert s1_exit_day == (60, "시간손절(12주<3%)")
    assert len(trader.positions) == 0
    ledger_pnl_sum = sum(int(r["원화순손익(원)"]) for r in trader.ledger_rows)
    assert trader.cash_krw == trader.cfg.initial_capital_krw + ledger_pnl_sum


def test_ledger_balance_reconciliation_and_state_roundtrip(tmp_path: Path):
    """섹션 3 익절(+30%) + JSON/CSV 저장·복원 왕복 정합성 + 순백색 HTML 리포트 검증."""
    trader = _make_trader()
    sig = [
        {
            "section": STRATEGY_SECTION3,
            "ticker": "300001",
            "name": "주봉눌림익절",
            "market": "KOSDAQ",
            "signal_date": "2026-01-02",
            "signal_close": 20000.0,
            "box_top": 18000.0,
            "score": 88,
        }
    ]
    trader.process_trading_day(
        "2026-01-05",
        {"300001": {"open": 20000.0, "high": 21000.0, "low": 19800.0, "close": 20800.0, "is_week_end": False}},
        sig,
    )
    ev = trader.process_trading_day(
        "2026-01-06",
        {"300001": {"open": 21000.0, "high": 26500.0, "low": 20900.0, "close": 26000.0, "is_week_end": False}},
    )
    assert len(ev["exits"]) == 1
    assert ev["exits"][0]["청산사유"] == "목표익절(+30%)"
    assert ev["exits"][0]["순수익률(%)"] == pytest.approx(29.61, abs=0.1)

    p_path = tmp_path / "paper_positions.json"
    l_path = tmp_path / "paper_ledger_weekly.csv"
    trader.save_state(positions_path=p_path, ledger_path=l_path)

    reloaded = _make_trader()
    assert reloaded.load_state(positions_path=p_path, ledger_path=l_path) is True
    assert reloaded.cash_krw == trader.cash_krw
    assert reloaded.realized_pnl_krw == trader.realized_pnl_krw
    assert len(reloaded.ledger_rows) == 1
    assert reloaded.ledger_rows[0]["누적가상자산(원)"] == trader.cash_krw

    html_str = wpt.render_paper_dashboard_html(reloaded)
    assert "background: #FFFFFF" in html_str
    assert "주봉눌림익절" in html_str
    assert "목표익절(+30%)" in html_str


def test_broker_adapter_paper_and_kiwoom_safety_guard():
    """PaperBrokerAdapter 비용 분할(0.05%/0.25%) 및 KiwoomApiAdapter 실주문 하드 차단 검증."""
    paper = create_broker_adapter("paper", buy_cost_pct=0.05, sell_cost_pct=0.25)
    assert isinstance(paper, PaperBrokerAdapter)
    buy_fill = paper.place_order(
        OrderRequest("005930", "삼성전자", "BUY", 100, 10000.0, "MARKET_OPEN", "테스트", STRATEGY_SECTION1, "2026-01-05")
    )
    assert buy_fill.status == "FILLED"
    assert buy_fill.gross_amount_krw == 1_000_000
    assert buy_fill.fee_amount_krw == 500
    assert buy_fill.net_cash_delta_krw == -1_000_500

    sell_fill = paper.place_order(
        OrderRequest("005930", "삼성전자", "SELL", 100, 10000.0, "MARKET_CLOSE", "테스트", STRATEGY_SECTION1, "2026-01-06")
    )
    assert sell_fill.fee_amount_krw == 2500
    assert sell_fill.net_cash_delta_krw == 997_500  # 왕복 3,000원 = 정확히 0.30%

    # KiwoomApiAdapter: dry_run=True는 안전하게 차단, dry_run=False는 예외 발생
    kiwoom_dry = create_broker_adapter("kiwoom_api")
    assert isinstance(kiwoom_dry, KiwoomApiAdapter)
    dry_fill = kiwoom_dry.place_order(
        OrderRequest("005930", "삼성전자", "BUY", 10, 10000.0, "MARKET_OPEN", "테스트", STRATEGY_SECTION1, "2026-01-05")
    )
    assert dry_fill.status == "DRY_RUN"
    assert dry_fill.filled_qty == 0

    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter(dry_run=False)


def test_weekly_paper_silent_vbs_pure_ascii_crlf_and_clean_artifacts():
    """run_weekly_paper_silent.vbs 순수 ASCII+CRLF 규칙 및 초기화 산출물 검증."""
    vbs_path = PROJECT_ROOT / "run_weekly_paper_silent.vbs"
    assert vbs_path.exists()
    raw = vbs_path.read_bytes()
    assert all(b < 128 for b in raw), "run_weekly_paper_silent.vbs contains non-ASCII byte"
    assert b"\r\n" in raw, "run_weekly_paper_silent.vbs missing CRLF"
    assert b"\n" not in raw.replace(b"\r\n", b""), "run_weekly_paper_silent.vbs contains bare LF"
    text = raw.decode("ascii")
    assert "status_bar.hta" in text
    assert "Win32_Process" in text
    assert "weekly_paper_trader.py" in text

    # 초기화된 실제 운영 원장·포지션·전용 격리 장부·리포트 검증
    pos_path = PROJECT_ROOT / "data" / "paper_positions.json"
    mock_pos_path = PROJECT_ROOT / "logs" / "weekly_master_positions.json"
    led_path = PROJECT_ROOT / "logs" / "paper_ledger_weekly.csv"
    rep_path = PROJECT_ROOT / "reports" / "latest_weekly_paper_report.html"
    assert pos_path.exists() and mock_pos_path.exists() and led_path.exists() and rep_path.exists()

    pos_data = json.loads(pos_path.read_text(encoding="utf-8"))
    assert pos_data["account"]["initial_capital_krw"] == 15_000_000
    assert pos_data["account"]["max_slots"] == 2
    if str(pos_data.get("broker_mode", "paper")).startswith("kiwoom_mock"):
        assert pos_data["account"]["cash_krw"] >= 0
        assert pos_data["account"]["total_equity_krw"] >= 0
    else:
        assert pos_data["account"]["cash_krw"] == 15_000_000
        assert pos_data["positions"] == []
    assert pos_data["live_order_blocked"] is True

    mock_pos_data = json.loads(mock_pos_path.read_text(encoding="utf-8"))
    assert mock_pos_data["strategy_id"] == "weekly_box_master"
    assert mock_pos_data["mode"] == "MOCK"
    assert mock_pos_data["base_url"] == "https://mockapi.kiwoom.com"
    assert mock_pos_data["budget_policy"]["strategy_budget_krw"] == 15_000_000
    assert mock_pos_data["budget_policy"]["per_stock_budget_krw"] == 7_500_000
    assert mock_pos_data["budget_policy"]["max_concurrent_positions"] == 2

    led_df = pd.read_csv(led_path, encoding="utf-8-sig")
    assert list(led_df.columns) == wpt.LEDGER_COLUMNS

    rep_html = rep_path.read_text(encoding="utf-8")
    assert "background: #FFFFFF" in rep_html
    assert "원" in rep_html
