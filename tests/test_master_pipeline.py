"""weekly_box_master 통합 파이프라인 핵심 기능 단위 테스트."""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chart_renderer import (
    DEFAULT_LOOKBACK_WEEKS,
    _build_horizontal_segments,
    build_weekly_box_chart_figure,
    render_weekly_box_chart_b64,
)
from config import (
    DEFAULT_CONFIG,
    KST,
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
)
from engine_section1 import compute_kiwoom_box_top, generate_weekly_signals
from master_dashboard import (
    build_master_dashboard_html,
    classify_holding_status,
    compute_holding_stop_loss,
    evaluate_holdings,
    get_weekday_badges,
    is_krx_market_hours,
    load_holdings_csv,
)


def _make_sample_weekly(n: int = 160) -> pd.DataFrame:
    dates = pd.date_range("2023-01-06", periods=n, freq="W-FRI")
    base = np.linspace(10000, 15000, n)
    # 45주 신고가를 명확히 만들기 위한 스파이크
    base[50] = 20000
    highs = base * 1.03
    lows = base * 0.97
    opens = base * 0.99
    closes = base * 1.01
    vols = np.full(n, 500_000.0)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "fri_volume": np.full(n, 120_000.0),
            "trade_value": closes * vols,
            "trading_days": np.full(n, 5, dtype=int),
        },
        index=dates,
    )


def test_kiwoom_box_top_formula():
    wdf = _make_sample_weekly(160)
    bt = compute_kiwoom_box_top(wdf, period=45, r=2)
    # 50번 봉에서 신고가 발생 -> 45 - 2 = 43봉 뒤(93번 봉)에 해당 고가가 박스상단으로 확정
    assert pd.isna(bt.iloc[92])
    assert np.isclose(bt.iloc[93], wdf["high"].iloc[50])


def test_weekday_badges_mon_thu_vs_fri_vs_weekend():
    wed = datetime(2026, 12, 9, 14, 30, tzinfo=KST)  # 수요일
    b_wed = get_weekday_badges(wed)
    assert not b_wed["is_friday"]
    assert "예비 후보" in str(b_wed["sec1_text"])
    assert "오늘 14:30 실전 매수 판단 가능" in str(b_wed["sec2_text"])
    assert "예비 후보" in str(b_wed["sec3_text"])

    fri = datetime(2026, 12, 11, 14, 30, tzinfo=KST)  # 금요일
    b_fri = get_weekday_badges(fri)
    assert b_fri["is_friday"]
    assert "금요일 주봉 확정" in str(b_fri["sec1_text"])
    assert "오늘 14:30 실전 매수 판단 가능" in str(b_fri["sec2_text"])
    assert "금요일 주봉 확정" in str(b_fri["sec3_text"])

    sat = datetime(2026, 12, 12, 11, 0, tzinfo=KST)  # 토요일
    b_sat = get_weekday_badges(sat)
    assert b_sat["is_weekend"]
    assert not is_krx_market_hours(sat)
    assert is_krx_market_hours(wed)
    assert not is_krx_market_hours(datetime(2026, 12, 9, 16, 0, tzinfo=KST))


def test_holdings_stop_loss_status_and_chart(tmp_path: Path):
    # 전략별 손절가 공식 확인
    sl1, _ = compute_holding_stop_loss(STRATEGY_SECTION1, 100_000, 80_000)
    assert sl1 == 85_000.0  # max(80000, 85000)
    sl2, _ = compute_holding_stop_loss(STRATEGY_SECTION2, 100_000, 85_000)
    assert sl2 == 90_000.0  # max(85000, 90000)
    sl3, _ = compute_holding_stop_loss(STRATEGY_SECTION3, 100_000, 82_000)
    assert sl3 == 82_000.0  # box_top 단독

    # 상태 배지 판정 확인
    lbl_tp, cls_tp = classify_holding_status(140_000, 100_000, 85_000)
    assert "익절 도달" in lbl_tp and cls_tp == "hold-tp"
    lbl_sl, cls_sl = classify_holding_status(84_000, 100_000, 85_000)
    assert "손절 이탈" in lbl_sl and cls_sl == "hold-sl"
    lbl_w, cls_w = classify_holding_status(86_500, 100_000, 85_000)
    assert "손절 주의" in lbl_w and cls_w == "hold-warn"
    lbl_ok, cls_ok = classify_holding_status(110_000, 100_000, 85_000)
    assert "보유 유지" in lbl_ok and cls_ok == "hold-ok"

    # CSV 로드(주석 무시) 및 오프라인 평가 + 차트 내장 확인
    hcsv = tmp_path / "holdings.csv"
    hcsv.write_text(
        "code,name,strategy,entry_date,entry_price,box_top\n"
        "# comment line\n"
        "005930,삼성전자,SECTION1_BREAKOUT,2025-10-10,12000,11000\n",
        encoding="utf-8",
    )
    hdf = load_holdings_csv(hcsv)
    assert len(hdf) == 1

    wdf = _make_sample_weekly(150)
    items = evaluate_holdings(
        holdings_path=hcsv,
        weekly_map={"005930": wdf},
        market_map={"005930": "KOSPI"},
        now_dt=pd.Timestamp("2026-12-09"),
        offline=True,
    )
    assert len(items) == 1
    b64 = items[0]["_chart_b64"]
    assert b64.startswith("data:image/png;base64,")
    png_bytes = base64.b64decode(b64.split(",", 1)[1])
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_chart_renderer_and_watch_meta_refresh():
    wdf = generate_weekly_signals(_make_sample_weekly(150), config=DEFAULT_CONFIG)
    b64 = render_weekly_box_chart_b64(
        wdf,
        ticker="005930",
        name="테스트종목",
        market="KOSPI",
        grade="S등급",
        score=90,
        strategy_label="1차 주봉 돌파",
        entry_date=wdf.index[-1],
        stop_loss_price=13000,
        take_profit_price=21000,
    )
    assert b64.startswith("data:image/png;base64,")

    dummy_regime = {
        "KOSPI": {"close": 2500.0, "sma20": 2450.0, "gap_pct": 2.04, "is_bull": True, "bull": True, "source": "LIVE", "traded_at": "2026-12-09 14:30"},
        "KOSDAQ": {"close": 750.0, "sma20": 760.0, "gap_pct": -1.32, "is_bull": False, "bull": False, "source": "LIVE", "traded_at": "2026-12-09 14:30"},
    }
    empty_df = pd.DataFrame()
    html_watch = build_master_dashboard_html(
        regime=dummy_regime,
        weekday_info=get_weekday_badges(datetime(2026, 12, 9, 14, 30, tzinfo=KST)),
        holdings=[],
        sec1_res={"buy_df": empty_df, "watch_df": empty_df, "ref_df": empty_df, "excluded_live": [], "cand_count": 0, "price_col": "현재가(14:30)"},
        pb_res={"as_of": pd.Timestamp("2026-12-09"), "candidate_count": 0, "daily_main": empty_df, "daily_cand": empty_df, "daily_ref": empty_df, "weekly_main": empty_df, "weekly_cand": empty_df, "weekly_ref": empty_df, "excluded_live": []},
        strict=False,
        ignore_regime=False,
        min_soft_score=60,
        run_ts_str="2026-12-09 14:30:00",
        elapsed_sec=1.2,
        watch_mode=True,
        watch_interval_min=10,
    )
    assert '<meta http-equiv="refresh" content="600">' in html_watch
    assert "[예비 후보 · 금요일 최종 확정 필요]" in html_watch
    assert "[오늘 14:30 실전 매수 판단 가능]" in html_watch


def test_launchers_pure_ascii_and_windows_crlf():
    for fname in ("run_master_silent.vbs", "run_master_watch.bat"):
        raw = (ROOT / fname).read_bytes()
        assert len(raw) > 100
        assert all(b < 128 for b in raw), f"{fname} contains non-ASCII byte"
        assert b"\r\n" in raw, f"{fname} missing CRLF"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{fname} contains bare LF"


def test_preopen_zero_volume_guard():
    from data_loader import merge_intraday_into_daily

    ddf = pd.DataFrame(
        {
            "open": [10000.0],
            "high": [10500.0],
            "low": [9900.0],
            "close": [10400.0],
            "volume": [150_000.0],
            "trade_value": [1_560_000_000.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-08")], name="Date"),
    )
    preopen_q = {
        "open": 10400.0,
        "high": 10400.0,
        "low": 10400.0,
        "close": 10400.0,
        "volume": 0.0,
        "trade_value": 0.0,
        "market_status": "PREOPEN",
        "traded_at": "2026-12-09T08:56:00+09:00",
    }
    merged = merge_intraday_into_daily(ddf, preopen_q, today=pd.Timestamp("2026-12-09"))
    assert len(merged) == 1
    assert merged.index[-1] == pd.Timestamp("2026-12-08")
    assert merged["volume"].iloc[-1] == 150_000.0


def test_chart_lookback_2x_simplified_horizontal_box_and_buy_marker():
    # 1) 표시 기간 2배 확대 검증 (130주 -> 260주)
    assert DEFAULT_LOOKBACK_WEEKS == 260

    n_total = 320
    dates = pd.date_range("2020-01-03", periods=n_total, freq="W-FRI")
    base = np.linspace(10000.0, 18000.0, n_total)
    # 서로 다른 박스상단(UP) 구간이 여러 번 바뀌도록 스파이크 배치
    base[50] = 21000.0
    base[130] = 25000.0
    base[210] = 29000.0
    wdf = pd.DataFrame(
        {
            "open": base * 0.99,
            "high": base * 1.03,
            "low": base * 0.97,
            "close": base * 1.01,
            "volume": np.full(n_total, 400_000.0),
            "fri_volume": np.full(n_total, 100_000.0),
            "trade_value": base * 400_000.0,
            "trading_days": np.full(n_total, 5, dtype=int),
        },
        index=dates,
    )
    sdf = generate_weekly_signals(wdf, config=DEFAULT_CONFIG)

    # 3) _build_horizontal_segments 세로 연결선 제거 직접 검증
    seg_x, seg_y = _build_horizontal_segments(np.array([np.nan, 100.0, 100.0, 150.0, 120.0, 120.0]))
    assert len(seg_x) == len(seg_y) and len(seg_x) > 0
    for k in range(len(seg_y) - 1):
        if np.isfinite(seg_y[k]) and np.isfinite(seg_y[k + 1]):
            assert np.isclose(seg_y[k], seg_y[k + 1]), "박스상단(UP)에 세로 연결선이 존재합니다."

    fig = build_weekly_box_chart_figure(
        sdf,
        ticker="005930",
        name="테스트종목",
        market="KOSPI",
        grade="S등급",
        score=90,
        strategy_label="1차 주봉 돌파",
        entry_date=sdf.index[-1],
    )
    assert fig is not None

    # 2) 2단 구성(가격 + 거래량만) 및 불필요 선 제거 검증
    assert len(fig.axes) == 2
    ax_p, ax_v = fig.axes
    assert len(ax_v.patches) == 260  # 최근 260주 표시 확인
    assert len(ax_v.lines) == 0      # 하단 거래량 패널에 20주선/MACD 등 추가선 없음

    price_line_labels = {line.get_label() for line in ax_p.lines}
    assert price_line_labels == {"MA120(단순)", "EMA224(지수)", "박스상단(45,2)"}

    # 플롯된 박스상단(45,2) 선에 수직 연결 구간이 전혀 없고 최소 2개 이상 수평 구간이 분리됨을 검증
    box_line = next(line for line in ax_p.lines if line.get_label() == "박스상단(45,2)")
    by = np.asarray(box_line.get_ydata(), dtype=float)
    assert np.isnan(by).any(), "값 변경 지점에 NaN 분리가 존재해야 합니다."
    for k in range(len(by) - 1):
        if np.isfinite(by[k]) and np.isfinite(by[k + 1]):
            assert np.isclose(by[k], by[k + 1]), "차트 박스상단선에 세로 연결선이 그려졌습니다."

    # 4) 포착된 기준 주봉 캔들 저가 아래 매수신호 마커 + 범례 표기 검증
    sig_col = next(c for c in ax_p.collections if c.get_label() == "매수신호")
    offsets = sig_col.get_offsets()
    assert len(offsets) == 1
    sig_x, sig_y = float(offsets[0][0]), float(offsets[0][1])
    assert sig_x == 259.0
    last_low = float(sdf["low"].iloc[-1])
    y_lo, _y_hi = ax_p.get_ylim()
    assert y_lo < sig_y < last_low

    legend_texts = [t.get_text() for t in ax_p.get_legend().get_texts()]
    assert "매수신호" in legend_texts
    assert "박스상단(45,2)" in legend_texts
    assert "MA120(단순)" in legend_texts
    assert "EMA224(지수)" in legend_texts

    # 눌림반등(pullback_date) 지정 시 해당 봉에 매수신호 마커가 찍히는지 검증
    pb_target = sdf.index[-5]
    fig_pb = build_weekly_box_chart_figure(
        sdf,
        ticker="005930",
        name="테스트종목",
        entry_date=sdf.index[-10],
        pullback_date=pb_target,
    )
    assert fig_pb is not None
    sig_col_pb = next(c for c in fig_pb.axes[0].collections if c.get_label() == "매수신호")
    pb_x, pb_y = float(sig_col_pb.get_offsets()[0][0]), float(sig_col_pb.get_offsets()[0][1])
    assert pb_x == 255.0
    assert pb_y < float(sdf["low"].iloc[-5])


def test_signed_ratio_and_weekend_halted_guards():
    from data_loader import _parse_signed_ratio, merge_intraday_into_daily

    # 하락(code=5, FALLING)인데 API가 양수 절댓값을 주더라도 음수(-)로 정규화
    assert _parse_signed_ratio(
        {"fluctuationsRatio": "1.45", "compareToPreviousPrice": {"code": "5", "name": "FALLING"}}
    ) == -1.45
    assert _parse_signed_ratio(
        {"fluctuationsRatio": "-2.10", "compareToPreviousPrice": {"code": "5", "name": "FALLING"}}
    ) == -2.10
    assert _parse_signed_ratio(
        {"fluctuationsRatio": "1.20", "compareToPreviousPrice": {"code": "2", "name": "RISING"}}
    ) == 1.20

    base_ddf = pd.DataFrame(
        {
            "open": [10000.0],
            "high": [10500.0],
            "low": [9900.0],
            "close": [10400.0],
            "volume": [150_000.0],
            "trade_value": [1_560_000_000.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-11")], name="Date"),
    )

    # 거래정지 종목은 합성 차단
    halted_q = {
        "open": 10400.0, "high": 10400.0, "low": 10400.0, "close": 10400.0,
        "volume": 1000.0, "market_status": "OPEN", "is_halted": True,
        "traded_at": "2026-12-11T14:00:00+09:00",
    }
    assert len(merge_intraday_into_daily(base_ddf, halted_q, today=pd.Timestamp("2026-12-11"))) == 1

    # 주말(토요일) 중복봉 생성 차단
    sat_q = {
        "open": 10400.0, "high": 10600.0, "low": 10300.0, "close": 10500.0,
        "volume": 200_000.0, "market_status": "CLOSE", "is_halted": False,
        "traded_at": "",
    }
    merged_sat = merge_intraday_into_daily(base_ddf, sat_q, today=pd.Timestamp("2026-12-12"))
    assert len(merged_sat) == 1
    assert merged_sat.index[-1] == pd.Timestamp("2026-12-11")


def test_provisional_weekly_synthesis_and_d1_zero_vol_guard(monkeypatch):
    import data_loader

    mon_wed = pd.DataFrame(
        {
            "open": [10000.0, 10200.0],
            "high": [10600.0, 10400.0],
            "low": [9800.0, 9950.0],
            "close": [10300.0, 10100.0],
            "volume": [100_000.0, 200_000.0],
            "trade_value": [1_030_000_000.0, 2_020_000_000.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-08")], name="Date"),
    )
    monkeypatch.setattr(data_loader, "fetch_daily_fdr", lambda code, s, e: mon_wed.copy())

    # 1) 정상 당일 실시간 시세 병합: 시가=월 첫날, 고가=max, 저가=min, 종가=현재가, 거래량=누적합
    live_ok = {
        "open": 10150.0, "high": 11000.0, "low": 9700.0, "close": 10850.0,
        "volume": 120_000.0, "trade_value": 1_302_000_000.0,
        "market_status": "OPEN", "is_halted": False,
        "traded_at": "2026-12-09T14:30:00+09:00",
    }
    prov = data_loader.synthesize_provisional_weekly_bar(
        code="005930",
        this_week_monday=pd.Timestamp("2026-12-07"),
        this_week_friday=pd.Timestamp("2026-12-11"),
        today_date=pd.Timestamp("2026-12-09"),
        live_quote=live_ok,
    )
    assert prov is not None and len(prov) == 1
    r = prov.iloc[0]
    assert r["open"] == 10000.0
    assert r["high"] == 11000.0
    assert r["low"] == 9700.0
    assert r["close"] == 10850.0
    assert r["volume"] == 420_000.0
    assert r["fri_volume"] == 120_000.0

    # 2) 당일 장중 거래량 0(D-1 오탐 방지): 전일 거래량(200,000)이 당일 fri_volume으로 오인되지 않아야 함
    live_zero = {
        "open": np.nan, "high": np.nan, "low": np.nan, "close": 10100.0,
        "volume": 0.0, "trade_value": 0.0,
        "market_status": "OPEN", "is_halted": False,
        "traded_at": "2026-12-09T14:30:00+09:00",
    }
    prov_zero = data_loader.synthesize_provisional_weekly_bar(
        code="005930",
        this_week_monday=pd.Timestamp("2026-12-07"),
        this_week_friday=pd.Timestamp("2026-12-11"),
        today_date=pd.Timestamp("2026-12-09"),
        live_quote=live_zero,
    )
    assert prov_zero is not None
    assert prov_zero["fri_volume"].iloc[0] == 0.0


def test_universe_filter_16_excluded_6_allowed_and_disclosure_datetime(monkeypatch):
    import universe_filter as uf

    # '우'로 끝나지만 끝자리 0인 보통주(성우·에코글로우)는 우선주 오탐 없이 통과
    meta_common = uf.infer_meta_from_krx_listing(
        {"Code": "458650", "Name": "성우", "Market": "KOSDAQ", "Dept": "벤처기업부"}
    )
    assert not meta_common["is_preferred"]
    assert uf.filter_universe_meta(meta_common)

    # 실제 우선주(끝자리 5)는 차단
    meta_pref = uf.infer_meta_from_krx_listing(
        {"Code": "005935", "Name": "삼성전자우", "Market": "KOSPI", "Dept": ""}
    )
    assert meta_pref["is_preferred"]
    assert not uf.filter_universe_meta(meta_pref)

    # 6개 허용 항목은 통과
    meta_allowed = dict(meta_common)
    for flag in uf.ALLOWED_FLAGS:
        meta_allowed[flag] = True
    assert uf.filter_universe_meta(meta_allowed)

    # 16개 제외 항목은 각각 차단
    assert len(uf.EXCLUDED_FLAGS) == 16
    assert len(uf.ALLOWED_FLAGS) == 6
    for flag in uf.EXCLUDED_FLAGS:
        m = dict(meta_common)
        m[flag] = True
        assert not uf.filter_universe_meta(m), f"{flag} must be excluded"

    # 네이버 basic(isManagement=True) 및 disclosure(datetime 14일 필터) 검증
    class _FakeResp:
        def __init__(self, status_code: int, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url, headers=None, timeout=None):
        if "/basic" in url:
            return _FakeResp(200, {"isManagement": True, "marketStatus": "OPEN", "tradableStatus": "tradable"})
        if "/disclosure" in url:
            return _FakeResp(
                200,
                [
                    {"title": "과거 권리락 공시", "datetime": "2020-01-05T09:00:00"},
                    {"title": "[투자주의]소수계좌 거래집중 종목", "datetime": pd.Timestamp.now().strftime("%Y-%m-%dT09:00:00")},
                ],
            )
        return _FakeResp(404, {})

    monkeypatch.setattr(uf.requests, "get", _fake_get)
    reasons = uf.check_candidate_realtime_exclusions("007120")
    assert "관리종목" in reasons
    assert "권리락" not in reasons       # 2020년 과거 공시는 datetime 14일 컷오프로 무시
    assert "투자주의" not in reasons      # 투자주의는 허용 6개 항목


def test_floating_point_boundaries_and_holdings_live_merge(tmp_path: Path, monkeypatch):
    import master_dashboard as md

    # 부동소수점 경계: 정확히 +40.0%, 정확히 손절가, 정확히 +3.0% 손절주의
    assert md.classify_holding_status(3500.0, 2500.0, 2125.0)[1] == "hold-tp"
    assert md.classify_holding_status(2465.0, 2900.0, 2465.0)[1] == "hold-sl"
    assert md.classify_holding_status(2987.0, 3500.0, 2900.0)[1] == "hold-warn"

    # 3개 전략 보유 종목에 오늘 실시간 시세 병합 및 익절·손절·상태 판정 정합성 검증
    hcsv = tmp_path / "holdings.csv"
    hcsv.write_text(
        "code,name,strategy,entry_date,entry_price,box_top\n"
        "005930,삼성전자,SECTION1_BREAKOUT,2026-11-27,100000,80000\n"
        "000660,SK하이닉스,SECTION2_DAILY_PULLBACK,2026-12-01,200000,170000\n"
        "035420,NAVER,SECTION3_WEEKLY_PULLBACK,2026-12-04,200000,160000\n",
        encoding="utf-8",
    )
    fake_quotes = {
        "005930": {"close": 140000.0, "open": 135000.0, "high": 141000.0, "low": 134000.0, "volume": 500_000.0, "market_status": "OPEN", "traded_at": "2026-12-10T14:30:00+09:00"},
        "000660": {"close": 179000.0, "open": 182000.0, "high": 183000.0, "low": 178500.0, "volume": 300_000.0, "market_status": "OPEN", "traded_at": "2026-12-10T14:30:00+09:00"},
        "035420": {"close": 164000.0, "open": 165000.0, "high": 166000.0, "low": 163000.0, "volume": 200_000.0, "market_status": "OPEN", "traded_at": "2026-12-10T14:30:00+09:00"},
    }
    wdf = _make_sample_weekly(150)
    monkeypatch.setattr(md, "fetch_realtime_stock_quotes_batch", lambda codes, batch_size=40: fake_quotes)
    monkeypatch.setattr(md, "build_provisional_weekly_df", lambda **kwargs: wdf)

    items = md.evaluate_holdings(
        holdings_path=hcsv,
        weekly_map={"005930": wdf, "000660": wdf, "035420": wdf},
        market_map={"005930": "KOSPI", "000660": "KOSPI", "035420": "KOSPI"},
        now_dt=pd.Timestamp("2026-12-10"),
        offline=False,
    )
    by_code = {it["code"]: it for it in items}
    assert by_code["005930"]["cur_price"] == 140000.0
    assert by_code["005930"]["stop_loss"] == 85000.0
    assert by_code["005930"]["status_cls"] == "hold-tp"

    assert by_code["000660"]["cur_price"] == 179000.0
    assert by_code["000660"]["stop_loss"] == 180000.0  # max(170000, 200000*0.90)
    assert by_code["000660"]["status_cls"] == "hold-sl"

    assert by_code["035420"]["cur_price"] == 164000.0
    assert by_code["035420"]["stop_loss"] == 160000.0  # box_top 단독
    assert by_code["035420"]["status_cls"] == "hold-warn"  # 160000 * 1.03 = 164800 이내


def test_daily_meta_json_cache_reused_without_network(tmp_path: Path, monkeypatch):
    import engine_section1 as s1
    import universe_filter as uf

    today_iso = datetime.now().strftime("%Y-%m-%d")
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / f"exclusions_{today_iso}.json").write_text(
        '{"date": "' + today_iso + '", "management_codes": ["007120", "123450"]}',
        encoding="utf-8",
    )
    (meta_dir / f"leading_themes_{today_iso}.json").write_text(
        '[{"theme_no": 101, "theme_name": "테스트테마", "total_count": 10, "rise_count": 8, "rise_ratio": 0.8, "day_chg_pct": 3.5}]',
        encoding="utf-8",
    )

    def _forbid_network(*args, **kwargs):
        raise AssertionError("당일 메타 캐시가 존재할 때 네트워크 호출이 발생하면 안 됩니다.")

    monkeypatch.setattr(uf.requests, "get", _forbid_network)
    monkeypatch.setattr(s1.requests, "get", _forbid_network)

    mgmt = uf.fetch_realtime_excluded_management_codes(cache_dir=tmp_path, use_cache=True)
    assert mgmt == {"007120", "123450"}

    themes = s1.fetch_naver_theme_list(cache_dir=tmp_path, use_cache=True)
    assert len(themes) == 1
    assert themes.iloc[0]["theme_name"] == "테스트테마"


def test_lightweight_parquet_filtered_parallel_loader(tmp_path: Path):
    import data_loader as dl

    dates = pd.date_range("2020-01-03", periods=40, freq="W-FRI")
    rows = []
    for code in ("005930", "000660", "035420"):
        for d in dates:
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": 10000.0,
                    "high": 10500.0,
                    "low": 9800.0,
                    "close": 10200.0,
                    "volume": 500_000,
                    "fri_volume": 100_000.0,
                    "trading_days": 5,
                    "week_start": d,
                    "week_end": d,
                    "trade_value": 5_100_000_000,
                }
            )
    p = tmp_path / "krx_weekly_universe_test.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)

    min_dt = dates[-10]
    df = dl._read_parquet_filtered_parallel(
        p,
        columns=dl.WEEKLY_REQUIRED_COLS,
        codes={"005930", "035420"},
        min_date=min_dt,
        max_workers=8,  # 내부에서 PARQUET_LOAD_MAX_WORKERS(4)로 안전 상한 적용
    )
    assert "week_start" not in df.columns
    assert set(df["code"].unique()) == {"005930", "035420"}
    assert df["date"].min() == min_dt
    assert len(df) == 20



