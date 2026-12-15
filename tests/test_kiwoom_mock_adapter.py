"""키움 모의투자 REST API 어댑터, B안 금요일 15:15 자동매매, 멱등성 가드, VBS/BAT 단위 테스트."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from broker_adapter import (
    ALLOWED_MOCK_BASE_URL,
    KiwoomApiAdapter,
    LiveOrderBlockedError,
    OrderIdempotencyGuard,
    OrderRequest,
    RateLimiter,
    WeeklyMasterPositionLedger,
    create_broker_adapter,
    resolve_kiwoom_order_params,
    round_to_krx_tick,
    run_mock_self_test,
    validate_mock_only_url,
)
from config import (
    DEFAULT_CONFIG,
    KST,
    PROJECT_ROOT,
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
)
import weekly_paper_trader as wpt


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = json.dumps(self._payload, ensure_ascii=False)

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeKiwoomSession:
    """키움 모의투자 REST API(mockapi.kiwoom.com) 로컬 Mock HTTP 세션."""

    def __init__(
        self,
        *,
        deposit_krw: int = 30_000_000,
        total_equity_krw: int = 30_000_000,
        holdings: list[dict[str, Any]] | None = None,
        quotes: dict[str, dict[str, Any]] | None = None,
        daily_orders: list[dict[str, Any]] | None = None,
        fail_first_tr_401: bool = False,
        fail_daily_orders: bool = False,
    ) -> None:
        self.deposit_krw = deposit_krw
        self.total_equity_krw = total_equity_krw
        self.holdings = holdings or []
        self.quotes = quotes or {}
        self.daily_orders = list(daily_orders) if daily_orders else []
        self.fail_first_tr_401 = fail_first_tr_401
        self.fail_daily_orders = fail_daily_orders
        self._did_401 = False
        self.calls: list[dict[str, Any]] = []
        self.order_seq = 0

    def post(self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None, timeout: float = 10.0) -> _FakeResponse:
        assert url.startswith(ALLOWED_MOCK_BASE_URL), f"비허용 URL 호출 감지: {url}"
        hdrs = headers or {}
        body = json or {}
        api_id = hdrs.get("api-id", "")
        self.calls.append({"url": url, "api_id": api_id, "headers": dict(hdrs), "body": dict(body)})

        if url.endswith("/oauth2/token"):
            return _FakeResponse(
                200,
                {
                    "token": f"MOCK-TOKEN-{len(self.calls)}",
                    "token_type": "Bearer",
                    "expires_dt": "20991231235959",
                },
            )

        if self.fail_first_tr_401 and not self._did_401:
            self._did_401 = True
            return _FakeResponse(401, {"return_code": "401", "return_msg": "Token expired"})

        if api_id == "kt00001":
            return _FakeResponse(
                200,
                {
                    "return_code": "0",
                    "entr": str(self.deposit_krw),
                    "ord_alow_amt": str(self.deposit_krw),
                    "d2_entra": str(self.deposit_krw),
                },
            )

        if api_id == "kt00018":
            tot_eval = sum(int(h.get("evlt_amt", 0)) for h in self.holdings)
            return _FakeResponse(
                200,
                {
                    "return_code": "0",
                    "prsm_dpst_aset_amt": str(self.total_equity_krw),
                    "tot_evlt_amt": str(tot_eval),
                    "tot_pur_amt": str(sum(int(h.get("rmnd_qty", 0)) * int(h.get("pur_pric", 0)) for h in self.holdings)),
                    "tot_evlt_pl": "0",
                    "acnt_evlt_remn_indv_tot": self.holdings,
                },
                headers={"cont-yn": "N", "next-key": ""},
            )

        if api_id == "kt00007":
            if self.fail_daily_orders:
                return _FakeResponse(500, {"return_code": "500", "return_msg": "Daily order query failed"})
            req_dt = str(body.get("ord_dt") or "").strip()
            matched_rows = [
                row
                for row in self.daily_orders
                if not req_dt or not row.get("ord_dt") or str(row.get("ord_dt")) == req_dt
            ]
            return _FakeResponse(
                200,
                {
                    "return_code": "0",
                    "acnt_ord_cntr_prps_dtl": matched_rows,
                },
                headers={"cont-yn": "N", "next-key": ""},
            )

        if api_id == "ka10001":
            code = str(body.get("stk_cd", "")).zfill(6)
            q = self.quotes.get(code)
            if not q:
                return _FakeResponse(200, {"return_code": "0", "stk_nm": code, "cur_prc": "0", "trde_qty": "0"})
            return _FakeResponse(200, {"return_code": "0", **q})

        if api_id in ("kt10000", "kt10001"):
            self.order_seq += 1
            return _FakeResponse(
                200,
                {
                    "return_code": "0",
                    "return_msg": "정상접수",
                    "ord_no": f"000{self.order_seq:04d}",
                },
            )

        return _FakeResponse(404, {"return_code": "404", "return_msg": f"Unknown api_id {api_id}"})


def _make_mock_adapter(
    tmp_path: Path,
    session: _FakeKiwoomSession,
    *,
    execution_mode: str = "dry-run",
    now_dt: datetime | None = None,
    enforce_position_isolation: bool = True,
    max_concurrent_positions: int = 2,
    strategy_budget_krw: int = 15_000_000,
    per_stock_budget_krw: int = 7_500_000,
) -> KiwoomApiAdapter:
    fixed_now = now_dt or datetime(2026, 12, 11, 15, 16, 0, tzinfo=KST)  # 금요일 15:16 KST
    return KiwoomApiAdapter(
        app_key="MOCK_APP_KEY",
        app_secret="MOCK_SECRET_KEY",
        account_no="81234567-01",
        base_url=ALLOWED_MOCK_BASE_URL,
        is_mock_server=True,
        execution_mode=execution_mode,
        strategy_budget_krw=strategy_budget_krw,
        per_stock_budget_krw=per_stock_budget_krw,
        max_concurrent_positions=max_concurrent_positions,
        position_ledger_path=tmp_path / "weekly_master_positions.json",
        enforce_position_isolation=enforce_position_isolation,
        token_cache_path=tmp_path / "token_cache.json",
        idempotency_dir=tmp_path / "idempotency",
        error_log_path=tmp_path / "kiwoom_api.log",
        session=session,  # type: ignore[arg-type]
        now_fn=lambda: fixed_now,
        sleep_fn=lambda _: None,
    )


# =============================================================================
# 1. 실전 URL(api.kiwoom.com) 원천 차단 및 .env / .gitignore 보안 검증
# =============================================================================
def test_live_url_and_live_mode_strictly_blocked(tmp_path: Path):
    """실전 서버(api.kiwoom.com), is_mock_server=False, MODE=LIVE 원천 차단 검증."""
    assert validate_mock_only_url("https://mockapi.kiwoom.com") == ALLOWED_MOCK_BASE_URL

    for bad_url in (
        "https://api.kiwoom.com",
        "https://api.kiwoom.com/",
        "http://mockapi.kiwoom.com",
        "https://evil.example.com",
        "https://mockapi.kiwoom.com:8443",
    ):
        with pytest.raises(LiveOrderBlockedError):
            validate_mock_only_url(bad_url)

    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter(base_url="https://api.kiwoom.com", execution_mode="dry-run")

    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter(base_url="https://api.kiwoom.com", execution_mode="mock-live")

    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter(is_mock_server=False, execution_mode="dry-run")

    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter(execution_mode="live")

    with pytest.raises(LiveOrderBlockedError):
        create_broker_adapter("live")

    # .env 파일에 MODE=LIVE 또는 api.kiwoom.com 설정 시 즉시 예외 차단
    bad_env_mode = tmp_path / ".env.bad_mode"
    bad_env_mode.write_text("MODE=LIVE\nKIWOOM_APP_KEY=abc\nKIWOOM_SECRET_KEY=def\n", encoding="utf-8")
    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter.from_env(execution_mode="dry-run", env_path=bad_env_mode)

    bad_env_url = tmp_path / ".env.bad_url"
    bad_env_url.write_text(
        "MODE=MOCK\nKIWOOM_BASE_URL=https://api.kiwoom.com\nKIWOOM_APP_KEY=abc\nKIWOOM_SECRET_KEY=def\n",
        encoding="utf-8",
    )
    with pytest.raises(LiveOrderBlockedError):
        KiwoomApiAdapter.from_env(execution_mode="dry-run", env_path=bad_env_url)

    # .gitignore 및 .env.example 보안 규칙 확인
    gi_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gi_text
    env_ex = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "KIWOOM_APP_KEY=" in env_ex
    assert "KIWOOM_SECRET_KEY=" in env_ex
    assert "https://mockapi.kiwoom.com" in env_ex
    assert "MODE=MOCK" in env_ex


# =============================================================================
# 2. OAuth 토큰 캐싱·401 재발급, 잔고·시세 조회, 동시호가 안전 주문, RateLimiter 검증
# =============================================================================
def test_kiwoom_mock_auth_balance_quote_and_closing_auction_order(tmp_path: Path):
    """OAuth 캐싱·401 자동 갱신, 예수금/잔고(kt00001/kt00018), 시세(ka10001), 동시호가 지정가 전환 검증."""
    session = _FakeKiwoomSession(
        deposit_krw=18_000_000,
        total_equity_krw=32_000_000,
        holdings=[
            {
                "stk_cd": "A005930",
                "stk_nm": "삼성전자",
                "rmnd_qty": "200",
                "trde_able_qty": "200",
                "pur_pric": "68000",
                "cur_prc": "+70000",
                "evlt_amt": "14000000",
                "evltv_prft": "+400000",
                "prft_rt": "2.94",
            }
        ],
        quotes={
            "005930": {
                "stk_nm": "삼성전자",
                "open_pric": "+69500",
                "high_pric": "+70500",
                "low_pric": "-69000",
                "cur_prc": "+70000",
                "trde_qty": "15000000",
            },
            "000000": {
                "stk_nm": "가짜거래량0종목",
                "open_pric": "10000",
                "high_pric": "10000",
                "low_pric": "10000",
                "cur_prc": "10000",
                "trde_qty": "0",
            },
        },
        fail_first_tr_401=True,
    )
    adapter = _make_mock_adapter(tmp_path, session, execution_mode="dry-run")
    bal = adapter.get_account_balance()
    assert bal["cash_krw"] == 18_000_000
    assert bal["total_equity_krw"] == 32_000_000
    assert bal["holdings_count"] == 1
    assert bal["holdings"][0]["ticker"] == "005930"
    assert bal["holdings"][0]["qty"] == 200

    # 401 발생 시 OAuth 토큰이 1회 자동 재발급되었는지 확인
    oauth_calls = [c for c in session.calls if c["url"].endswith("/oauth2/token")]
    assert len(oauth_calls) == 2

    # 시세 조회 + Volume=0 가짜 봉 차단 확인
    q_ok = adapter.get_quote("005930", as_of_date="2026-12-11")
    assert q_ok is not None
    assert q_ok["close"] == 70000.0
    assert q_ok["ohl_valid"] is True

    q_zero = adapter.get_quote("000000", as_of_date="2026-12-11")
    assert q_zero is not None
    assert q_zero["ohl_valid"] is False

    # 정규장(15:16) 시장가 vs 동시호가(15:23) 안전 지정가 전환 및 KRX 호가단위 반올림 검증
    assert round_to_krx_tick(70130) == 70100
    assert round_to_krx_tick(15123) == 15120
    p_reg = resolve_kiwoom_order_params(
        side="BUY",
        price=70000,
        order_type="MARKET",
        now_kst=datetime(2026, 12, 11, 15, 16, 0, tzinfo=KST),
    )
    assert p_reg["trde_tp"] == "3" and p_reg["ord_uv"] == "" and p_reg["is_closing_auction"] is False

    p_auc = resolve_kiwoom_order_params(
        side="BUY",
        price=70130,
        order_type="MARKET",
        now_kst=datetime(2026, 12, 11, 15, 23, 0, tzinfo=KST),
    )
    assert p_auc["trde_tp"] == "0" and p_auc["ord_uv"] == "70200" and p_auc["is_closing_auction"] is True

    # RateLimiter 초당 호출 제한 검증
    now_t = [0.0]
    slept: list[float] = []

    def _fake_sleep(sec: float) -> None:
        slept.append(sec)
        now_t[0] += sec

    limiter = RateLimiter(max_calls_per_sec=5.0, clock_fn=lambda: now_t[0], sleep_fn=_fake_sleep)
    for _ in range(6):
        limiter.acquire()
    assert len(slept) == 1 and slept[0] == pytest.approx(1.0)


# =============================================================================
# 3. 중복 주문 방지(멱등성 가드: data/order_idempotency_YYYYMMDD.json) 검증
# =============================================================================
def test_order_idempotency_guard_blocks_duplicate_same_day_direction(tmp_path: Path):
    """같은 날짜·같은 종목·같은 방향(BUY/PARTIAL_TP/FULL_EXIT) 2중 주문 차단 검증."""
    session = _FakeKiwoomSession()
    adapter = _make_mock_adapter(tmp_path, session, execution_mode="mock-live")

    buy_req = OrderRequest(
        ticker="005930",
        name="삼성전자",
        side="BUY",
        qty=10,
        price=70000.0,
        order_type="MARKET",
        reason="금요일 15:15 자동매수",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    first = adapter.place_order(buy_req)
    assert first.status == "FILLED"
    assert first.filled_qty == 10
    assert first.broker_order_no == "0000001"

    # 동일 날짜·동일 종목·동일 방향(BUY) 재전송 -> 차단! (API 미호출)
    second = adapter.place_order(buy_req)
    assert second.status == "DUPLICATE_BLOCKED"
    assert second.filled_qty == 0

    ord_calls = [c for c in session.calls if c["api_id"] in ("kt10000", "kt10001")]
    assert len(ord_calls) == 1

    # 일별 JSON 파일 생성 확인
    idem_file = tmp_path / "idempotency" / "order_idempotency_20261211.json"
    assert idem_file.exists()
    data = json.loads(idem_file.read_text(encoding="utf-8"))
    assert "20261211:005930:BUY" in data["orders"]

    # 같은 날 같은 종목이라도 다른 방향(PARTIAL_TP / FULL_EXIT)은 정상 허용, 각각 2중 전송은 차단
    tp_req = OrderRequest(
        ticker="005930",
        name="삼성전자",
        side="SELL",
        qty=5,
        price=80500.0,
        order_type="MARKET",
        reason="1차분할익절(+15%)",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="PARTIAL_TP",
    )
    tp_first = adapter.place_order(tp_req)
    tp_second = adapter.place_order(tp_req)
    assert tp_first.status == "FILLED"
    assert tp_second.status == "DUPLICATE_BLOCKED"

    # dry-run은 이미 mock-live로 전송된 동일 주문을 DUPLICATE_BLOCKED로 감지하되 새 락은 쓰지 않음
    dry_adapter = _make_mock_adapter(tmp_path, session, execution_mode="dry-run")
    assert dry_adapter.place_order(buy_req).status == "DUPLICATE_BLOCKED"
    new_ticker_req = OrderRequest(
        ticker="000660",
        name="SK하이닉스",
        side="BUY",
        qty=5,
        price=200000.0,
        order_type="MARKET",
        reason="dry-run 점검",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    assert dry_adapter.place_order(new_ticker_req).status == "DRY_RUN"
    assert adapter.idempotency_guard.is_duplicate("2026-12-11", "000660", "BUY") is False


def test_server_daily_orders_duplicate_guard_blocks_same_and_allows_diff_price(tmp_path: Path):
    """
    키움 서버 당일 주문 내역(kt00007) 기반 중복 주문 원천 차단 검증:
      1) 동일 날짜·종목·매매구분·수량·가격(체결·미체결) 존재 -> DUPLICATE_SERVER_ORDER_SKIPPED (kt10000/kt10001 미호출)
      2) 가격이 다를 때는 허용 -> 정상 주문 전송(FILLED)
      3) 취소 주문(단일 행 취소 + 원주문번호 연계 취소)은 제외 -> 허용(FILLED)
      4) 시장가 주문: 서버 시장가 또는 기준/체결가 일치 시 차단, 다른 가격 지정가만 있을 때는 허용
      5) 다른 날짜·다른 방향·다른 수량은 허용
      6) 서버 주문 내역 조회 실패 시 안전 측(중복 방지 우선) 차단 + 명확한 로그 기록
    """
    # --- 1) 지정가 동일 주문(체결/미체결) 차단 + 다른 가격 허용 ---
    session = _FakeKiwoomSession(
        daily_orders=[
            {
                "ord_dt": "20261211",
                "ord_no": "0001001",
                "stk_cd": "A005930",
                "stk_nm": "삼성전자",
                "io_tp_nm": "현금매수",
                "trde_tp": "보통",
                "ord_qty": "10",
                "cntr_qty": "10",
                "ord_remnq": "0",
                "ord_uv": "70000",
                "cntr_uv": "70000",
                "ord_stt": "체결",
            },
            {
                "ord_dt": "20261211",
                "ord_no": "0001002",
                "stk_cd": "005930",
                "stk_nm": "삼성전자",
                "io_tp_nm": "현금매도",
                "trde_tp": "보통",
                "ord_qty": "5",
                "cntr_qty": "0",
                "ord_remnq": "5",
                "ord_uv": "75000",
                "cntr_uv": "0",
                "ord_stt": "미체결",
            },
            # 취소 주문 (단일 행 취소 표시) -> 중복 대상에서 제외되어야 함
            {
                "ord_dt": "20261211",
                "ord_no": "0001003",
                "stk_cd": "000660",
                "stk_nm": "SK하이닉스",
                "io_tp_nm": "현금매수",
                "trde_tp": "보통",
                "ord_qty": "5",
                "cntr_qty": "0",
                "ord_remnq": "0",
                "ord_uv": "200000",
                "ord_stt": "취소",
            },
            # 취소 주문 (원주문 + 별도 취소주문 행 연계) -> 중복 대상에서 제외되어야 함
            {
                "ord_dt": "20261211",
                "ord_no": "0001004",
                "stk_cd": "068270",
                "stk_nm": "셀트리온",
                "io_tp_nm": "현금매수",
                "trde_tp": "보통",
                "ord_qty": "8",
                "cntr_qty": "0",
                "ord_remnq": "0",
                "ord_uv": "180000",
                "ord_stt": "접수",
            },
            {
                "ord_dt": "20261211",
                "ord_no": "0001005",
                "orig_ord_no": "0001004",
                "stk_cd": "068270",
                "stk_nm": "셀트리온",
                "io_tp_nm": "매수취소",
                "ord_qty": "8",
                "cnfm_qty": "8",
                "ord_stt": "확인",
            },
            # 시장가 기주문 (체결가가 기준가와 약간 달라도 시장가 주문으로 일치 차단)
            {
                "ord_dt": "20261211",
                "ord_no": "0001006",
                "stk_cd": "035420",
                "stk_nm": "NAVER",
                "io_tp_nm": "현금매수",
                "trde_tp": "시장가",
                "ord_qty": "10",
                "cntr_qty": "10",
                "ord_remnq": "0",
                "ord_uv": "0",
                "cntr_uv": "200500",
                "ord_stt": "체결",
            },
            # 지정가 체결 주문 (시장가 기준/체결가 일치 차단 vs 다른 가격 허용 검증용)
            {
                "ord_dt": "20261211",
                "ord_no": "0001007",
                "stk_cd": "035720",
                "stk_nm": "카카오",
                "io_tp_nm": "현금매도",
                "trde_tp": "보통",
                "ord_qty": "10",
                "cntr_qty": "10",
                "ord_remnq": "0",
                "ord_uv": "50000",
                "cntr_uv": "50000",
                "ord_stt": "체결",
            },
            # 전일 주문 (날짜가 다르므로 당일 주문 차단 대상 아님)
            {
                "ord_dt": "20261210",
                "ord_no": "0000999",
                "stk_cd": "051910",
                "stk_nm": "LG화학",
                "io_tp_nm": "현금매수",
                "trde_tp": "보통",
                "ord_qty": "3",
                "cntr_qty": "3",
                "ord_uv": "300000",
                "ord_stt": "체결",
            },
        ]
    )
    adapter = _make_mock_adapter(
        tmp_path / "run1",
        session,
        execution_mode="mock-live",
        enforce_position_isolation=False,
    )

    # (A) 동일 날짜·종목·매수·수량(10)·지정가(70,000) -> 서버 체결 주문 존재로 차단!
    dup_limit_buy = OrderRequest(
        ticker="005930",
        name="삼성전자",
        side="BUY",
        qty=10,
        price=70000.0,
        order_type="LIMIT",
        reason="서버 중복 차단 테스트(체결)",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    res_dup_buy = adapter.place_order(dup_limit_buy)
    assert res_dup_buy.status == "DUPLICATE_SERVER_ORDER_SKIPPED"
    assert res_dup_buy.filled_qty == 0
    assert res_dup_buy.broker_order_no == "0001001"
    assert len([c for c in session.calls if c["api_id"] in ("kt10000", "kt10001")]) == 0
    assert len([c for c in session.calls if c["api_id"] == "kt00007"]) == 1

    # (B) 동일 날짜·종목·매도·수량(5)·지정가(75,000) -> 서버 미체결 주문 존재로 차단!
    dup_limit_sell = OrderRequest(
        ticker="005930",
        name="삼성전자",
        side="SELL",
        qty=5,
        price=75000.0,
        order_type="LIMIT",
        reason="서버 중복 차단 테스트(미체결)",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="PARTIAL_TP",
    )
    res_dup_sell = adapter.place_order(dup_limit_sell)
    assert res_dup_sell.status == "DUPLICATE_SERVER_ORDER_SKIPPED"
    assert res_dup_sell.filled_qty == 0
    assert res_dup_sell.broker_order_no == "0001002"
    assert len([c for c in session.calls if c["api_id"] in ("kt10000", "kt10001")]) == 0

    # (C) 가격이 다를 때(71,000 != 70,000) -> 정상 허용(FILLED)!
    diff_price_buy = OrderRequest(
        ticker="005930",
        name="삼성전자",
        side="BUY",
        qty=10,
        price=71000.0,
        order_type="LIMIT",
        reason="가격 상이 허용 테스트",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    res_diff_px = adapter.place_order(diff_price_buy)
    assert res_diff_px.status == "FILLED"
    assert res_diff_px.filled_qty == 10
    assert len([c for c in session.calls if c["api_id"] == "kt10000"]) == 1

    # (D) 취소 주문(단일 행 취소 / 원주문번호 연계 취소)은 제외 -> 정상 허용(FILLED)!
    cancelled_single_req = OrderRequest(
        ticker="000660",
        name="SK하이닉스",
        side="BUY",
        qty=5,
        price=200000.0,
        order_type="LIMIT",
        reason="취소 주문 제외 허용 테스트(단일행)",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    assert adapter.place_order(cancelled_single_req).status == "FILLED"

    cancelled_linked_req = OrderRequest(
        ticker="068270",
        name="셀트리온",
        side="BUY",
        qty=8,
        price=180000.0,
        order_type="LIMIT",
        reason="취소 주문 제외 허용 테스트(원주문연계)",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    assert adapter.place_order(cancelled_linked_req).status == "FILLED"

    # (E) 시장가 주문: 서버 시장가 기주문 존재 -> 차단!
    dup_market_buy = OrderRequest(
        ticker="035420",
        name="NAVER",
        side="BUY",
        qty=10,
        price=200000.0,
        order_type="MARKET",
        reason="시장가 중복 차단 테스트",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    res_mkt_dup = adapter.place_order(dup_market_buy)
    assert res_mkt_dup.status == "DUPLICATE_SERVER_ORDER_SKIPPED"
    assert res_mkt_dup.broker_order_no == "0001006"

    # (F) 시장가 주문: 서버 체결가/기준가(50,000) 일치 -> 차단, 다른 가격(52,000) -> 허용!
    dup_market_ref_sell = OrderRequest(
        ticker="035720",
        name="카카오",
        side="SELL",
        qty=10,
        price=50000.0,
        order_type="MARKET",
        reason="시장가 기준가 일치 차단 테스트",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="FULL_EXIT",
    )
    assert adapter.place_order(dup_market_ref_sell).status == "DUPLICATE_SERVER_ORDER_SKIPPED"

    diff_market_ref_sell = OrderRequest(
        ticker="035720",
        name="카카오",
        side="SELL",
        qty=10,
        price=52000.0,
        order_type="MARKET",
        reason="시장가 기준가 상이 허용 테스트",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="FULL_EXIT",
    )
    assert adapter.place_order(diff_market_ref_sell).status == "FILLED"

    # (G) 전일 주문만 존재하는 종목 -> 당일 주문 정상 허용(FILLED)!
    prev_day_req = OrderRequest(
        ticker="051910",
        name="LG화학",
        side="BUY",
        qty=3,
        price=300000.0,
        order_type="LIMIT",
        reason="전일 주문 무관 당일 허용 테스트",
        section=STRATEGY_SECTION1,
        trade_date="2026-12-11",
        action_type="BUY",
    )
    assert adapter.place_order(prev_day_req).status == "FILLED"

    # --- 2) 서버 주문 내역 조회 실패 시 안전 측(중복 방지 우선) 차단 + 명확한 로그 검증 ---
    fail_session = _FakeKiwoomSession(fail_daily_orders=True)
    fail_dir = tmp_path / "run_fail"
    fail_adapter = _make_mock_adapter(
        fail_dir,
        fail_session,
        execution_mode="mock-live",
        enforce_position_isolation=False,
    )
    fail_res = fail_adapter.place_order(
        OrderRequest(
            ticker="005930",
            name="삼성전자",
            side="BUY",
            qty=10,
            price=70000.0,
            order_type="LIMIT",
            reason="조회 실패 안전차단 테스트",
            section=STRATEGY_SECTION1,
            trade_date="2026-12-11",
            action_type="BUY",
        )
    )
    assert fail_res.status == "DUPLICATE_SERVER_ORDER_SKIPPED"
    assert fail_res.filled_qty == 0
    assert len([c for c in fail_session.calls if c["api_id"] in ("kt10000", "kt10001")]) == 0
    log_text = (fail_dir / "kiwoom_api.log").read_text(encoding="utf-8")
    assert "DUPLICATE_SERVER_ORDER_SKIPPED" in log_text
    assert "조회 실패" in log_text


# =============================================================================
# 4. 금요일 15:15 실시간 봉 결합 → 이번 주 주봉 완성 → 섹션 1 검색 검증
# =============================================================================
def _build_synthetic_section1_history(last_completed_friday: str = "2026-12-04") -> pd.DataFrame:
    """
    2봉전(t-2) 박스상단 돌파 + 1봉전(t-1) 돌파 유지 상태의 합성 주봉 히스토리 생성.
    금요일 15:15 실시간 봉이 결합되면 3주 연속 돌파(섹션 1) 조건을 충족하도록 구성한다.
    """
    n_weeks = 240
    end_dt = pd.Timestamp(last_completed_friday)
    dates = pd.date_range(end=end_dt, periods=n_weeks, freq="W-FRI")

    # 상승 장기추세 + 최근 50주 박스(고가 ~10,000원) 형성 후 직전 2주 돌파
    opens = np.linspace(5000.0, 9600.0, n_weeks)
    highs = opens * 1.02
    lows = opens * 0.98
    closes = opens * 1.01
    vols = np.full(n_weeks, 500_000.0)

    # 최근 65주 박스권 고정: p = n_weeks - 60 에서 45주 신고가(10,000원) 형성 후
    # 43주(period - r) 이상 유지 -> box_top = 10,000원이 t-3..t 구간에 확정
    box_start = n_weeks - 65
    peak_idx = n_weeks - 60
    for i in range(box_start, n_weeks - 2):
        opens[i] = 9500.0
        highs[i] = 10000.0 if i == peak_idx else 9900.0
        lows[i] = 9300.0
        closes[i] = 9700.0
        vols[i] = 500_000.0

    # t-3 (n-3): 박스상단 이하 종가 (<= 10,000)
    opens[-3], highs[-3], lows[-3], closes[-3], vols[-3] = 9600.0, 9950.0, 9500.0, 9900.0, 500_000.0
    # t-2 (n-2): 박스상단(10,000) 첫 돌파 + 거래량 2.6배 + 깔끔한 양봉
    opens[-2], highs[-2], lows[-2], closes[-2], vols[-2] = 10000.0, 10450.0, 9950.0, 10400.0, 1_300_000.0
    # t-1 (n-1): 박스상단 위 유지 양봉
    opens[-1], highs[-1], lows[-1], closes[-1], vols[-1] = 10400.0, 10750.0, 10350.0, 10700.0, 900_000.0

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "fri_volume": vols / 5.0,
            "trade_value": closes * vols,
            "trading_days": np.full(n_weeks, 5.0),
            "avg_daily_vol": vols / 5.0,
        },
        index=dates,
    )
    return df


def test_friday_1515_realtime_bar_merge_and_section1_scan(tmp_path: Path):
    """금요일 15:15 실시간 OHLCV 인메모리 결합, 가짜봉 차단, 섹션 1 실시간 돌파 포착 검증."""
    hist_w = _build_synthetic_section1_history("2026-12-04")
    orig_len = len(hist_w)

    # 이번 주 월~목 일봉 (2026-12-07 ~ 2026-12-10)
    mon_thu_dates = pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"])
    recent_daily = pd.DataFrame(
        {
            "open": [10700.0, 10750.0, 10800.0, 10850.0],
            "high": [10800.0, 10850.0, 10900.0, 10950.0],
            "low": [10650.0, 10700.0, 10750.0, 10800.0],
            "close": [10750.0, 10800.0, 10850.0, 10900.0],
            "volume": [180_000.0, 190_000.0, 200_000.0, 210_000.0],
            "trade_value": [2.0e9, 2.1e9, 2.2e9, 2.4e9],
        },
        index=mon_thu_dates,
    )

    # Volume=0 가짜 봉은 결합 차단 검증
    fake_quote = {
        "open": 10900.0,
        "high": 10900.0,
        "low": 10900.0,
        "close": 10900.0,
        "volume": 0.0,
        "market_status": "OPEN",
        "is_halted": False,
    }
    unchanged_d = wpt.combine_daily_cache_with_realtime_bar(recent_daily, fake_quote, "2026-12-11")
    assert len(unchanged_d) == 4
    assert pd.Timestamp("2026-12-11") not in unchanged_d.index

    # 정상 금요일 15:15 실시간 시세 -> 주봉 완성 검증
    valid_quote = {
        "open": 10900.0,
        "high": 11120.0,
        "low": 10850.0,
        "close": 11100.0,
        "volume": 250_000.0,
        "trade_value": 2_775_000_000.0,
        "market_status": "OPEN",
        "is_halted": False,
    }
    combined_w, combined_d = wpt.build_friday_realtime_weekly_df(
        hist_w, recent_daily, valid_quote, "2026-12-11"
    )
    assert len(hist_w) == orig_len  # 원본 캐시 무변경 보장
    assert combined_w is not None
    assert combined_w.index[-1] == pd.Timestamp("2026-12-11")
    assert combined_w.iloc[-1]["open"] == 10700.0   # 월요일 시가
    assert combined_w.iloc[-1]["high"] == 11120.0   # 금요일 고가 반영
    assert combined_w.iloc[-1]["close"] == 11100.0  # 금요일 15:15 현재가
    assert combined_w.iloc[-1]["fri_volume"] == 250_000.0
    assert combined_d.index[-1] == pd.Timestamp("2026-12-11")

    # scan_friday_realtime_signals_with_kiwoom 통합 검색 검증 (키움 모의 API 조회 포함)
    session = _FakeKiwoomSession(
        quotes={
            "123456": {
                "stk_nm": "주봉돌파테스트",
                "open_pric": "+10900",
                "high_pric": "+11120",
                "low_pric": "+10850",
                "cur_prc": "+11100",
                "trde_qty": "250000",
            }
        }
    )
    broker = _make_mock_adapter(tmp_path, session, execution_mode="dry-run")
    universe_df = pd.DataFrame([{"code": "123456", "name": "주봉돌파테스트", "market": "KOSPI"}])
    regime = {"KOSPI": {"is_bull": True}, "KOSDAQ": {"is_bull": True}}
    regime_df = pd.DataFrame(
        {"kospi_bull": [True] * len(hist_w), "kosdaq_bull": [True] * len(hist_w)},
        index=hist_w.index,
    )

    scan_res = wpt.scan_friday_realtime_signals_with_kiwoom(
        broker=broker,
        trade_date="2026-12-11",
        config=DEFAULT_CONFIG,
        cache_dir=tmp_path,
        weekly_map_override={"123456": hist_w},
        daily_map_override={"123456": recent_daily},
        universe_df_override=universe_df,
        regime_override=regime,
        regime_df_override=regime_df,
        allow_fdr_this_week=False,
    )
    assert scan_res["s1_prescreen_count"] == 1
    assert scan_res["quotes_fetched"] == 1
    assert len(scan_res["signals"]) == 1
    sig = scan_res["signals"][0]
    assert sig["ticker"] == "123456"
    assert sig["section"] == STRATEGY_SECTION1
    assert sig["signal_close"] == 11100.0


# =============================================================================
# 5. 50% 분할익절 · 주봉 UP 손절 · 시간손절 · 750만 원/2종목/타전략 격리 검증
# =============================================================================
def test_partial_tp50_weekly_up_stop_time_stop_and_slot_sizing(tmp_path: Path):
    """평일 익절(50% 분할 / +40% / +30%) + 타전략 격리 + 금요일 UP 손절·시간손절·750만 원/2종목 신규매수 검증."""
    pt_cfg = wpt.load_paper_trading_config()
    assert pt_cfg.initial_capital_krw == 15_000_000
    assert pt_cfg.slot_budget_krw == 7_500_000
    assert pt_cfg.max_concurrent_positions == 2

    # --- A. 평일(수요일 15:15) 익절 감시 + 타 전략(단타) 종목 미매도 격리 검증 ---
    wed_now = datetime(2026, 12, 9, 15, 15, 0, tzinfo=KST)
    session_wed = _FakeKiwoomSession(
        deposit_krw=35_000_000,
        total_equity_krw=50_000_000,
        holdings=[
            # 주봉 마스터 섹션 1: +15% 도달 -> 보유 100주 중 정확히 50주(50%) 분할익절
            {"stk_cd": "000001", "stk_nm": "섹션1분할", "rmnd_qty": "100", "trde_able_qty": "100", "pur_pric": "10000", "cur_prc": "+11500", "evlt_amt": "1150000"},
            # 주봉 마스터 섹션 2: +40% 도달 -> 보유 50주 전량익절
            {"stk_cd": "000002", "stk_nm": "섹션2익절", "rmnd_qty": "50", "trde_able_qty": "50", "pur_pric": "10000", "cur_prc": "+14000", "evlt_amt": "700000"},
            # 주봉 마스터 섹션 3: +30% 도달 -> 보유 40주 전량익절
            {"stk_cd": "000003", "stk_nm": "섹션3익절", "rmnd_qty": "40", "trde_able_qty": "40", "pur_pric": "10000", "cur_prc": "+13000", "evlt_amt": "520000"},
            # 주봉 UP 아래지만 수요일이므로 손절 미실행!
            {"stk_cd": "000004", "stk_nm": "수요일UP이탈대기", "rmnd_qty": "60", "trde_able_qty": "60", "pur_pric": "10000", "cur_prc": "-9000", "evlt_amt": "540000"},
            # 타 전략(daily_rebound_3m_scanner 단타) 보유 종목: +50% 급등해도 장부 미등록 -> 절대 매도 금지!
            {"stk_cd": "999999", "stk_nm": "단타전략종목", "rmnd_qty": "200", "trde_able_qty": "200", "pur_pric": "10000", "cur_prc": "+15000", "evlt_amt": "3000000"},
        ],
        quotes={
            "000001": {"stk_nm": "섹션1분할", "open_pric": "11000", "high_pric": "11600", "low_pric": "10900", "cur_prc": "+11500", "trde_qty": "100000"},
            "000002": {"stk_nm": "섹션2익절", "open_pric": "13500", "high_pric": "14100", "low_pric": "13400", "cur_prc": "+14000", "trde_qty": "100000"},
            "000003": {"stk_nm": "섹션3익절", "open_pric": "12500", "high_pric": "13100", "low_pric": "12400", "cur_prc": "+13000", "trde_qty": "100000"},
            "000004": {"stk_nm": "수요일UP이탈대기", "open_pric": "9300", "high_pric": "9400", "low_pric": "8900", "cur_prc": "-9000", "trde_qty": "100000"},
            "999999": {"stk_nm": "단타전략종목", "open_pric": "14500", "high_pric": "15200", "low_pric": "14400", "cur_prc": "+15000", "trde_qty": "200000"},
        },
    )
    wed_dir = tmp_path / "wed"
    pos_path = wed_dir / "paper_positions.json"
    led_path = wed_dir / "paper_ledger_weekly.csv"
    rep_path = wed_dir / "report.html"

    broker_wed = _make_mock_adapter(wed_dir, session_wed, execution_mode="mock-live", now_dt=wed_now)
    # 주봉 마스터 전용 장부(weekly_master_positions.json)에는 주봉 마스터 4종목만 등록 (999999 미등록)
    broker_wed.position_ledger.record_buy(ticker="000001", name="섹션1분할", qty=100, price=10000.0, fee_krw=500, section=STRATEGY_SECTION1, entry_date="2026-11-20", market="KOSPI", box_top_stop=9500.0, partial_tp_price=11500.0, time_stop_weeks=12, time_stop_min_ret_pct=3.0, rule_id="S1")
    broker_wed.position_ledger.record_buy(ticker="000002", name="섹션2익절", qty=50, price=10000.0, fee_krw=250, section=STRATEGY_SECTION2, entry_date="2026-11-20", market="KOSPI", box_top_stop=9500.0, target_tp_price=14000.0, time_stop_weeks=8, time_stop_min_ret_pct=0.0, rule_id="S2")
    broker_wed.position_ledger.record_buy(ticker="000003", name="섹션3익절", qty=40, price=10000.0, fee_krw=200, section=STRATEGY_SECTION3, entry_date="2026-11-20", market="KOSDAQ", box_top_stop=9500.0, target_tp_price=13000.0, rule_id="S3")
    broker_wed.position_ledger.record_buy(ticker="000004", name="수요일UP이탈대기", qty=60, price=10000.0, fee_krw=300, section=STRATEGY_SECTION1, entry_date="2026-11-20", market="KOSPI", box_top_stop=9500.0, partial_tp_price=11500.0, time_stop_weeks=12, time_stop_min_ret_pct=3.0, rule_id="S1")

    res_wed = wpt.run_plan_b_mock_session(
        execution_mode="mock-live",
        now_kst=wed_now,
        positions_path=pos_path,
        ledger_path=led_path,
        report_path=rep_path,
        broker_override=broker_wed,
    )
    assert res_wed["friday_flow_executed"] is False
    assert res_wed["foreign_tickers"] == ["999999"]
    orders_wed = {o["ticker"]: o for o in res_wed["kiwoom_orders"]}
    assert set(orders_wed.keys()) == {"000001", "000002", "000003"}
    assert orders_wed["000001"]["requested_qty"] == 50 and orders_wed["000001"]["action_type"] == "PARTIAL_TP"
    assert orders_wed["000002"]["requested_qty"] == 50 and orders_wed["000002"]["action_type"] == "FULL_EXIT"
    assert orders_wed["000003"]["requested_qty"] == 40 and orders_wed["000003"]["action_type"] == "FULL_EXIT"
    assert "000004" not in orders_wed  # 수요일엔 UP 손절 안 나감
    assert "999999" not in orders_wed  # 타 전략 단타 종목은 절대 매도 안 됨!

    # --- B. 금요일 15:15 주봉 UP 손절 + 시간손절(12주<+3%, 8주<0%) + 750만 원/최대 2종목 신규매수 검증 ---
    fri_now = datetime(2026, 12, 11, 15, 16, 0, tzinfo=KST)
    fri_dir = tmp_path / "fri"
    session_fri = _FakeKiwoomSession(deposit_krw=40_000_000, total_equity_krw=50_000_000)
    broker_fri = _make_mock_adapter(fri_dir, session_fri, execution_mode="mock-live", now_dt=fri_now)
    trader_fri = wpt.WeeklyPaperTrader(pt_cfg, broker=broker_fri)
    trader_fri.cash_krw = 15_000_000
    # 손절 대상 3종목 + 유지 1종목(200001, 투자금 7,000,000원)을 전용 장부에 등록
    broker_fri.position_ledger.record_buy(ticker="100001", name="UP이탈", qty=70, price=10000.0, fee_krw=350, section=STRATEGY_SECTION1, entry_date="2026-11-27", box_top_stop=9500.0)
    broker_fri.position_ledger.record_buy(ticker="100002", name="S1시간손절", qty=80, price=10000.0, fee_krw=400, section=STRATEGY_SECTION1, entry_date="2026-09-18", box_top_stop=9200.0)
    broker_fri.position_ledger.record_buy(ticker="100003", name="S2시간손절", qty=90, price=10000.0, fee_krw=450, section=STRATEGY_SECTION2, entry_date="2026-10-16", box_top_stop=9200.0)
    broker_fri.position_ledger.record_buy(ticker="200001", name="유지1", qty=700, price=10000.0, fee_krw=3500, section=STRATEGY_SECTION1, entry_date="2026-12-04", box_top_stop=9500.0)
    trader_fri.positions = {
        "100001": wpt.PaperPosition("100001", "UP이탈", "KOSPI", STRATEGY_SECTION1, "2026-11-27", "2026-11-27", 10000.0, 70, 70, 1.0, 350, 350, 9500.0, False, 11500.0, None, 10300.0, 9400.0, 10, 2.0, 12, 3.0, "S1"),
        "100002": wpt.PaperPosition("100002", "S1시간손절", "KOSPI", STRATEGY_SECTION1, "2026-09-18", "2026-09-18", 10000.0, 80, 80, 1.0, 400, 400, 9200.0, False, 11500.0, None, 10500.0, 10200.0, 60, 12.0, 12, 3.0, "S1"),
        "100003": wpt.PaperPosition("100003", "S2시간손절", "KOSDAQ", STRATEGY_SECTION2, "2026-10-16", "2026-10-16", 10000.0, 90, 90, 1.0, 450, 450, 9200.0, False, None, 14000.0, 10200.0, 9900.0, 40, 8.0, 8, 0.0, "S2"),
        "200001": wpt.PaperPosition("200001", "유지1", "KOSPI", STRATEGY_SECTION1, "2026-12-04", "2026-12-04", 10000.0, 700, 700, 1.0, 3500, 3500, 9500.0, False, 11500.0, None, 10800.0, 10800.0, 5, 1.0, 12, 3.0, "S1"),
    }

    fri_quotes = {
        "100001": {"close": 9400.0, "is_halted": False},
        "100002": {"close": 10200.0, "is_halted": False},
        "100003": {"close": 9900.0, "is_halted": False},
        "200001": {"close": 10800.0, "is_halted": False},
    }
    stop_res = wpt.evaluate_friday_stop_orders(
        trader_fri, broker_fri, fri_quotes, trade_date="2026-12-11"
    )
    stop_map = {o["ticker"]: o for o in stop_res["kiwoom_orders"]}
    assert set(stop_map.keys()) == {"100001", "100002", "100003"}
    assert stop_map["100001"]["requested_qty"] == 70 and "주봉UP이탈손절" in stop_map["100001"]["reason"]
    assert stop_map["100002"]["requested_qty"] == 80 and "시간손절(12주<3%)" in stop_map["100002"]["reason"]
    assert stop_map["100003"]["requested_qty"] == 90 and "시간손절(8주<0%)" in stop_map["100003"]["reason"]
    assert len(trader_fri.positions) == 1  # 유지 1종목(200001) 잔여 -> 최대 1종목 신규 매수 가능 (2종목 한도)

    # 신규 매수: 계좌 전체 자산이 5,000만 원이더라도 종목당 750만 원, 최대 2종목(잔여 1슬롯)만 매수!
    new_sigs = [
        {"section": STRATEGY_SECTION1, "ticker": "200001", "name": "유지1중복", "market": "KOSPI", "signal_close": 10800.0, "box_top": 9500.0, "score": 99},
        {"section": STRATEGY_SECTION1, "ticker": "300001", "name": "신규매수1", "market": "KOSPI", "signal_close": 20000.0, "box_top": 18500.0, "score": 90},
        {"section": STRATEGY_SECTION3, "ticker": "300002", "name": "2종목한도초과미매수", "market": "KOSDAQ", "signal_close": 50000.0, "box_top": 46000.0, "score": 85},
    ]
    buy_res = wpt.execute_friday_new_buys(
        trader_fri,
        broker_fri,
        new_sigs,
        trade_date="2026-12-11",
        total_equity_krw=50_000_000,
        available_cash_krw=40_000_000,
    )
    assert len(buy_res["new_entries"]) == 1
    bought = {e["ticker"]: e for e in buy_res["new_entries"]}
    assert set(bought.keys()) == {"300001"}
    # 종목당 목표예산 7,500,000원 / (20,000 * 1.0005) = 374주
    assert bought["300001"]["qty"] == int(7_500_000 // (20000.0 * 1.0005))
    assert bought["300001"]["invested_krw"] <= 7_500_000
    assert len(trader_fri.positions) == 2  # 최대 2종목 한도 정확 준수
    assert broker_fri.position_ledger.count() == 2
    assert broker_fri.position_ledger.total_invested_krw() <= 15_000_000

    # 리포트 순백색(#FFFFFF) + 키움 주문 로그 + 격리 장부 안내 렌더링 확인
    html_out = rep_path.read_text(encoding="utf-8")
    assert "background: #FFFFFF" in html_out
    assert ALLOWED_MOCK_BASE_URL in html_out
    assert "weekly_master_positions.json" in html_out


def test_shared_account_isolation_daily_rebound_protection_and_self_test(tmp_path: Path):
    """
    같은 모의계좌를 daily_rebound_3m_scanner(단타)와 공유할 때:
      1) 단타 전용 종목은 sync에서 절대 편입되지 않으며, 청산/손절/직접매도 모두 원천 차단
      2) 동일 종목을 양쪽이 함께 보유(주봉마스터 30주 + 단타 20주 = 계좌 50주) 시
         주봉마스터 손절은 정확히 30주만 매도하고 50주 매도 시도는 FOREIGN_POSITION_BLOCKED 차단
      3) 750만 원/종목 · 1,500만 원 총액 · 2종목 한도 초과 차단
      4) run_mock_self_test(live_balance_check=False) 전체 통과
    """
    pt_cfg = wpt.load_paper_trading_config()
    fri_now = datetime(2026, 12, 11, 15, 16, 0, tzinfo=KST)
    session = _FakeKiwoomSession(
        deposit_krw=30_000_000,
        total_equity_krw=50_000_000,
        holdings=[
            # 주봉마스터(30주) + 단타(20주) 동시 보유 종목 (계좌 총 50주)
            {"stk_cd": "005930", "stk_nm": "삼성전자", "rmnd_qty": "50", "trde_able_qty": "50", "pur_pric": "70000", "cur_prc": "-65000", "evlt_amt": "3250000"},
            # 단타(daily_rebound_3m_scanner) 전용 종목 (주봉마스터 장부 미등록)
            {"stk_cd": "035720", "stk_nm": "카카오단타", "rmnd_qty": "200", "trde_able_qty": "200", "pur_pric": "50000", "cur_prc": "-40000", "evlt_amt": "8000000"},
        ],
        quotes={
            "005930": {"stk_nm": "삼성전자", "open_pric": "66000", "high_pric": "66500", "low_pric": "64800", "cur_prc": "-65000", "trde_qty": "1000000"},
            "035720": {"stk_nm": "카카오단타", "open_pric": "41000", "high_pric": "41500", "low_pric": "39800", "cur_prc": "-40000", "trde_qty": "500000"},
        },
    )
    broker = _make_mock_adapter(tmp_path, session, execution_mode="mock-live", now_dt=fri_now)
    # 주봉마스터 장부에 삼성전자 30주만 등록 (박스상단 68,000원 -> 현재가 65,000원 이탈!)
    broker.position_ledger.record_buy(
        ticker="005930",
        name="삼성전자",
        qty=30,
        price=70_000.0,
        fee_krw=1050,
        section=STRATEGY_SECTION1,
        entry_date="2026-11-27",
        box_top_stop=68_000.0,
    )

    trader = wpt.WeeklyPaperTrader(pt_cfg, broker=broker)
    bal = wpt.sync_trader_with_mock_account(trader, broker, trade_date="2026-12-11")
    # 단타 종목(035720)은 격리되어 trader.positions에 절대 편입되지 않음
    assert set(trader.positions.keys()) == {"005930"}
    assert trader.positions["005930"].qty == 30  # 계좌 50주 중 주봉마스터 보유분 30주만 유지!
    assert bal["foreign_tickers"] == ["035720"]
    assert bal["shared_tickers"]["005930"]["foreign_qty"] == 20
    # 전략 가용 현금은 1,500만 원 - 기투자액 한도로 캡핑
    assert trader.cash_krw == 15_000_000 - broker.position_ledger.total_invested_krw()

    # 단타 종목 직접 매도 시도 -> FOREIGN_POSITION_BLOCKED (API 호출 0건)
    foreign_res = broker.place_order(
        OrderRequest("035720", "카카오단타", "SELL", 200, 40000.0, "MARKET", "단타오매도방지", STRATEGY_SECTION1, "2026-12-11", "FULL_EXIT")
    )
    assert foreign_res.status == "FOREIGN_POSITION_BLOCKED"

    # 공유 종목 초과 수량(50주) 매도 시도 -> FOREIGN_POSITION_BLOCKED (단타 20주 보호)
    oversell_res = broker.place_order(
        OrderRequest("005930", "삼성전자", "SELL", 50, 65000.0, "MARKET", "초과매도방지", STRATEGY_SECTION1, "2026-12-11", "FULL_EXIT")
    )
    assert oversell_res.status == "FOREIGN_POSITION_BLOCKED"
    assert len([c for c in session.calls if c["api_id"] == "kt10001"]) == 0

    # 금요일 주봉 UP 이탈 손절 실행 -> 삼성전자 30주만 정확히 매도, 카카오단타(035720) 무접촉!
    stop_res = wpt.evaluate_friday_stop_orders(
        trader,
        broker,
        {"005930": {"close": 65000.0, "is_halted": False}, "035720": {"close": 40000.0, "is_halted": False}},
        trade_date="2026-12-11",
    )
    assert len(stop_res["kiwoom_orders"]) == 1
    assert stop_res["kiwoom_orders"][0]["ticker"] == "005930"
    assert stop_res["kiwoom_orders"][0]["requested_qty"] == 30
    assert stop_res["kiwoom_orders"][0]["status"] == "FILLED"
    assert broker.position_ledger.count() == 0

    # 오프라인 셀프테스트 전 항목 PASS 검증
    st_res = run_mock_self_test(live_balance_check=False)
    assert st_res["all_passed"] is True
    assert all(st_res["checks"].values())


# =============================================================================
# 6. 무창 VBS 런처 & 작업 스케줄러 BAT 순수 7-bit ASCII + Windows CRLF 검증
# =============================================================================
def test_mock_vbs_and_scheduler_bat_pure_ascii_crlf():
    """run_mock_dryrun_silent.vbs, run_mock_live_silent.vbs, 스케줄러 BAT ASCII+CRLF 및 핵심 명령 검증."""
    targets = {
        "run_mock_dryrun_silent.vbs": ["status_bar.hta", "Win32_Process", "--mode dry-run", "weekly_paper_trader.py"],
        "run_mock_live_silent.vbs": ["status_bar.hta", "Win32_Process", "--mode mock-live", "weekly_paper_trader.py"],
        "register_auto_trade_scheduler.bat": ["schtasks", "KRX_WeeklyBox_AutoTrade_1515", "MON,TUE,WED,THU,FRI", "15:15", "run_mock_live_silent.vbs"],
        "unregister_auto_trade_scheduler.bat": ["schtasks", "/Delete", "KRX_WeeklyBox_AutoTrade_1515"],
    }
    for fname, expected_tokens in targets.items():
        path = PROJECT_ROOT / fname
        assert path.exists(), f"Missing launcher/script: {fname}"
        raw = path.read_bytes()
        assert all(b < 128 for b in raw), f"{fname} contains non-ASCII byte"
        assert b"\r\n" in raw, f"{fname} missing CRLF"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{fname} contains bare LF"
        text = raw.decode("ascii")
        for tok in expected_tokens:
            assert tok in text, f"{fname} missing expected token: {tok}"


# =============================================================================
# 7. --wait-until-1515 대기 로직 & GitHub Actions 워크플로우 보안 검증
# =============================================================================
def test_wait_until_1515_and_github_actions_workflow_security():
    """KST 15:15 정각 대기 로직 및 .github/workflows/weekly_auto_trade.yml 보안·설정 검증."""
    from datetime import timedelta

    # 1) 평일 15:05:00 -> 15:15:00 까지 정확히 600초 대기 후 종료
    cur = [datetime(2026, 12, 11, 15, 5, 0, tzinfo=KST)]
    slept: list[float] = []

    def _fake_sleep(sec: float) -> None:
        slept.append(sec)
        cur[0] = cur[0] + timedelta(seconds=sec)

    res_wait = wpt.wait_until_kst_time(
        target_hhmm=(15, 15),
        now_fn=lambda: cur[0],
        sleep_fn=_fake_sleep,
        poll_interval_sec=60.0,
    )
    assert res_wait["waited"] is True
    assert res_wait["waited_sec"] == pytest.approx(600.0)
    assert cur[0].hour == 15 and cur[0].minute == 15

    # 2) 이미 15:15 이후거나 주말이면 대기 0초 즉시 진행
    res_after = wpt.wait_until_kst_time(
        target_hhmm=(15, 15),
        now_fn=lambda: datetime(2026, 12, 11, 15, 16, 0, tzinfo=KST),
        sleep_fn=lambda _: (_ for _ in ()).throw(AssertionError("should not sleep")),
    )
    assert res_after["waited"] is False and res_after["waited_sec"] == 0.0

    res_wknd = wpt.wait_until_kst_time(
        target_hhmm=(15, 15),
        now_fn=lambda: datetime(2026, 12, 12, 15, 5, 0, tzinfo=KST),
        sleep_fn=lambda _: (_ for _ in ()).throw(AssertionError("should not sleep")),
    )
    assert res_wknd["waited"] is False and res_wknd["waited_sec"] == 0.0

    # 3) GitHub Actions 워크플로우 파일 필수 설정 및 보안 가드 검증
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "weekly_auto_trade.yml"
    assert wf_path.exists()
    wf_text = wf_path.read_text(encoding="utf-8")

    # 수동 실행 옵션 및 평일 KST 15:05 cron 활성화 검증
    assert "workflow_dispatch:" in wf_text
    assert "dry-run" in wf_text and "mock-live" in wf_text
    assert "skip_wait:" in wf_text
    assert "\n  schedule:\n" in wf_text
    assert "    - cron: '5 6 * * 1-5'" in wf_text
    assert "#   - cron:" not in wf_text

    # 스케줄(github.event_name == 'schedule') 실행 시 --mode mock-live 및 --wait-until-1515 강제 검증
    assert "EVENT_NAME: ${{ github.event_name }}" in wf_text
    assert 'if [ "${EVENT_NAME}" = "schedule" ]; then' in wf_text
    assert 'RUN_MODE="mock-live"' in wf_text
    assert 'if [ "${EVENT_NAME}" = "schedule" ] || [ "${INPUT_SKIP_WAIT}" != "true" ]; then' in wf_text
    assert "ARGS+=(--wait-until-1515)" in wf_text

    # 환경변수·Secrets·실전 차단·출력 커밋 검증
    assert 'MODE: "MOCK"' in wf_text
    assert 'KIWOOM_BASE_URL: "https://mockapi.kiwoom.com"' in wf_text
    assert "secrets.KIWOOM_APP_KEY" in wf_text
    assert "secrets.KIWOOM_SECRET_KEY" in wf_text
    assert "secrets.KIWOOM_ACCOUNT_NO" in wf_text
    assert "--wait-until-1515" in wf_text
    assert "logs/weekly_master_positions.json" in wf_text
    assert "data/paper_positions.json" in wf_text
    assert "logs/paper_ledger_weekly.csv" in wf_text
    assert "reports/latest_weekly_paper_report.html" in wf_text
    assert "https://api.kiwoom.com" not in wf_text

    # .gitignore: .env 원천 차단 + 최신 리포트 커밋 허용 확인
    gi_lines = [ln.strip() for ln in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert ".env" in gi_lines
    assert "!reports/latest_weekly_paper_report.html" in gi_lines

