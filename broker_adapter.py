"""
가상매매(Paper) 및 키움증권 모의투자 REST API(Kiwoom Mock) 브로커 어댑터 추상화 계층.

핵심 안전 원칙:
  1. 실전 계좌(https://api.kiwoom.com) 접속 및 주문은 코드 차원에서 원천 차단 (LiveOrderBlockedError).
  2. 허용 서버는 오직 키움 모의투자 서버(https://mockapi.kiwoom.com) 단일 호스트뿐이다.
  3. 실행 모드 2종 분리:
     - dry-run (기본값): 모의투자 서버 잔고·시세 조회 및 수량 계산 실동작, 주문 전송 직전만 시뮬레이션 로그
     - mock-live: 모의투자 서버(mockapi.kiwoom.com)로 매수/매도 주문 전송 + 일별 멱등성 가드 적용
  4. 중복 주문 방지:
     - 1차 로컬 멱등성 가드: data/order_idempotency_YYYYMMDD.json 으로 (날짜, 종목코드, 매매방향) 2중 주문 차단.
     - 2차 키움 서버 당일 주문 내역 조회(kt00007): 주문(kt10000/kt10001) 전송 직전 서버 당일 체결·미체결 내역 대조,
       동일 주문 존재 또는 조회 실패 시 DUPLICATE_SERVER_ORDER_SKIPPED 로 안전 차단(Fail-Closed).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import requests

from config import ENV_FILE_PATH, KST, LOGS_DIR, PROJECT_ROOT


# 실계좌(api.kiwoom.com) 주문 전송 영구 차단 플래그 (절대 True로 변경 금지)
LIVE_TRADING_ENABLED: bool = False
# 모의투자 서버(mockapi.kiwoom.com) 전용 주문 허용 플래그
MOCK_TRADING_ENABLED: bool = True

ALLOWED_MOCK_BASE_URL: str = "https://mockapi.kiwoom.com"
ALLOWED_MOCK_HOST: str = "mockapi.kiwoom.com"
FORBIDDEN_LIVE_HOSTS: tuple[str, ...] = ("api.kiwoom.com",)

DEFAULT_TOKEN_CACHE_PATH: Path = PROJECT_ROOT / "data" / "kiwoom_mock_token_cache.json"
DEFAULT_IDEMPOTENCY_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_API_LOG_PATH: Path = LOGS_DIR / "kiwoom_api.log"


class LiveOrderBlockedError(RuntimeError):
    """안전 가드에 의해 실계좌(api.kiwoom.com) 접속 또는 주문 전송이 차단되었을 때 발생."""


class KiwoomApiError(RuntimeError):
    """키움 모의투자 REST API 호출/인증/응답 처리 오류."""


def validate_mock_only_url(base_url: str) -> str:
    """
    허용된 키움 모의투자 서버(https://mockapi.kiwoom.com) 외 모든 URL(특히 api.kiwoom.com)을
    즉시 LiveOrderBlockedError로 원천 차단한다.
    """
    raw = str(base_url or "").strip()
    if not raw:
        return ALLOWED_MOCK_BASE_URL

    parsed = urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    scheme = (parsed.scheme or "").strip().lower()
    path = (parsed.path or "").strip("/")

    if host in FORBIDDEN_LIVE_HOSTS or "api.kiwoom.com" in raw.lower() and host != ALLOWED_MOCK_HOST:
        raise LiveOrderBlockedError(
            f"실전 계좌 서버({raw})는 원천 차단되어 있습니다. "
            f"오직 모의투자 서버({ALLOWED_MOCK_BASE_URL})만 허용됩니다."
        )

    if scheme != "https" or host != ALLOWED_MOCK_HOST or parsed.port is not None or path:
        raise LiveOrderBlockedError(
            f"허용되지 않은 키움 API 서버 주소입니다: {raw!r}. "
            f"오직 모의투자 서버({ALLOWED_MOCK_BASE_URL})만 허용됩니다."
        )

    return ALLOWED_MOCK_BASE_URL


def load_env_file(env_path: Path | str | None = None) -> dict[str, str]:
    """
    외부 의존성 없이 .env 파일의 KEY=VALUE 항목을 안전하게 파싱한다.
    (시스템 환경변수가 이미 설정되어 있으면 환경변수를 우선하되, 호출자 격리를 위해 dict 반환)
    """
    values: dict[str, str] = {}
    path = Path(env_path) if env_path is not None else ENV_FILE_PATH
    if not path.exists():
        return values

    try:
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            values[key] = val
    except Exception:
        return values
    return values


def _parse_kiwoom_abs_float(raw: Any) -> float | None:
    """키움 부호 접두어('+73100', '-71200', '73,100') 가격/수량을 양수 float으로 파싱."""
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "")
    if not text:
        return None
    try:
        return abs(float(text))
    except ValueError:
        return None


def _parse_kiwoom_signed_float(raw: Any) -> float | None:
    """손익·수익률 등 부호 유지가 필요한 키움 숫자 문자열 파싱."""
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "").replace("%", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_ticker(raw: Any) -> str:
    """키움 종목코드('A005930' 또는 '5930')를 6자리 순수 코드('005930')로 정규화."""
    s = str(raw or "").strip().upper()
    if s.startswith("A") and len(s) >= 2:
        s = s[1:]
    return s.zfill(6) if s.isdigit() else s


_PRICE_MATCH_TOL: float = 1e-6


def _norm_order_date(raw: Any, default_yyyymmdd: str) -> str:
    """주문일자 문자열을 YYYYMMDD 8자리로 정규화."""
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    if len(digits) >= 8:
        return digits[:8]
    return default_yyyymmdd


def _norm_order_no_key(raw: Any) -> str:
    """주문번호 비교 키 정규화 (선행 0 제거, '0000000'은 빈 문자열)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    stripped = s.lstrip("0")
    return stripped


def _parse_kiwoom_order_side(item: dict[str, Any]) -> str:
    """키움 주문/체결 행에서 매매구분('BUY' | 'SELL' | '') 추출."""
    for key in ("io_tp_nm", "ord_tp_nm", "trde_tp_nm", "side", "buy_sell_nm"):
        text = str(item.get(key) or "").strip()
        if not text:
            continue
        upper = text.upper()
        if "매수" in text or "BUY" in upper:
            return "BUY"
        if "매도" in text or "SELL" in upper:
            return "SELL"
    sell_tp = str(item.get("sell_tp") or item.get("buy_sell_tp") or "").strip()
    if sell_tp == "2":
        return "BUY"
    if sell_tp == "1":
        return "SELL"
    return ""


def _is_kiwoom_cancel_or_reject_row(item: dict[str, Any]) -> bool:
    """취소·거부 주문 행 여부 판정 (체결·미체결은 False)."""
    for key in ("io_tp_nm", "ord_stt", "ord_stat", "mdfy_cncl_tp", "cncl_tp", "status"):
        text = str(item.get(key) or "").strip()
        if not text:
            continue
        upper = text.upper()
        if any(tok in text for tok in ("취소", "거부")) or any(
            tok in upper for tok in ("CANCEL", "REJECT")
        ):
            return True
    return False


def _is_kiwoom_market_order_row(item: dict[str, Any], ord_uv: float) -> bool:
    """키움 주문/체결 행이 시장가 주문인지 판정."""
    for key in ("trde_tp", "trde_tp_nm", "ord_tp", "order_type"):
        text = str(item.get(key) or "").strip()
        if not text:
            continue
        upper = text.upper()
        if "시장가" in text or "MARKET" in upper or upper in ("3", "03"):
            return True
        if "지정가" in text or "보통" in text or "LIMIT" in upper or upper in ("0", "00"):
            return False
    return ord_uv <= 0.0


def round_to_krx_tick(price: float, *, direction: str = "nearest") -> int:
    """KRX 통합 호가단위(2023년 개정 기준)로 주문 단가를 반올림/내림/올림 보정."""
    px = float(price)
    if px <= 0:
        return 0
    if px < 2_000:
        tick = 1
    elif px < 5_000:
        tick = 5
    elif px < 20_000:
        tick = 10
    elif px < 50_000:
        tick = 50
    elif px < 200_000:
        tick = 100
    elif px < 500_000:
        tick = 500
    else:
        tick = 1_000

    if direction == "up":
        return int(((int(px) + tick - 1) // tick) * tick)
    if direction == "down":
        return int((int(px) // tick) * tick)
    return int(round(px / tick) * tick)


def resolve_kiwoom_order_params(
    *,
    side: str,
    price: float,
    order_type: str,
    now_kst: datetime,
) -> dict[str, Any]:
    """
    시간대별 안전한 키움 주문 유형(trde_tp)과 주문 단가(ord_uv)를 결정한다.
      - 정규장 연속매매 (평일 09:00 ~ 15:19:59, 금요일 15:15~15:19 포함):
          · MARKET / MARKET_OPEN / MARKET_CLOSE -> 시장가(trde_tp="3", ord_uv="")
          · LIMIT -> 지정가(trde_tp="0", ord_uv=KRX 호가단위 보정가)
      - 장마감 동시호가 (평일 15:20:00 ~ 15:30:00):
          · 시장가 주문 거부·슬리피지 위험 방어를 위해 KRX 호가단위 지정가(trde_tp="0")로 자동 안전 전환
      - 장외 시간 / 주말:
          · session_open=False 반환 (지정가 파라미터 산출, 실주문 시 안전 차단 가능)
    """
    norm_side = str(side).strip().upper()
    norm_type = str(order_type).strip().upper()
    tick_px = round_to_krx_tick(price, direction="nearest")

    if now_kst.weekday() >= 5:
        return {
            "session_open": False,
            "is_closing_auction": False,
            "trde_tp": "0",
            "ord_uv": str(tick_px),
            "order_type_label": "주말/휴장(지정가 대기)",
        }

    hm = (now_kst.hour, now_kst.minute)
    if (9, 0) <= hm < (15, 20):
        if norm_type in ("MARKET", "MARKET_OPEN", "MARKET_CLOSE"):
            return {
                "session_open": True,
                "is_closing_auction": False,
                "trde_tp": "3",
                "ord_uv": "",
                "order_type_label": "정규장 시장가(trde_tp=3)",
            }
        return {
            "session_open": True,
            "is_closing_auction": False,
            "trde_tp": "0",
            "ord_uv": str(tick_px),
            "order_type_label": f"정규장 지정가({tick_px:,}원)",
        }

    if (15, 20) <= hm <= (15, 30):
        # 동시호가 시간대 안전 처리: 시장가 대신 현재가 기준 KRX 호가단위 지정가 전환
        # (매수는 1틱 여유 없이 현재가 보정, 매도 역시 현재가 호가단위 보정)
        safe_px = round_to_krx_tick(
            price,
            direction="up" if norm_side == "BUY" else "down",
        )
        return {
            "session_open": True,
            "is_closing_auction": True,
            "trde_tp": "0",
            "ord_uv": str(safe_px),
            "order_type_label": f"동시호가 안전 지정가({safe_px:,}원)",
        }

    return {
        "session_open": False,
        "is_closing_auction": False,
        "trde_tp": "0",
        "ord_uv": str(tick_px),
        "order_type_label": "정규장 외 시간(주문 불가)",
    }


class RateLimiter:
    """스레드 안전 슬라이딩 윈도우 초당 호출 제한기 (키움 REST 최대 5회/초 준수)."""

    def __init__(
        self,
        max_calls_per_sec: float = 4.5,
        *,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if max_calls_per_sec <= 0:
            raise ValueError("max_calls_per_sec must be > 0")
        capped = min(float(max_calls_per_sec), 5.0)
        self.max_calls = max(1, int(capped))
        self.window_sec = self.max_calls / capped
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            while True:
                now = self._clock()
                while self._timestamps and (now - self._timestamps[0]) >= self.window_sec:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_calls:
                    self._timestamps.append(now)
                    return
                wait_sec = self.window_sec - (now - self._timestamps[0])
                if wait_sec > 0:
                    self._sleep(wait_sec)


@dataclass(frozen=True)
class OrderRequest:
    ticker: str
    name: str
    side: str                  # "BUY" | "SELL"
    qty: int
    price: float
    order_type: str            # "MARKET_OPEN" | "LIMIT" | "MARKET_CLOSE" | "MARKET"
    reason: str
    section: str
    trade_date: str            # "YYYY-MM-DD"
    action_type: str = ""      # ""(자동추론) | "BUY" | "PARTIAL_TP" | "FULL_EXIT"


@dataclass(frozen=True)
class OrderFill:
    order_id: str
    ticker: str
    name: str
    side: str
    requested_qty: int
    filled_qty: int
    fill_price: float
    gross_amount_krw: int
    fee_amount_krw: int
    net_cash_delta_krw: int    # BUY: 음수(현금 유출), SELL: 양수(현금 유입)
    status: str                # "FILLED" | "REJECTED" | "DRY_RUN" | "DUPLICATE_BLOCKED" | "DUPLICATE_SERVER_ORDER_SKIPPED"
    message: str
    trade_date: str
    timestamp_kst: str
    broker_order_no: str = ""
    action_type: str = ""


def infer_action_type(req: OrderRequest) -> str:
    """주문 요청의 멱등성 방향 키(BUY | PARTIAL_TP | FULL_EXIT) 정규화."""
    explicit = str(req.action_type or "").strip().upper()
    if explicit in ("BUY", "PARTIAL_TP", "FULL_EXIT"):
        return explicit
    side = str(req.side or "").strip().upper()
    if side == "BUY":
        return "BUY"
    reason_u = str(req.reason or "").upper()
    if "분할" in str(req.reason or "") or "PARTIAL" in reason_u:
        return "PARTIAL_TP"
    return "FULL_EXIT"


class OrderIdempotencyGuard:
    """
    일별 중복 주문 방지(멱등성) 가드.
    - 저장 경로: data/order_idempotency_YYYYMMDD.json
    - 차단 키: (YYYYMMDD, 6자리 종목코드, 방향[BUY|PARTIAL_TP|FULL_EXIT])
    """

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_IDEMPOTENCY_DIR
        self._lock = threading.Lock()

    @staticmethod
    def _norm_date(trade_date: str) -> str:
        digits = "".join(ch for ch in str(trade_date or "") if ch.isdigit())
        if len(digits) >= 8:
            return digits[:8]
        return datetime.now(KST).strftime("%Y%m%d")

    def file_path(self, trade_date: str) -> Path:
        return self.data_dir / f"order_idempotency_{self._norm_date(trade_date)}.json"

    @classmethod
    def make_key(cls, trade_date: str, ticker: str, action_type: str) -> str:
        return f"{cls._norm_date(trade_date)}:{_normalize_ticker(ticker)}:{str(action_type).strip().upper()}"

    def _load(self, trade_date: str) -> dict[str, Any]:
        path = self.file_path(trade_date)
        if not path.exists():
            return {"date": self._norm_date(trade_date), "orders": {}}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("orders"), dict):
                return raw
        except Exception:
            pass
        return {"date": self._norm_date(trade_date), "orders": {}}

    def is_duplicate(self, trade_date: str, ticker: str, action_type: str) -> bool:
        with self._lock:
            data = self._load(trade_date)
            key = self.make_key(trade_date, ticker, action_type)
            return key in data.get("orders", {})

    def record(
        self,
        trade_date: str,
        ticker: str,
        action_type: str,
        meta: dict[str, Any] | None = None,
    ) -> Path:
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            data = self._load(trade_date)
            key = self.make_key(trade_date, ticker, action_type)
            rec = {
                "ticker": _normalize_ticker(ticker),
                "action_type": str(action_type).strip().upper(),
                "recorded_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
            }
            if meta:
                rec.update(meta)
            data.setdefault("orders", {})[key] = rec
            path = self.file_path(trade_date)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return path

    def list_records(self, trade_date: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._load(trade_date).get("orders", {}))


class BaseBrokerAdapter(ABC):
    """가상매매·키움 모의투자 API 공용 브로커 인터페이스."""

    mode: str = "base"

    @abstractmethod
    def get_quote(self, ticker: str, as_of_date: str | None = None) -> dict[str, Any] | None:
        """종목의 최신/지정일 시세(open, high, low, close, volume) 조회."""

    @abstractmethod
    def place_order(self, req: OrderRequest) -> OrderFill:
        """매수/매도 주문 실행."""

    @abstractmethod
    def get_account_summary(self) -> dict[str, Any]:
        """계좌 상태 요약 반환."""


class PaperBrokerAdapter(BaseBrokerAdapter):
    """
    로컬 시세 기반 100% 오프라인 가상 체결 어댑터 (기본 활성화).
    왕복 거래비용 0.30%를 매수(0.05%) / 매도(0.25%)로 분할 반영한다.
    """

    mode: str = "paper"

    def __init__(
        self,
        *,
        initial_capital_krw: int = 30_000_000,
        buy_cost_pct: float = 0.05,
        sell_cost_pct: float = 0.25,
        quote_provider: Any | None = None,
    ) -> None:
        self.initial_capital_krw = int(initial_capital_krw)
        self.buy_cost_rate = float(buy_cost_pct) / 100.0
        self.sell_cost_rate = float(sell_cost_pct) / 100.0
        self._quote_provider = quote_provider
        self._seq = 0
        self.order_history: list[OrderFill] = []

    def set_quote_provider(self, provider: Any) -> None:
        self._quote_provider = provider

    def get_quote(self, ticker: str, as_of_date: str | None = None) -> dict[str, Any] | None:
        if self._quote_provider is None:
            return None
        if callable(self._quote_provider):
            return self._quote_provider(str(ticker).zfill(6), as_of_date)
        if isinstance(self._quote_provider, dict):
            return self._quote_provider.get(str(ticker).zfill(6))
        return None

    def place_order(self, req: OrderRequest) -> OrderFill:
        ts_now = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
        side = str(req.side).upper()
        action_type = infer_action_type(req)
        self._seq += 1
        oid = f"PAPER-{req.trade_date.replace('-', '')}-{self._seq:04d}"

        if req.qty <= 0 or req.price <= 0 or side not in ("BUY", "SELL"):
            fill = OrderFill(
                order_id=oid,
                ticker=str(req.ticker).zfill(6),
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=0,
                fee_amount_krw=0,
                net_cash_delta_krw=0,
                status="REJECTED",
                message="유효하지 않은 수량/가격/매매구분",
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                action_type=action_type,
            )
            self.order_history.append(fill)
            return fill

        fill_price = float(req.price)
        gross_krw = int(round(req.qty * fill_price))
        if side == "BUY":
            fee_krw = int(round(gross_krw * self.buy_cost_rate))
            cash_delta = -(gross_krw + fee_krw)
        else:
            fee_krw = int(round(gross_krw * self.sell_cost_rate))
            cash_delta = gross_krw - fee_krw

        fill = OrderFill(
            order_id=oid,
            ticker=str(req.ticker).zfill(6),
            name=req.name,
            side=side,
            requested_qty=int(req.qty),
            filled_qty=int(req.qty),
            fill_price=fill_price,
            gross_amount_krw=gross_krw,
            fee_amount_krw=fee_krw,
            net_cash_delta_krw=cash_delta,
            status="FILLED",
            message=f"가상 체결 완료 ({req.order_type} · {req.reason})",
            trade_date=req.trade_date,
            timestamp_kst=ts_now,
            action_type=action_type,
        )
        self.order_history.append(fill)
        return fill

    def get_account_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "initial_capital_krw": self.initial_capital_krw,
            "buy_cost_pct": round(self.buy_cost_rate * 100.0, 4),
            "sell_cost_pct": round(self.sell_cost_rate * 100.0, 4),
            "total_orders": len(self.order_history),
        }


def _parse_token_expires(payload: dict[str, Any], now: datetime) -> datetime:
    """키움 OAuth 응답의 expires_dt(YYYYMMDDHHMMSS) 또는 expires_in(초) 파싱."""
    raw_dt = payload.get("expires_dt")
    if raw_dt:
        text = str(raw_dt).strip()
        for fmt in ("%Y%m%d%H%M%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                parsed = datetime.strptime(text, fmt)
                return parsed.replace(tzinfo=now.tzinfo)
            except ValueError:
                continue
    raw_in = payload.get("expires_in")
    if raw_in is not None:
        try:
            return now + timedelta(seconds=int(raw_in))
        except (TypeError, ValueError):
            pass
    return now + timedelta(hours=12)


class KiwoomApiAdapter(BaseBrokerAdapter):
    """
    키움증권 모의투자 REST API 전용 브로커 어댑터.

    안전 가드:
      - API 베이스 URL은 오직 https://mockapi.kiwoom.com 만 허용 (api.kiwoom.com 설정 시 즉시 예외).
      - execution_mode="dry-run" (기본값): 모의투자 서버 잔고·시세 조회 실동작, 주문 직전만 시뮬레이션 로그.
      - execution_mode="mock-live": 모의투자 서버(mockapi.kiwoom.com)로 실제 모의 매수/매도 주문 전송.
      - 기존 호환: execution_mode 생략 상태에서 dry_run=False 호출 시 LiveOrderBlockedError 발생.
    """

    mode: str = "kiwoom_api"

    OAUTH_ENDPOINT = "/oauth2/token"
    ACCOUNT_ENDPOINT = "/api/dostk/acnt"
    STKINFO_ENDPOINT = "/api/dostk/stkinfo"
    CHART_ENDPOINT = "/api/dostk/chart"
    ORDER_ENDPOINT = "/api/dostk/ordr"

    TR_DEPOSIT = "kt00001"
    TR_DAILY_ORDERS = "kt00007"
    TR_BALANCE = "kt00018"
    TR_QUOTE = "ka10001"
    TR_DAILY_CHART = "ka10081"
    TR_BUY_ORDER = "kt10000"
    TR_SELL_ORDER = "kt10001"

    def __init__(
        self,
        *,
        app_key: str = "",
        app_secret: str = "",
        account_no: str = "",
        base_url: str = ALLOWED_MOCK_BASE_URL,
        is_mock_server: bool = True,
        dry_run: bool = True,
        execution_mode: str | None = None,
        buy_cost_pct: float = 0.05,
        sell_cost_pct: float = 0.25,
        max_requests_per_sec: float = 4.5,
        request_timeout_sec: float = 10.0,
        retry_max_attempts: int = 3,
        retry_backoff_sec: float = 0.5,
        token_refresh_margin_sec: int = 300,
        token_cache_path: Path | str | None = DEFAULT_TOKEN_CACHE_PATH,
        idempotency_dir: Path | str | None = DEFAULT_IDEMPOTENCY_DIR,
        error_log_path: Path | str | None = DEFAULT_API_LOG_PATH,
        enforce_market_hours: bool = False,
        session: requests.Session | None = None,
        rate_limiter: RateLimiter | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        # 1) 실전 서버(api.kiwoom.com) 원천 차단 (생성 시점 하드 검증)
        if not bool(is_mock_server):
            raise LiveOrderBlockedError(
                "실전 서버(is_mock_server=False) 연결 및 주문은 원천 차단되어 있습니다. "
                f"오직 모의투자 서버({ALLOWED_MOCK_BASE_URL})만 사용할 수 있습니다."
            )
        self.base_url: str = validate_mock_only_url(base_url)

        # 2) 실행 모드 검증 (dry-run vs mock-live; 기존 dry_run=False 호환 차단 유지)
        if execution_mode is None:
            if not dry_run and not LIVE_TRADING_ENABLED:
                raise LiveOrderBlockedError(
                    "안전 가드 작동: 실계좌 주문 전송(dry_run=False)은 차단되어 있습니다. "
                    "모의투자 주문을 보내려면 execution_mode='mock-live' 와 모의투자 서버를 명시해 주세요."
                )
            self.execution_mode = "dry-run"
            self.dry_run = True
            self.mode = "kiwoom_api"
        else:
            norm_mode = str(execution_mode).strip().lower().replace("_", "-")
            if norm_mode in ("live", "real", "prod", "production"):
                raise LiveOrderBlockedError(
                    f"실전 매매 모드({execution_mode})는 원천 차단되어 있습니다. "
                    "dry-run 또는 mock-live 만 사용할 수 있습니다."
                )
            if norm_mode == "dry-run":
                self.execution_mode = "dry-run"
                self.dry_run = True
                self.mode = "kiwoom_mock_dry_run"
            elif norm_mode == "mock-live":
                if not MOCK_TRADING_ENABLED:
                    raise LiveOrderBlockedError("모의투자 주문 전송이 비활성화되어 있습니다.")
                self.execution_mode = "mock-live"
                self.dry_run = False
                self.mode = "kiwoom_mock_live"
            else:
                raise ValueError(
                    f"지원하지 않는 실행 모드입니다: {execution_mode!r} ('dry-run' 또는 'mock-live')"
                )

        self.app_key = str(app_key or "").strip()
        self.app_secret = str(app_secret or "").strip()
        self.account_no = str(account_no or "").strip()
        self.is_mock_server = True
        self.buy_cost_rate = float(buy_cost_pct) / 100.0
        self.sell_cost_rate = float(sell_cost_pct) / 100.0
        self.request_timeout_sec = float(request_timeout_sec)
        self.retry_max_attempts = max(1, int(retry_max_attempts))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.token_refresh_margin_sec = int(token_refresh_margin_sec)
        self.token_cache_path = Path(token_cache_path) if token_cache_path is not None else None
        self.error_log_path = Path(error_log_path) if error_log_path is not None else DEFAULT_API_LOG_PATH
        self.enforce_market_hours = bool(enforce_market_hours)

        self._session = session or requests.Session()
        self._sleep = sleep_fn or time.sleep
        self._now_fn = now_fn or (lambda: datetime.now(KST))
        self._limiter = rate_limiter or RateLimiter(
            max_calls_per_sec=max_requests_per_sec,
            sleep_fn=self._sleep,
        )
        self.idempotency_guard = OrderIdempotencyGuard(idempotency_dir)

        self._access_token: str = ""
        self._token_type: str = "Bearer"
        self._token_expires_at: datetime | None = None
        self._seq = 0
        self.dry_run_log: list[OrderFill] = []
        self.order_history: list[OrderFill] = []

        self._load_token_cache()

    @classmethod
    def from_env(
        cls,
        *,
        execution_mode: str = "dry-run",
        env_path: Path | str | None = ENV_FILE_PATH,
        **kwargs: Any,
    ) -> "KiwoomApiAdapter":
        """
        .env 및 환경변수에서 키움 모의투자 인증 정보를 로드해 어댑터를 생성한다.
        - daily_rebound_3m_scanner와 동일한 키 이름 우선:
            KIWOOM_APP_KEY, KIWOOM_SECRET_KEY, MODE=MOCK, KIWOOM_BASE_URL, KIWOOM_ACCOUNT_NO
        - 하위 호환 폴백:
            KIWOOM_MOCK_APP_KEY, KIWOOM_MOCK_APP_SECRET, KIWOOM_APP_SECRET, KIWOOM_MOCK_ACCOUNT_NO
        - MODE=LIVE/REAL 또는 api.kiwoom.com 설정 시 즉시 LiveOrderBlockedError 발생.
        """
        file_env = load_env_file(env_path)

        def _get(key: str, default: str = "") -> str:
            val = os.getenv(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
            return str(file_env.get(key, default)).strip()

        raw_mode = _get("MODE", "MOCK").upper()
        if raw_mode != "MOCK":
            raise LiveOrderBlockedError(
                f".env의 MODE={raw_mode!r} 설정은 차단되었습니다. "
                "실전 계좌 보호를 위해 오직 MODE=MOCK 만 허용됩니다."
            )

        base_url = _get("KIWOOM_BASE_URL", ALLOWED_MOCK_BASE_URL)
        validate_mock_only_url(base_url)

        app_key = _get("KIWOOM_APP_KEY") or _get("KIWOOM_MOCK_APP_KEY")
        app_secret = (
            _get("KIWOOM_SECRET_KEY")
            or _get("KIWOOM_MOCK_APP_SECRET")
            or _get("KIWOOM_APP_SECRET")
        )
        account_no = _get("KIWOOM_ACCOUNT_NO") or _get("KIWOOM_MOCK_ACCOUNT_NO")

        return cls(
            app_key=app_key,
            app_secret=app_secret,
            account_no=account_no,
            base_url=base_url,
            is_mock_server=True,
            execution_mode=execution_mode,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # 내부 안전 가드 · 로깅 · 토큰 캐시
    # -------------------------------------------------------------------------
    def _assert_mock_url_only(self) -> str:
        """모든 네트워크 요청 직전 모의투자 단일 URL 여부를 재검증."""
        if not self.is_mock_server:
            raise LiveOrderBlockedError("실전 서버 호출이 차단되었습니다.")
        return validate_mock_only_url(self.base_url)

    def _log_api(self, level: str, message: str) -> None:
        try:
            self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
            ts = self._now_fn().strftime("%Y-%m-%d %H:%M:%S KST")
            with self.error_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{ts}] [{level}] [{self.execution_mode}] {message}\n")
        except Exception:
            pass

    def _is_token_valid(self) -> bool:
        if not self._access_token or self._token_expires_at is None:
            return False
        now = self._now_fn()
        exp = self._token_expires_at
        if exp.tzinfo is None and now.tzinfo is not None:
            exp = exp.replace(tzinfo=now.tzinfo)
        elif exp.tzinfo is not None and now.tzinfo is None:
            now = now.replace(tzinfo=exp.tzinfo)
        return (now + timedelta(seconds=self.token_refresh_margin_sec)) < exp

    def _load_token_cache(self) -> None:
        if self.token_cache_path is None or not self.token_cache_path.exists():
            return
        try:
            data = json.loads(self.token_cache_path.read_text(encoding="utf-8"))
            if data.get("base_url") != self.base_url:
                return
            tok = str(data.get("token", "")).strip()
            exp = datetime.fromisoformat(str(data["expires_at"]))
            self._access_token = tok
            self._token_type = str(data.get("token_type", "Bearer"))
            self._token_expires_at = exp
            if not self._is_token_valid():
                self._access_token = ""
                self._token_expires_at = None
        except Exception:
            self._access_token = ""
            self._token_expires_at = None

    def _save_token_cache(self) -> None:
        if self.token_cache_path is None or not self._access_token or self._token_expires_at is None:
            return
        try:
            self.token_cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "base_url": self.base_url,
                "token": self._access_token,
                "token_type": self._token_type,
                "expires_at": self._token_expires_at.isoformat(),
            }
            self.token_cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def invalidate_token(self) -> None:
        self._access_token = ""
        self._token_expires_at = None
        if self.token_cache_path is not None and self.token_cache_path.exists():
            try:
                self.token_cache_path.unlink()
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # 1) OAuth 토큰 발급 / 캐싱 (mockapi.kiwoom.com 전용)
    # -------------------------------------------------------------------------
    def get_access_token(self, *, force_refresh: bool = False) -> str:
        """키움 모의투자 OAuth2 접근 토큰 발급 및 캐싱."""
        base = self._assert_mock_url_only()
        if not force_refresh and self._is_token_valid():
            return self._access_token

        if not self.app_key or not self.app_secret:
            raise KiwoomApiError(
                "KIWOOM_APP_KEY / KIWOOM_SECRET_KEY가 설정되지 않았습니다. "
                ".env 파일에 키움 모의투자 앱키와 시크릿키를 입력해 주세요."
            )

        url = f"{base}{self.OAUTH_ENDPOINT}"
        headers = {"Content-Type": "application/json;charset=UTF-8"}
        body = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "secretkey": self.app_secret,
        }

        last_exc: Exception | None = None
        for attempt in range(self.retry_max_attempts):
            self._limiter.acquire()
            try:
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=self.request_timeout_sec,
                )
            except requests.RequestException as exc:
                last_exc = exc
                self._log_api("WARN", f"OAuth 네트워크 오류 (시도 {attempt + 1}): {exc}")
                if attempt + 1 < self.retry_max_attempts:
                    self._sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise KiwoomApiError(f"키움 모의 OAuth 토큰 요청 네트워크 오류: {exc}") from exc

            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = KiwoomApiError(f"HTTP {resp.status_code}: {resp.text}")
                self._log_api("WARN", f"OAuth HTTP {resp.status_code} (시도 {attempt + 1})")
                if attempt + 1 < self.retry_max_attempts:
                    self._sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise KiwoomApiError(f"키움 모의 OAuth 발급 재시도 초과 (HTTP {resp.status_code})")

            if resp.status_code != 200:
                self._log_api("ERROR", f"OAuth 실패 HTTP {resp.status_code}: {resp.text}")
                raise KiwoomApiError(f"키움 모의 OAuth 발급 실패 (HTTP {resp.status_code}): {resp.text}")

            try:
                data = resp.json()
            except ValueError as exc:
                raise KiwoomApiError(f"키움 OAuth 응답 JSON 파싱 실패: {resp.text}") from exc

            token = str(data.get("token") or data.get("access_token") or "").strip()
            if not token:
                msg = data.get("return_msg") or data.get("message") or str(data)
                self._log_api("ERROR", f"OAuth 토큰 누락: {msg}")
                raise KiwoomApiError(f"키움 OAuth 응답에 접근토큰이 없습니다: {msg}")

            now = self._now_fn()
            self._access_token = token
            self._token_type = str(data.get("token_type") or "Bearer")
            self._token_expires_at = _parse_token_expires(data, now)
            self._save_token_cache()
            return self._access_token

        raise KiwoomApiError(f"키움 모의 OAuth 발급 실패: {last_exc}")

    def authenticate(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """OAuth 토큰 발급/상태 확인 (키 미설정 dry-run 단독 테스트 시 기존 호환 반환)."""
        self._assert_mock_url_only()
        if not self.app_key or not self.app_secret:
            if self.dry_run:
                return {
                    "authenticated": False,
                    "dry_run": True,
                    "server": "mock",
                    "base_url": self.base_url,
                    "message": "키움 모의 API 키 미설정 (Dry-run 오프라인 상태)",
                }
            raise KiwoomApiError("KIWOOM_APP_KEY / KIWOOM_SECRET_KEY가 설정되지 않았습니다.")

        token = self.get_access_token(force_refresh=force_refresh)
        return {
            "authenticated": bool(token),
            "dry_run": self.dry_run,
            "server": "mock",
            "base_url": self.base_url,
            "expires_at": self._token_expires_at.isoformat() if self._token_expires_at else "",
            "message": "키움 모의투자 OAuth 토큰 발급 완료",
        }

    # -------------------------------------------------------------------------
    # 공용 TR POST 호출기 (RateLimit + 401 갱신 + 429/5xx 지수 백오프 + 로깅)
    # -------------------------------------------------------------------------
    def _post_tr(
        self,
        endpoint: str,
        api_id: str,
        body: dict[str, Any],
        *,
        cont_yn: str = "N",
        next_key: str = "",
        allow_retry: bool = True,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        base = self._assert_mock_url_only()
        url = f"{base}{endpoint}"
        attempts = self.retry_max_attempts if allow_retry else 1
        token_refreshed = False
        last_err: Exception | None = None

        for attempt in range(attempts):
            token = self.get_access_token()
            headers = {
                "Content-Type": "application/json;charset=UTF-8",
                "authorization": f"{self._token_type} {token}",
                "api-id": api_id,
                "cont-yn": cont_yn,
                "next-key": next_key,
            }
            self._limiter.acquire()
            try:
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=self.request_timeout_sec,
                )
            except requests.RequestException as exc:
                last_err = exc
                self._log_api("WARN", f"TR {api_id} 네트워크 오류 (시도 {attempt + 1}): {exc}")
                if attempt + 1 < attempts:
                    self._sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise KiwoomApiError(f"키움 TR({api_id}) 네트워크 오류: {exc}") from exc

            if resp.status_code == 401 and not token_refreshed:
                token_refreshed = True
                self._log_api("WARN", f"TR {api_id} HTTP 401 -> OAuth 토큰 강제 재발급")
                self.get_access_token(force_refresh=True)
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = KiwoomApiError(f"HTTP {resp.status_code}: {resp.text}")
                self._log_api("WARN", f"TR {api_id} HTTP {resp.status_code} (시도 {attempt + 1})")
                if attempt + 1 < attempts:
                    self._sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise KiwoomApiError(f"키움 TR({api_id}) 재시도 초과: HTTP {resp.status_code}")

            if resp.status_code != 200:
                self._log_api("ERROR", f"TR {api_id} HTTP {resp.status_code}: {resp.text}")
                raise KiwoomApiError(f"키움 TR({api_id}) 실패 (HTTP {resp.status_code}): {resp.text}")

            try:
                data = resp.json()
            except ValueError as exc:
                self._log_api("ERROR", f"TR {api_id} JSON 파싱 실패: {resp.text}")
                raise KiwoomApiError(f"키움 TR({api_id}) JSON 파싱 실패: {resp.text}") from exc

            ret_code = data.get("return_code")
            if ret_code is not None and str(ret_code).strip() not in ("0", "0000", ""):
                msg = str(data.get("return_msg") or data.get("message") or "")
                self._log_api("ERROR", f"TR {api_id} 오류(code={ret_code}): {msg}")
                raise KiwoomApiError(f"키움 TR({api_id}) 오류(code={ret_code}): {msg}")

            resp_headers = {str(k).lower(): str(v) for k, v in resp.headers.items()}
            return data, resp_headers

        raise KiwoomApiError(f"키움 TR({api_id}) 호출 실패: {last_err}")

    # -------------------------------------------------------------------------
    # 2) 모의계좌 예수금 및 보유 종목 잔고 실시간 조회 (kt00001 + kt00018)
    # -------------------------------------------------------------------------
    def get_deposit(self) -> dict[str, int]:
        """모의계좌 예수금 / 주문가능금액 조회 (kt00001)."""
        payload, _ = self._post_tr(
            self.ACCOUNT_ENDPOINT,
            self.TR_DEPOSIT,
            {"qry_tp": "3"},
        )
        entr = int(round(_parse_kiwoom_abs_float(payload.get("entr")) or 0.0))
        ord_alow = int(round(_parse_kiwoom_abs_float(payload.get("ord_alow_amt")) or 0.0))
        d2_entr = int(round(_parse_kiwoom_abs_float(payload.get("d2_entra")) or entr))
        # 주문가능금액이 0이고 예수금이 양수면 예수금을 보수적 폴백으로 사용
        usable_cash = ord_alow if ord_alow > 0 else entr
        return {
            "deposit_krw": entr,
            "orderable_cash_krw": usable_cash,
            "d2_deposit_krw": d2_entr,
        }

    def get_account_balance(self, *, max_pages: int = 10) -> dict[str, Any]:
        """
        모의계좌 예수금(kt00001) + 보유 종목 잔고·총평가자산(kt00018) 실시간 조회.
        dry-run과 mock-live 모두 모의투자 서버에서 실동작한다.
        """
        deposit_info = self.get_deposit()

        holdings: list[dict[str, Any]] = []
        prsm_asset = 0
        tot_eval = 0
        tot_pur = 0
        tot_pnl = 0

        cont_yn = "N"
        next_key = ""
        for _ in range(max(1, int(max_pages))):
            payload, resp_headers = self._post_tr(
                self.ACCOUNT_ENDPOINT,
                self.TR_BALANCE,
                {"qry_tp": "1", "dmst_stex_tp": "KRX"},
                cont_yn=cont_yn,
                next_key=next_key,
            )
            if cont_yn == "N":
                prsm_asset = int(round(_parse_kiwoom_abs_float(payload.get("prsm_dpst_aset_amt")) or 0.0))
                tot_eval = int(round(_parse_kiwoom_abs_float(payload.get("tot_evlt_amt")) or 0.0))
                tot_pur = int(round(_parse_kiwoom_abs_float(payload.get("tot_pur_amt")) or 0.0))
                tot_pnl = int(round(_parse_kiwoom_signed_float(payload.get("tot_evlt_pl")) or 0.0))

            rows = (
                payload.get("acnt_evlt_remn_indv_tot")
                or payload.get("output")
                or payload.get("holdings")
                or []
            )
            if isinstance(rows, list):
                for item in rows:
                    if not isinstance(item, dict):
                        continue
                    code = _normalize_ticker(item.get("stk_cd"))
                    qty = int(round(_parse_kiwoom_abs_float(item.get("rmnd_qty")) or 0.0))
                    if not code or qty <= 0:
                        continue
                    tradable_qty = int(
                        round(_parse_kiwoom_abs_float(item.get("trde_able_qty")) or float(qty))
                    )
                    avg_px = float(_parse_kiwoom_abs_float(item.get("pur_pric")) or 0.0)
                    cur_px = float(_parse_kiwoom_abs_float(item.get("cur_prc")) or avg_px)
                    eval_amt = int(
                        round(_parse_kiwoom_abs_float(item.get("evlt_amt")) or (qty * cur_px))
                    )
                    pnl_krw = int(
                        round(
                            _parse_kiwoom_signed_float(item.get("evltv_prft"))
                            or (eval_amt - qty * avg_px)
                        )
                    )
                    pnl_pct = float(
                        _parse_kiwoom_signed_float(item.get("prft_rt"))
                        or (((cur_px / avg_px) - 1.0) * 100.0 if avg_px > 0 else 0.0)
                    )
                    holdings.append(
                        {
                            "ticker": code,
                            "name": str(item.get("stk_nm") or code).strip(),
                            "qty": qty,
                            "tradable_qty": tradable_qty,
                            "avg_price": avg_px,
                            "current_price": cur_px,
                            "eval_amount_krw": eval_amt,
                            "unrealized_pnl_krw": pnl_krw,
                            "unrealized_pnl_pct": round(pnl_pct, 2),
                        }
                    )

            resp_cont = resp_headers.get("cont-yn", "N").strip().upper()
            resp_next = resp_headers.get("next-key", "").strip()
            if resp_cont != "Y" or not resp_next:
                break
            cont_yn = "Y"
            next_key = resp_next

        # 중복 티커 방어 (마지막 응답 기준)
        dedup_map = {h["ticker"]: h for h in holdings}
        holdings_clean = list(dedup_map.values())
        if tot_eval <= 0 and holdings_clean:
            tot_eval = sum(h["eval_amount_krw"] for h in holdings_clean)

        cash_krw = deposit_info["orderable_cash_krw"]
        total_equity_krw = prsm_asset if prsm_asset > 0 else (cash_krw + tot_eval)
        return {
            "server": "mock",
            "base_url": self.base_url,
            "execution_mode": self.execution_mode,
            "cash_krw": int(cash_krw),
            "deposit_krw": int(deposit_info["deposit_krw"]),
            "d2_deposit_krw": int(deposit_info["d2_deposit_krw"]),
            "total_eval_krw": int(tot_eval),
            "total_purchase_krw": int(tot_pur),
            "total_unrealized_pnl_krw": int(tot_pnl),
            "total_equity_krw": int(total_equity_krw),
            "holdings": holdings_clean,
            "holdings_count": len(holdings_clean),
        }

    # -------------------------------------------------------------------------
    # 3) 당일 실시간 현재가 / OHLCV 조회 (ka10001)
    # -------------------------------------------------------------------------
    def get_quote(self, ticker: str, as_of_date: str | None = None) -> dict[str, Any] | None:
        """
        키움 모의투자 주식기본정보요청(ka10001)으로 당일 실시간 현재가·시가·고가·저가·누적거래량 조회.
        - Volume=0 또는 O=H=L=C 가짜 봉·거래정지 방어 포함.
        """
        self._assert_mock_url_only()
        if not self.app_key or not self.app_secret:
            return None

        code = _normalize_ticker(ticker)
        payload, _ = self._post_tr(
            self.STKINFO_ENDPOINT,
            self.TR_QUOTE,
            {"stk_cd": code},
        )
        cur_prc = _parse_kiwoom_abs_float(payload.get("cur_prc"))
        open_px = _parse_kiwoom_abs_float(payload.get("open_pric"))
        high_px = _parse_kiwoom_abs_float(payload.get("high_pric"))
        low_px = _parse_kiwoom_abs_float(payload.get("low_pric"))
        vol = _parse_kiwoom_abs_float(payload.get("trde_qty"))
        tv = _parse_kiwoom_abs_float(payload.get("trde_prica"))

        if cur_prc is None or cur_prc <= 0:
            return None

        vol_val = float(vol) if (vol is not None and vol > 0) else 0.0
        now = self._now_fn()
        traded_at = (
            f"{as_of_date} {now.strftime('%H:%M:%S')}"
            if as_of_date
            else now.strftime("%Y-%m-%d %H:%M:%S")
        )

        status_text = str(payload.get("stk_st") or payload.get("trde_stop_yn") or "").upper()
        is_halted = any(k in status_text for k in ("거래정지", "HALT", "STOP", "Y"))

        ohl_valid = (
            vol_val > 0
            and not is_halted
            and open_px is not None
            and open_px > 0
            and high_px is not None
            and high_px > 0
            and low_px is not None
            and low_px > 0
        )

        if ohl_valid:
            o_val = float(open_px)  # type: ignore[arg-type]
            h_val = max(float(high_px), o_val, float(cur_prc))  # type: ignore[arg-type]
            l_val = min(float(low_px), o_val, float(cur_prc))  # type: ignore[arg-type]
        else:
            o_val = float(open_px) if (open_px is not None and open_px > 0) else float("nan")
            h_val = float(high_px) if (high_px is not None and high_px > 0) else float("nan")
            l_val = float(low_px) if (low_px is not None and low_px > 0) else float("nan")

        if tv is None or tv <= 0:
            tv_val = float(cur_prc) * vol_val if vol_val > 0 else 0.0
        else:
            # 키움 trde_prica가 백만원 단위인 경우를 보정 (cur_prc * vol 과 1000배 이상 차이 시)
            est_tv = float(cur_prc) * vol_val
            if est_tv > 0 and tv < est_tv / 500.0:
                tv_val = float(tv) * 1_000_000.0
            else:
                tv_val = float(tv)

        hm = (now.hour, now.minute)
        if now.weekday() >= 5:
            mkt_status = "CLOSED"
        elif hm < (9, 0):
            mkt_status = "PREOPEN"
        elif hm <= (15, 30):
            mkt_status = "OPEN"
        else:
            mkt_status = "CLOSED"

        return {
            "code": code,
            "name": str(payload.get("stk_nm") or "").strip(),
            "open": o_val,
            "high": h_val,
            "low": l_val,
            "close": float(cur_prc),
            "volume": vol_val,
            "trade_value": float(tv_val),
            "traded_at": traded_at,
            "market_status": mkt_status,
            "is_halted": is_halted,
            "ohl_valid": ohl_valid,
            "source": "KIWOOM_MOCK",
        }

    def get_quotes_batch(
        self,
        tickers: Sequence[str],
        *,
        as_of_date: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """다수 종목 당일 실시간 OHLCV 순차 조회 (초당 호출 제한 자동 준수, 개별 오류 격리)."""
        quotes: dict[str, dict[str, Any]] = {}
        unique_codes = list(dict.fromkeys(_normalize_ticker(t) for t in tickers if str(t).strip()))
        for code in unique_codes:
            try:
                q = self.get_quote(code, as_of_date=as_of_date)
                if q is not None:
                    quotes[code] = q
            except Exception as exc:
                self._log_api("WARN", f"시세 조회 실패 ({code}): {exc}")
        return quotes

    # -------------------------------------------------------------------------
    # 3-B) 당일 서버 주문/체결 내역 조회 (kt00007) — 중복 주문 원천 차단용
    # -------------------------------------------------------------------------
    def get_daily_orders(
        self,
        trade_date: str | None = None,
        *,
        ticker: str = "",
        include_cancelled: bool = False,
        max_pages: int = 10,
    ) -> list[dict[str, Any]]:
        """
        키움 모의투자 서버(mockapi.kiwoom.com) 계좌별주문체결내역상세요청(kt00007)으로
        당일 주문/체결·미체결 내역을 조회해 정규화된 리스트로 반환한다.
        - 기본적으로 취소·거부 주문(단일 행 취소 상태 및 원주문번호 연계 취소 포함)은 제외한다.
        """
        self._assert_mock_url_only()

        default_ymd = self._now_fn().strftime("%Y%m%d")
        norm_date = _norm_order_date(trade_date, default_ymd) if trade_date else default_ymd
        norm_ticker = _normalize_ticker(ticker) if str(ticker or "").strip() else ""

        raw_rows: list[dict[str, Any]] = []
        cont_yn = "N"
        next_key = ""
        for _ in range(max(1, int(max_pages))):
            payload, resp_headers = self._post_tr(
                self.ACCOUNT_ENDPOINT,
                self.TR_DAILY_ORDERS,
                {
                    "ord_dt": norm_date,
                    "qry_tp": "1",        # 1: 주문순 (체결·미체결 전체)
                    "stk_bond_tp": "1",   # 1: 주식
                    "sell_tp": "0",       # 0: 전체 (1: 매도, 2: 매수)
                    "stk_cd": "",         # 종목코드 접두어('A') 차이 방지를 위해 전체 조회 후 정규화 필터
                    "fr_ord_no": "",
                    "dmst_stex_tp": "KRX",
                },
                cont_yn=cont_yn,
                next_key=next_key,
            )
            rows = (
                payload.get("acnt_ord_cntr_prps_dtl")
                or payload.get("acnt_ord_cntr_prst_array")
                or payload.get("output")
                or payload.get("orders")
                or []
            )
            if isinstance(rows, list):
                for item in rows:
                    if isinstance(item, dict):
                        raw_rows.append(item)

            resp_cont = resp_headers.get("cont-yn", "N").strip().upper()
            resp_next = resp_headers.get("next-key", "").strip()
            if resp_cont != "Y" or not resp_next:
                break
            cont_yn = "Y"
            next_key = resp_next

        # 1단계: 별도 취소 주문 행(orig_ord_no 참조)의 취소 수량 집계
        cancelled_qty_by_orig: dict[str, int] = {}
        for item in raw_rows:
            if not _is_kiwoom_cancel_or_reject_row(item):
                continue
            orig_key = _norm_order_no_key(item.get("orig_ord_no"))
            if not orig_key:
                continue
            row_date = _norm_order_date(
                item.get("ord_dt") or item.get("trade_date") or item.get("cntr_dt"),
                norm_date,
            )
            if row_date != norm_date:
                continue
            c_qty = int(
                round(
                    _parse_kiwoom_abs_float(item.get("cnfm_qty"))
                    or _parse_kiwoom_abs_float(item.get("cncl_qty"))
                    or _parse_kiwoom_abs_float(item.get("ord_qty"))
                    or 0.0
                )
            )
            if c_qty > 0:
                cancelled_qty_by_orig[orig_key] = cancelled_qty_by_orig.get(orig_key, 0) + c_qty

        # 2단계: 당일 주문 정규화 및 취소 주문 필터링
        orders: list[dict[str, Any]] = []
        for item in raw_rows:
            row_date = _norm_order_date(
                item.get("ord_dt") or item.get("trade_date") or item.get("cntr_dt"),
                norm_date,
            )
            if row_date != norm_date:
                continue

            code = _normalize_ticker(item.get("stk_cd") or item.get("ticker"))
            if not code:
                continue
            if norm_ticker and code != norm_ticker:
                continue

            side = _parse_kiwoom_order_side(item)
            if side not in ("BUY", "SELL"):
                continue

            ord_no = str(item.get("ord_no") or item.get("order_no") or "").strip()
            ord_key = _norm_order_no_key(ord_no)
            ord_qty = int(
                round(
                    _parse_kiwoom_abs_float(item.get("ord_qty"))
                    or _parse_kiwoom_abs_float(item.get("qty"))
                    or _parse_kiwoom_abs_float(item.get("cntr_qty"))
                    or 0.0
                )
            )
            cntr_qty = int(round(_parse_kiwoom_abs_float(item.get("cntr_qty")) or 0.0))
            rem_qty = int(
                round(
                    _parse_kiwoom_abs_float(item.get("ord_remnq"))
                    or _parse_kiwoom_abs_float(item.get("oso_qty"))
                    or 0.0
                )
            )
            row_cncl_qty = int(round(_parse_kiwoom_abs_float(item.get("cncl_qty")) or 0.0))
            linked_cncl_qty = cancelled_qty_by_orig.get(ord_key, 0) if ord_key else 0
            total_cncl_qty = max(row_cncl_qty, linked_cncl_qty)

            is_cancel_row = _is_kiwoom_cancel_or_reject_row(item)
            effective_qty = max(0, ord_qty - total_cncl_qty)
            if cntr_qty > 0 and effective_qty < cntr_qty:
                effective_qty = cntr_qty

            is_cancelled = is_cancel_row or (ord_qty > 0 and effective_qty <= 0 and cntr_qty <= 0)
            if is_cancelled and not include_cancelled:
                continue
            if ord_qty <= 0:
                continue

            ord_uv = float(
                _parse_kiwoom_abs_float(item.get("ord_uv") or item.get("ord_pric")) or 0.0
            )
            cntr_uv = float(
                _parse_kiwoom_abs_float(
                    item.get("cntr_uv") or item.get("cntr_pric") or item.get("exec_pric")
                )
                or 0.0
            )
            is_market = _is_kiwoom_market_order_row(item, ord_uv)
            ord_stt = str(
                item.get("ord_stt")
                or item.get("ord_stat")
                or item.get("status")
                or ("체결" if cntr_qty > 0 and rem_qty == 0 else "미체결" if rem_qty > 0 else "")
            ).strip()

            orders.append(
                {
                    "trade_date": row_date,
                    "ord_no": ord_no,
                    "ticker": code,
                    "name": str(item.get("stk_nm") or "").strip(),
                    "side": side,
                    "qty": int(effective_qty if not is_cancelled else ord_qty),
                    "ord_qty": int(ord_qty),
                    "cntr_qty": int(cntr_qty),
                    "rem_qty": int(rem_qty),
                    "cancelled_qty": int(total_cncl_qty),
                    "ord_uv": ord_uv,
                    "cntr_uv": cntr_uv,
                    "trde_tp": str(item.get("trde_tp") or item.get("trde_tp_nm") or "").strip(),
                    "is_market": is_market,
                    "ord_stt": ord_stt,
                    "is_cancelled": is_cancelled,
                }
            )

        return orders

    @staticmethod
    def _find_matching_server_order(
        server_orders: Sequence[dict[str, Any]],
        *,
        trade_date: str,
        ticker: str,
        side: str,
        qty: int,
        price: float,
        order_params: dict[str, Any],
    ) -> dict[str, Any] | None:
        """
        당일 키움 서버 주문 내역 중 동일 주문(체결·미체결 포함, 취소 제외) 존재 여부를 판정한다.
        일치 조건:
          - 동일 날짜 + 동일 종목코드 + 동일 매매구분(매수/매도) + 동일 수량 + 동일 가격
          - 지정가(LIMIT): 서버 주문도 지정가이며 주문단가(ord_uv)가 일치
          - 시장가(MARKET): 서버 주문이 시장가이거나, 서버 주문단가(ord_uv) 또는 체결단가(cntr_uv)가 기준가와 일치
        """
        norm_date = _norm_order_date(trade_date, "")
        norm_ticker = _normalize_ticker(ticker)
        norm_side = str(side).strip().upper()
        req_qty = int(qty)
        req_is_market = str(order_params.get("trde_tp") or "").strip() == "3"
        target_limit_px = (
            _parse_kiwoom_abs_float(order_params.get("ord_uv")) or float(price)
        )
        req_ref_px = float(price)

        for srv in server_orders:
            if srv.get("is_cancelled", False):
                continue
            if norm_date and srv.get("trade_date") != norm_date:
                continue
            if _normalize_ticker(srv.get("ticker")) != norm_ticker:
                continue
            if str(srv.get("side") or "").strip().upper() != norm_side:
                continue
            if int(srv.get("qty") or 0) != req_qty:
                continue

            srv_is_market = bool(srv.get("is_market", False))
            srv_ord_uv = float(srv.get("ord_uv") or 0.0)
            srv_cntr_uv = float(srv.get("cntr_uv") or 0.0)

            if not req_is_market:
                # 지정가: 주문단가 일치
                if (
                    not srv_is_market
                    and srv_ord_uv > 0.0
                    and abs(srv_ord_uv - target_limit_px) <= _PRICE_MATCH_TOL
                ):
                    return srv
            else:
                # 시장가: 시장가 또는 기준/체결가 일치
                if srv_is_market:
                    return srv
                if srv_ord_uv > 0.0 and abs(srv_ord_uv - req_ref_px) <= _PRICE_MATCH_TOL:
                    return srv
                if srv_cntr_uv > 0.0 and abs(srv_cntr_uv - req_ref_px) <= _PRICE_MATCH_TOL:
                    return srv

        return None

    # -------------------------------------------------------------------------
    # 4) 주식 매수 / 매도 주문 전송 (kt10000 / kt10001) + 중복 주문 방지 멱등성
    # -------------------------------------------------------------------------
    def place_order(self, req: OrderRequest) -> OrderFill:
        self._assert_mock_url_only()

        now = self._now_fn()
        ts_now = now.strftime("%Y-%m-%d %H:%M:%S KST")
        side = str(req.side).strip().upper()
        ticker = _normalize_ticker(req.ticker)
        action_type = infer_action_type(req)
        self._seq += 1

        if req.qty <= 0 or req.price <= 0 or side not in ("BUY", "SELL"):
            return OrderFill(
                order_id=f"KIWOOM-REJ-{req.trade_date.replace('-', '')}-{self._seq:04d}",
                ticker=ticker,
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=0,
                fee_amount_krw=0,
                net_cash_delta_krw=0,
                status="REJECTED",
                message="유효하지 않은 수량/가격/매매구분",
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                action_type=action_type,
            )

        gross_krw = int(round(req.qty * req.price))
        rate = self.buy_cost_rate if side == "BUY" else self.sell_cost_rate
        fee_krw = int(round(gross_krw * rate))
        cash_delta = -(gross_krw + fee_krw) if side == "BUY" else (gross_krw - fee_krw)

        # 중복 주문 방지(멱등성 가드): 같은 날짜·같은 종목·같은 방향 차단
        if self.idempotency_guard.is_duplicate(req.trade_date, ticker, action_type):
            oid = f"KIWOOM-DUP-{req.trade_date.replace('-', '')}-{self._seq:04d}"
            self._log_api(
                "WARN",
                f"중복 주문 차단: date={req.trade_date}, ticker={ticker}, action={action_type}, qty={req.qty}",
            )
            fill = OrderFill(
                order_id=oid,
                ticker=ticker,
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=gross_krw,
                fee_amount_krw=fee_krw,
                net_cash_delta_krw=0,
                status="DUPLICATE_BLOCKED",
                message=f"[중복 주문 차단] 당일 동일 종목·방향({action_type}) 기주문 존재",
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                action_type=action_type,
            )
            if self.dry_run:
                self.dry_run_log.append(fill)
            else:
                self.order_history.append(fill)
            return fill

        order_params = resolve_kiwoom_order_params(
            side=side,
            price=req.price,
            order_type=req.order_type,
            now_kst=now,
        )

        # Dry-run 모드: 최종 주문 API 전송 직전만 시뮬레이션 로그로 남김
        if self.dry_run:
            oid = f"KIWOOM-DRY-{req.trade_date.replace('-', '')}-{self._seq:04d}"
            msg = (
                f"[DRY-RUN 차단] 키움 모의주문 전송 생략 "
                f"({order_params['order_type_label']} · {req.reason})"
            )
            self._log_api(
                "INFO",
                f"DRY-RUN {side} {ticker}({req.name}) qty={req.qty} price={req.price:.0f} "
                f"trde_tp={order_params['trde_tp']} ord_uv={order_params['ord_uv']} action={action_type}",
            )
            fill = OrderFill(
                order_id=oid,
                ticker=ticker,
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=gross_krw,
                fee_amount_krw=fee_krw,
                net_cash_delta_krw=cash_delta,
                status="DRY_RUN",
                message=msg,
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                action_type=action_type,
            )
            self.dry_run_log.append(fill)
            return fill

        # Mock-live 모드: 정규장 외 시간 보호 옵션
        if self.enforce_market_hours and not order_params["session_open"]:
            oid = f"KIWOOM-CLOSED-{req.trade_date.replace('-', '')}-{self._seq:04d}"
            self._log_api("WARN", f"장외 시간 주문 차단: {side} {ticker} ({order_params['order_type_label']})")
            fill = OrderFill(
                order_id=oid,
                ticker=ticker,
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=gross_krw,
                fee_amount_krw=0,
                net_cash_delta_krw=0,
                status="REJECTED",
                message=f"[장외 차단] {order_params['order_type_label']}",
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                action_type=action_type,
            )
            self.order_history.append(fill)
            return fill

        # 서버 당일 주문/체결 내역 기반 중복 주문 원천 차단 (kt00007)
        # - 로컬 멱등성 파일이 없는 환경(신규 GitHub Actions 러너·재기동 등)에서도 동일 주문을 원천 차단한다.
        # - 서버 주문 내역 조회가 실패하면 안전 측(중복 방지 우선, Fail-Closed)으로 주문을 건너뛴다.
        try:
            server_orders = self.get_daily_orders(trade_date=req.trade_date, ticker=ticker)
        except Exception as exc:
            oid = f"KIWOOM-SRV-ERR-{req.trade_date.replace('-', '')}-{self._seq:04d}"
            self._log_api(
                "ERROR",
                f"DUPLICATE_SERVER_ORDER_SKIPPED (서버 당일 주문내역 조회 실패 · 중복방지 안전차단): "
                f"date={req.trade_date}, ticker={ticker}, side={side}, qty={req.qty}, "
                f"price={req.price:.0f}, trde_tp={order_params['trde_tp']}, "
                f"ord_uv={order_params['ord_uv']}, err={exc}",
            )
            fill = OrderFill(
                order_id=oid,
                ticker=ticker,
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=gross_krw,
                fee_amount_krw=0,
                net_cash_delta_krw=0,
                status="DUPLICATE_SERVER_ORDER_SKIPPED",
                message=(
                    f"[서버 주문내역 조회 실패 · 중복방지 안전차단] "
                    f"당일 키움 서버 주문 확인 불가로 주문 전송 생략 ({exc})"
                ),
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                action_type=action_type,
            )
            self.order_history.append(fill)
            return fill

        matched_srv = self._find_matching_server_order(
            server_orders,
            trade_date=req.trade_date,
            ticker=ticker,
            side=side,
            qty=int(req.qty),
            price=float(req.price),
            order_params=order_params,
        )
        if matched_srv is not None:
            srv_ord_no = str(matched_srv.get("ord_no") or "")
            srv_status = str(
                matched_srv.get("ord_stt")
                or ("체결" if int(matched_srv.get("cntr_qty") or 0) > 0 else "미체결")
            )
            oid = f"KIWOOM-SRVDUP-{req.trade_date.replace('-', '')}-{srv_ord_no or f'{self._seq:04d}'}"
            self._log_api(
                "WARN",
                f"DUPLICATE_SERVER_ORDER_SKIPPED: date={req.trade_date}, ticker={ticker}, side={side}, "
                f"qty={req.qty}, price={req.price:.0f}, trde_tp={order_params['trde_tp']}, "
                f"ord_uv={order_params['ord_uv']} | matched_ord_no={srv_ord_no}, "
                f"srv_status={srv_status}, srv_ord_uv={matched_srv.get('ord_uv')}, "
                f"srv_cntr_uv={matched_srv.get('cntr_uv')}, srv_is_market={matched_srv.get('is_market')}",
            )
            fill = OrderFill(
                order_id=oid,
                ticker=ticker,
                name=req.name,
                side=side,
                requested_qty=int(req.qty),
                filled_qty=0,
                fill_price=float(req.price),
                gross_amount_krw=gross_krw,
                fee_amount_krw=0,
                net_cash_delta_krw=0,
                status="DUPLICATE_SERVER_ORDER_SKIPPED",
                message=(
                    f"[서버 중복 주문 차단] 당일 키움 서버 동일 주문 존재 "
                    f"(주문번호 {srv_ord_no or 'N/A'} · 상태 {srv_status})"
                ),
                trade_date=req.trade_date,
                timestamp_kst=ts_now,
                broker_order_no=srv_ord_no,
                action_type=action_type,
            )
            self.order_history.append(fill)
            return fill

        api_id = self.TR_BUY_ORDER if side == "BUY" else self.TR_SELL_ORDER
        payload_body = {
            "dmst_stex_tp": "KRX",
            "stk_cd": ticker,
            "ord_qty": str(int(req.qty)),
            "ord_uv": str(order_params["ord_uv"]),
            "trde_tp": str(order_params["trde_tp"]),
        }

        # 주문은 중복 실행 방지를 위해 자동 재시도 비활성(allow_retry=False)
        resp_data, _ = self._post_tr(
            self.ORDER_ENDPOINT,
            api_id,
            payload_body,
            allow_retry=False,
        )
        ord_no = str(resp_data.get("ord_no") or resp_data.get("order_no") or "").strip()
        oid = f"KIWOOM-MOCK-{req.trade_date.replace('-', '')}-{ord_no or f'{self._seq:04d}'}"

        # 주문 성공 시 일별 멱등성 파일 즉시 기록 (중복 주문 원천 차단)
        self.idempotency_guard.record(
            req.trade_date,
            ticker,
            action_type,
            meta={
                "side": side,
                "name": req.name,
                "qty": int(req.qty),
                "price": float(req.price),
                "order_no": ord_no,
                "trde_tp": order_params["trde_tp"],
                "ord_uv": order_params["ord_uv"],
                "reason": req.reason,
                "section": req.section,
            },
        )
        self._log_api(
            "INFO",
            f"MOCK-LIVE ORDER OK: {api_id} {side} {ticker}({req.name}) qty={req.qty} "
            f"price={req.price:.0f} ord_no={ord_no} ({order_params['order_type_label']})",
        )

        fill = OrderFill(
            order_id=oid,
            ticker=ticker,
            name=req.name,
            side=side,
            requested_qty=int(req.qty),
            filled_qty=int(req.qty),
            fill_price=float(req.price),
            gross_amount_krw=gross_krw,
            fee_amount_krw=fee_krw,
            net_cash_delta_krw=cash_delta,
            status="FILLED",
            message=f"키움 모의주문 접수 완료 ({order_params['order_type_label']} · 주문번호 {ord_no or 'N/A'} · {req.reason})",
            trade_date=req.trade_date,
            timestamp_kst=ts_now,
            broker_order_no=ord_no,
            action_type=action_type,
        )
        self.order_history.append(fill)
        return fill

    def get_account_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "execution_mode": self.execution_mode,
            "dry_run": self.dry_run,
            "is_mock_server": self.is_mock_server,
            "base_url": self.base_url,
            "account_no_masked": (
                f"{self.account_no[:4]}****" if len(self.account_no) >= 4 else "(미설정)"
            ),
            "live_order_blocked": not LIVE_TRADING_ENABLED,
            "dry_run_orders": len(self.dry_run_log),
            "submitted_mock_orders": len(self.order_history),
        }


def create_broker_adapter(
    mode: str = "paper",
    **kwargs: Any,
) -> BaseBrokerAdapter:
    """설정값(paper | kiwoom_api | dry-run | mock-live)에 따라 브로커 어댑터 인스턴스 생성."""
    norm = str(mode).strip().lower().replace("_", "-")
    if norm in ("paper", "virtual", "local"):
        return PaperBrokerAdapter(**kwargs)
    if norm in ("live", "real", "prod"):
        raise LiveOrderBlockedError(
            f"실전 계좌 모드({mode})는 원천 차단되어 있습니다. 'dry-run' 또는 'mock-live'만 허용됩니다."
        )
    if norm in ("kiwoom", "kiwoom-api", "api"):
        kwargs.setdefault("dry_run", True)
        return KiwoomApiAdapter(**kwargs)
    if norm in ("dry-run", "mock-live"):
        kwargs["execution_mode"] = norm
        return KiwoomApiAdapter(**kwargs)
    raise ValueError(f"지원하지 않는 브로커 모드입니다: {mode}")
