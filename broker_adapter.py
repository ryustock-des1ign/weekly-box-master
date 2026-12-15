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

from config import (
    ENV_FILE_PATH,
    KST,
    LOGS_DIR,
    MOCK_ALLOWED_BASE_URL,
    MOCK_MAX_CONCURRENT_POSITIONS,
    MOCK_PER_STOCK_BUDGET_KRW,
    MOCK_STRATEGY_BUDGET_KRW,
    PROJECT_ROOT,
    STRATEGY_ID_WEEKLY_MASTER,
    WEEKLY_MASTER_POSITIONS_PATH,
)


# 실계좌(api.kiwoom.com) 주문 전송 영구 차단 플래그 (절대 True로 변경 금지)
LIVE_TRADING_ENABLED: bool = False
# 모의투자 서버(mockapi.kiwoom.com) 전용 주문 허용 플래그
MOCK_TRADING_ENABLED: bool = True

ALLOWED_MOCK_BASE_URL: str = MOCK_ALLOWED_BASE_URL
ALLOWED_MOCK_HOST: str = "mockapi.kiwoom.com"
FORBIDDEN_LIVE_HOSTS: tuple[str, ...] = ("api.kiwoom.com",)

DEFAULT_TOKEN_CACHE_PATH: Path = PROJECT_ROOT / "data" / "kiwoom_mock_token_cache.json"
DEFAULT_IDEMPOTENCY_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_API_LOG_PATH: Path = LOGS_DIR / "kiwoom_api.log"
DEFAULT_POSITION_LEDGER_PATH: Path = WEEKLY_MASTER_POSITIONS_PATH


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
    status: str                # "FILLED" | "REJECTED" | "DRY_RUN" | "DUPLICATE_BLOCKED" | "DUPLICATE_SERVER_ORDER_SKIPPED" | "FOREIGN_POSITION_BLOCKED" | "POSITION_LIMIT_BLOCKED" | "BUDGET_LIMIT_BLOCKED"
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


class WeeklyMasterPositionLedger:
    """
    weekly_box_master 전용 포지션 격리 장부 (logs/weekly_master_positions.json).

    핵심 격리 원칙:
      1. 같은 키움 모의계좌를 daily_rebound_3m_scanner(단타) 등 타 전략과 공유하더라도
         오직 weekly_box_master가 매수한 종목·수량만 이 장부에 등록·관리한다.
      2. 모의계좌 잔고(kt00018) 동기화 시 이 장부에 없는 타 전략 종목은 절대 편입하지 않는다.
      3. 동일 종목을 타 전략과 함께 보유하더라도 장부에 기록된 weekly_box_master 수량을 초과해
         매도하거나 수량을 부풀리지 않는다.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        strategy_id: str = STRATEGY_ID_WEEKLY_MASTER,
        strategy_budget_krw: int = MOCK_STRATEGY_BUDGET_KRW,
        per_stock_budget_krw: int = MOCK_PER_STOCK_BUDGET_KRW,
        max_concurrent_positions: int = MOCK_MAX_CONCURRENT_POSITIONS,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else DEFAULT_POSITION_LEDGER_PATH
        self.strategy_id = str(strategy_id or STRATEGY_ID_WEEKLY_MASTER).strip()
        self.strategy_budget_krw = int(strategy_budget_krw)
        self.per_stock_budget_krw = int(per_stock_budget_krw)
        self.max_concurrent_positions = int(max_concurrent_positions)
        self._now_fn = now_fn or (lambda: datetime.now(KST))
        self._lock = threading.Lock()

    def _empty_payload(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "strategy_id": self.strategy_id,
            "mode": "MOCK",
            "base_url": ALLOWED_MOCK_BASE_URL,
            "live_order_blocked": True,
            "budget_policy": {
                "strategy_budget_krw": self.strategy_budget_krw,
                "per_stock_budget_krw": self.per_stock_budget_krw,
                "max_concurrent_positions": self.max_concurrent_positions,
            },
            "updated_at_kst": self._now_fn().strftime("%Y-%m-%d %H:%M:%S KST"),
            "positions": {},
        }

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty_payload()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return self._empty_payload()
        if not isinstance(raw, dict):
            return self._empty_payload()

        raw_pos = raw.get("positions", {})
        clean_pos: dict[str, dict[str, Any]] = {}
        if isinstance(raw_pos, dict):
            iter_items = raw_pos.items()
        elif isinstance(raw_pos, list):
            iter_items = [(_normalize_ticker(p.get("ticker")), p) for p in raw_pos if isinstance(p, dict)]
        else:
            iter_items = []

        for key, item in iter_items:
            if not isinstance(item, dict):
                continue
            code = _normalize_ticker(item.get("ticker") or key)
            qty = int(round(_parse_kiwoom_abs_float(item.get("qty")) or 0.0))
            item_strat = str(item.get("strategy_id") or self.strategy_id).strip()
            if not code or qty <= 0 or item_strat != self.strategy_id:
                continue
            rec = dict(item)
            rec["ticker"] = code
            rec["qty"] = qty
            rec["strategy_id"] = self.strategy_id
            clean_pos[code] = rec

        payload = self._empty_payload()
        payload["positions"] = clean_pos
        if raw.get("updated_at_kst"):
            payload["updated_at_kst"] = str(raw["updated_at_kst"])
        return payload

    def _write_unlocked(self, payload: dict[str, Any]) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload["strategy_id"] = self.strategy_id
        payload["mode"] = "MOCK"
        payload["base_url"] = ALLOWED_MOCK_BASE_URL
        payload["live_order_blocked"] = True
        payload["budget_policy"] = {
            "strategy_budget_krw": self.strategy_budget_krw,
            "per_stock_budget_krw": self.per_stock_budget_krw,
            "max_concurrent_positions": self.max_concurrent_positions,
        }
        payload["updated_at_kst"] = self._now_fn().strftime("%Y-%m-%d %H:%M:%S KST")
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)
        return self.path

    def ensure_initialized(self) -> Path:
        """장부 파일이 없으면 빈 격리 장부(logs/weekly_master_positions.json)를 생성하고, 있으면 정책 메타를 갱신."""
        with self._lock:
            payload = self._read_unlocked()
            return self._write_unlocked(payload)

    def list_positions(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            data = self._read_unlocked()
            return {k: dict(v) for k, v in data["positions"].items()}

    def get_position(self, ticker: str) -> dict[str, Any] | None:
        code = _normalize_ticker(ticker)
        with self._lock:
            data = self._read_unlocked()
            pos = data["positions"].get(code)
            return dict(pos) if pos is not None else None

    def has_position(self, ticker: str) -> bool:
        return self.get_owned_qty(ticker) > 0

    def get_owned_qty(self, ticker: str) -> int:
        pos = self.get_position(ticker)
        return int(pos["qty"]) if pos is not None else 0

    def count(self) -> int:
        with self._lock:
            return len(self._read_unlocked()["positions"])

    def total_invested_krw(self) -> int:
        with self._lock:
            total = 0
            for pos in self._read_unlocked()["positions"].values():
                inv = int(round(_parse_kiwoom_abs_float(pos.get("invested_krw")) or 0.0))
                if inv <= 0:
                    qty = int(round(_parse_kiwoom_abs_float(pos.get("qty")) or 0.0))
                    avg_px = float(_parse_kiwoom_abs_float(pos.get("avg_entry_price")) or 0.0)
                    inv = int(round(qty * avg_px))
                total += max(0, inv)
            return total

    def record_buy(
        self,
        *,
        ticker: str,
        name: str,
        qty: int,
        price: float,
        fee_krw: int = 0,
        section: str = "",
        entry_date: str = "",
        market: str = "",
        box_top_stop: float = 0.0,
        partial_tp_price: float | None = None,
        target_tp_price: float | None = None,
        time_stop_weeks: int | None = None,
        time_stop_min_ret_pct: float | None = None,
        rule_id: str = "",
        order_no: str = "",
    ) -> dict[str, Any]:
        """weekly_box_master 매수 체결 종목·수량을 전용 장부에 등록(또는 합산)."""
        code = _normalize_ticker(ticker)
        add_qty = int(qty)
        px = float(price)
        if not code or add_qty <= 0 or px <= 0:
            raise ValueError(f"유효하지 않은 매수 장부 기록 요청: ticker={ticker}, qty={qty}, price={price}")

        now_str = self._now_fn().strftime("%Y-%m-%d %H:%M:%S KST")
        eff_date = str(entry_date or self._now_fn().strftime("%Y-%m-%d"))
        add_gross = int(round(add_qty * px))
        add_fee = max(0, int(fee_krw))
        add_invested = add_gross + add_fee

        with self._lock:
            data = self._read_unlocked()
            existing = data["positions"].get(code)
            if existing is not None:
                prev_qty = int(existing.get("qty", 0))
                prev_avg = float(existing.get("avg_entry_price", px) or px)
                prev_inv = int(existing.get("invested_krw", round(prev_qty * prev_avg)) or 0)
                prev_fee_total = int(existing.get("buy_fee_total_krw", 0) or 0)
                prev_fee_rem = int(existing.get("buy_fee_remaining_krw", 0) or 0)
                new_qty = prev_qty + add_qty
                new_avg = ((prev_qty * prev_avg) + (add_qty * px)) / max(new_qty, 1)
                rec = dict(existing)
                rec.update(
                    {
                        "strategy_id": self.strategy_id,
                        "ticker": code,
                        "name": str(name or existing.get("name") or code),
                        "market": str(market or existing.get("market") or ""),
                        "section": str(section or existing.get("section") or ""),
                        "qty": new_qty,
                        "initial_qty": max(int(existing.get("initial_qty", prev_qty)), new_qty),
                        "avg_entry_price": round(new_avg, 4),
                        "invested_krw": prev_inv + add_invested,
                        "buy_fee_total_krw": prev_fee_total + add_fee,
                        "buy_fee_remaining_krw": prev_fee_rem + add_fee,
                        "current_price": px,
                        "peak_high": max(float(existing.get("peak_high", px) or px), px),
                        "last_order_no": str(order_no or existing.get("last_order_no") or ""),
                        "updated_at_kst": now_str,
                    }
                )
                if box_top_stop > 0:
                    rec["box_top_stop"] = float(box_top_stop)
                if partial_tp_price is not None:
                    rec["partial_tp_price"] = float(partial_tp_price)
                if target_tp_price is not None:
                    rec["target_tp_price"] = float(target_tp_price)
                if time_stop_weeks is not None:
                    rec["time_stop_weeks"] = int(time_stop_weeks)
                if time_stop_min_ret_pct is not None:
                    rec["time_stop_min_ret_pct"] = float(time_stop_min_ret_pct)
                if rule_id:
                    rec["rule_id"] = str(rule_id)
            else:
                rec = {
                    "strategy_id": self.strategy_id,
                    "ticker": code,
                    "name": str(name or code),
                    "market": str(market or ""),
                    "section": str(section or ""),
                    "signal_date": eff_date,
                    "entry_date": eff_date,
                    "qty": add_qty,
                    "initial_qty": add_qty,
                    "avg_entry_price": round(px, 4),
                    "invested_krw": add_invested,
                    "buy_fee_total_krw": add_fee,
                    "buy_fee_remaining_krw": add_fee,
                    "box_top_stop": float(box_top_stop) if box_top_stop > 0 else round(px * 0.85, 2),
                    "partial_tp_done": False,
                    "partial_tp_price": float(partial_tp_price) if partial_tp_price is not None else None,
                    "target_tp_price": float(target_tp_price) if target_tp_price is not None else None,
                    "peak_high": px,
                    "current_price": px,
                    "hold_days": 1,
                    "hold_weeks": 0.0,
                    "time_stop_weeks": int(time_stop_weeks) if time_stop_weeks is not None else None,
                    "time_stop_min_ret_pct": (
                        float(time_stop_min_ret_pct) if time_stop_min_ret_pct is not None else None
                    ),
                    "rule_id": str(rule_id or ""),
                    "last_order_no": str(order_no or ""),
                    "updated_at_kst": now_str,
                }
            data["positions"][code] = rec
            self._write_unlocked(data)
            return dict(rec)

    def record_sell(
        self,
        *,
        ticker: str,
        qty: int,
        price: float = 0.0,
        order_no: str = "",
        partial_tp_done: bool | None = None,
    ) -> dict[str, Any] | None:
        """weekly_box_master 매도 체결 수량을 전용 장부에서 차감 (0주 도달 시 제거)."""
        code = _normalize_ticker(ticker)
        sell_qty = int(qty)
        if not code or sell_qty <= 0:
            return None

        now_str = self._now_fn().strftime("%Y-%m-%d %H:%M:%S KST")
        with self._lock:
            data = self._read_unlocked()
            existing = data["positions"].get(code)
            if existing is None:
                return None

            prev_qty = int(existing.get("qty", 0))
            actual_deduct = min(prev_qty, sell_qty)
            rem_qty = prev_qty - actual_deduct
            if rem_qty <= 0:
                data["positions"].pop(code, None)
                self._write_unlocked(data)
                return None

            ratio = rem_qty / max(prev_qty, 1)
            prev_inv = int(existing.get("invested_krw", 0) or 0)
            prev_fee_rem = int(existing.get("buy_fee_remaining_krw", 0) or 0)
            rec = dict(existing)
            rec["qty"] = rem_qty
            rec["invested_krw"] = max(0, int(round(prev_inv * ratio)))
            rec["buy_fee_remaining_krw"] = max(0, int(round(prev_fee_rem * ratio)))
            if price > 0:
                rec["current_price"] = float(price)
            if order_no:
                rec["last_order_no"] = str(order_no)
            if partial_tp_done is not None:
                rec["partial_tp_done"] = bool(partial_tp_done)
            rec["updated_at_kst"] = now_str
            data["positions"][code] = rec
            self._write_unlocked(data)
            return dict(rec)

    def update_position_meta(self, ticker: str, **fields: Any) -> dict[str, Any] | None:
        """이미 장부에 등록된 주봉 마스터 종목의 메타데이터만 안전 갱신 (미등록 종목은 절대 추가 안 함)."""
        code = _normalize_ticker(ticker)
        with self._lock:
            data = self._read_unlocked()
            existing = data["positions"].get(code)
            if existing is None:
                return None
            rec = dict(existing)
            for k, v in fields.items():
                if k in ("ticker", "strategy_id", "qty"):
                    continue
                rec[k] = v
            rec["updated_at_kst"] = self._now_fn().strftime("%Y-%m-%d %H:%M:%S KST")
            data["positions"][code] = rec
            self._write_unlocked(data)
            return dict(rec)

    def reconcile_with_account_holdings(
        self,
        live_holdings: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """
        모의계좌 실잔고(kt00018)와 weekly_master_positions.json을 대조·동기화한다.
          - 장부에 없는 타 전략(단타 등) 종목은 절대 장부에 편입하지 않고 foreign_holdings로 분리 반환.
          - 장부에 있는 종목이 계좌에서 이미 전량 매도되었으면 장부에서 정리.
          - 동일 종목을 타 전략과 함께 보유(live_qty > ledger_qty)해도 장부 수량을 절대 늘리지 않는다.
          - 계좌 잔고가 장부 수량보다 줄어든 경우에만(수동 일부 매도 등) 장부 수량을 live_qty로 보수 축소.
        """
        norm_live: dict[str, dict[str, Any]] = {}
        for k, h in (live_holdings or {}).items():
            if not isinstance(h, dict):
                continue
            code = _normalize_ticker(h.get("ticker") or k)
            qty = int(round(_parse_kiwoom_abs_float(h.get("qty")) or 0.0))
            if code and qty > 0:
                norm_live[code] = dict(h)

        removed_tickers: list[str] = []
        shrunk_tickers: dict[str, dict[str, int]] = {}
        shared_tickers: dict[str, dict[str, int]] = {}
        foreign_holdings: list[dict[str, Any]] = []
        changed = False

        with self._lock:
            data = self._read_unlocked()
            ledger_pos = data["positions"]

            for code in list(ledger_pos.keys()):
                rec = ledger_pos[code]
                ledger_qty = int(rec.get("qty", 0))
                h = norm_live.get(code)
                if h is None:
                    ledger_pos.pop(code, None)
                    removed_tickers.append(code)
                    changed = True
                    continue

                live_qty = int(round(_parse_kiwoom_abs_float(h.get("qty")) or 0.0))
                cur_px = float(_parse_kiwoom_abs_float(h.get("current_price")) or rec.get("current_price") or 0.0)
                if cur_px > 0:
                    rec["current_price"] = cur_px
                    rec["peak_high"] = max(float(rec.get("peak_high", cur_px) or cur_px), cur_px)
                    changed = True

                if live_qty < ledger_qty:
                    ratio = live_qty / max(ledger_qty, 1)
                    prev_inv = int(rec.get("invested_krw", 0) or 0)
                    prev_fee_rem = int(rec.get("buy_fee_remaining_krw", 0) or 0)
                    rec["qty"] = live_qty
                    rec["invested_krw"] = max(0, int(round(prev_inv * ratio)))
                    rec["buy_fee_remaining_krw"] = max(0, int(round(prev_fee_rem * ratio)))
                    shrunk_tickers[code] = {"before_qty": ledger_qty, "after_qty": live_qty}
                    changed = True
                elif live_qty > ledger_qty:
                    shared_tickers[code] = {
                        "weekly_master_qty": ledger_qty,
                        "account_total_qty": live_qty,
                        "foreign_qty": live_qty - ledger_qty,
                    }

            for code, h in norm_live.items():
                if code not in ledger_pos:
                    foreign_holdings.append(
                        {
                            "ticker": code,
                            "name": str(h.get("name") or code),
                            "qty": int(round(_parse_kiwoom_abs_float(h.get("qty")) or 0.0)),
                            "current_price": float(_parse_kiwoom_abs_float(h.get("current_price")) or 0.0),
                            "eval_amount_krw": int(round(_parse_kiwoom_abs_float(h.get("eval_amount_krw")) or 0.0)),
                        }
                    )

            if changed or not self.path.exists():
                self._write_unlocked(data)

            active_copy = {k: dict(v) for k, v in ledger_pos.items()}

        return {
            "active_positions": active_copy,
            "removed_tickers": removed_tickers,
            "shrunk_tickers": shrunk_tickers,
            "shared_tickers": shared_tickers,
            "foreign_holdings": foreign_holdings,
            "foreign_tickers": [f["ticker"] for f in foreign_holdings],
        }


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
        initial_capital_krw: int = MOCK_STRATEGY_BUDGET_KRW,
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
        strategy_budget_krw: int = MOCK_STRATEGY_BUDGET_KRW,
        per_stock_budget_krw: int = MOCK_PER_STOCK_BUDGET_KRW,
        max_concurrent_positions: int = MOCK_MAX_CONCURRENT_POSITIONS,
        strategy_id: str = STRATEGY_ID_WEEKLY_MASTER,
        position_ledger_path: Path | str | None = DEFAULT_POSITION_LEDGER_PATH,
        enforce_position_isolation: bool = True,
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
        self.strategy_id = str(strategy_id or STRATEGY_ID_WEEKLY_MASTER).strip()
        self.strategy_budget_krw = max(1, int(strategy_budget_krw))
        self.per_stock_budget_krw = min(self.strategy_budget_krw, max(1, int(per_stock_budget_krw)))
        self.max_concurrent_positions = max(1, int(max_concurrent_positions))
        self.enforce_position_isolation = bool(enforce_position_isolation)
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
        self.position_ledger = WeeklyMasterPositionLedger(
            position_ledger_path,
            strategy_id=self.strategy_id,
            strategy_budget_krw=self.strategy_budget_krw,
            per_stock_budget_krw=self.per_stock_budget_krw,
            max_concurrent_positions=self.max_concurrent_positions,
            now_fn=self._now_fn,
        )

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
    # 3-C) 전략 배정 자금(1,500만 원) · 종목당 750만 원 · 최대 2종목 수량 계산기
    # -------------------------------------------------------------------------
    def calculate_buy_order_plan(
        self,
        *,
        ticker: str,
        price: float,
        available_cash_krw: int | None = None,
        extra_active_tickers: set[str] | None = None,
        simulated_closed_tickers: set[str] | None = None,
        extra_invested_krw: int = 0,
    ) -> dict[str, Any]:
        """
        weekly_box_master 자금 규칙(총액 1,500만 원 / 종목당 750만 원 / 최대 2종목)에 따라
        신규 매수 허용 여부와 주문 수량을 자동 계산한다.
        """
        code = _normalize_ticker(ticker)
        px = float(price)
        ledger_positions = self.position_ledger.list_positions()
        closed_set = {_normalize_ticker(t) for t in (simulated_closed_tickers or set())}
        extra_set = {_normalize_ticker(t) for t in (extra_active_tickers or set())}

        active_tickers = (set(ledger_positions.keys()) - closed_set) | extra_set
        current_invested_krw = sum(
            max(
                0,
                int(
                    round(
                        _parse_kiwoom_abs_float(p.get("invested_krw"))
                        or (int(p.get("qty", 0)) * float(p.get("avg_entry_price", 0.0) or 0.0))
                    )
                ),
            )
            for t, p in ledger_positions.items()
            if t not in closed_set
        ) + max(0, int(extra_invested_krw))

        remaining_slots = max(0, self.max_concurrent_positions - len(active_tickers))
        remaining_strategy_budget_krw = max(0, self.strategy_budget_krw - current_invested_krw)

        def _blocked(code_reason: str, message: str) -> dict[str, Any]:
            return {
                "allowed": False,
                "ticker": code,
                "price": px,
                "qty": 0,
                "target_budget_krw": self.per_stock_budget_krw,
                "effective_budget_krw": 0,
                "estimated_gross_krw": 0,
                "estimated_fee_krw": 0,
                "estimated_total_krw": 0,
                "active_positions_count": len(active_tickers),
                "max_concurrent_positions": self.max_concurrent_positions,
                "remaining_slots": remaining_slots,
                "current_invested_krw": current_invested_krw,
                "strategy_budget_krw": self.strategy_budget_krw,
                "remaining_strategy_budget_krw": remaining_strategy_budget_krw,
                "reason_code": code_reason,
                "reason": message,
            }

        if not code or px <= 0:
            return _blocked("INVALID_INPUT", "유효하지 않은 종목코드 또는 가격")

        if code in active_tickers:
            return _blocked(
                "DUPLICATE_TICKER",
                f"이미 주봉 마스터 전용 장부에 보유 중인 종목입니다 ({code})",
            )

        if remaining_slots <= 0:
            return _blocked(
                "MAX_POSITIONS_REACHED",
                f"최대 동시 보유 종목 한도 도달 ({len(active_tickers)}/{self.max_concurrent_positions}종목)",
            )

        if remaining_strategy_budget_krw <= 0:
            return _blocked(
                "STRATEGY_BUDGET_EXCEEDED",
                f"전략 배정 총액 한도 초과 ({current_invested_krw:,}원 / {self.strategy_budget_krw:,}원)",
            )

        target_budget = min(self.per_stock_budget_krw, remaining_strategy_budget_krw)
        if available_cash_krw is not None:
            effective_budget = min(target_budget, max(0, int(available_cash_krw)))
        else:
            effective_budget = target_budget

        unit_cost = px * (1.0 + self.buy_cost_rate)
        qty = int(effective_budget // unit_cost) if unit_cost > 0 else 0
        while qty > 0:
            est_gross = int(round(qty * px))
            est_fee = int(round(est_gross * self.buy_cost_rate))
            if (est_gross + est_fee) <= effective_budget and (
                current_invested_krw + est_gross + est_fee
            ) <= self.strategy_budget_krw:
                break
            qty -= 1

        if qty <= 0:
            return _blocked(
                "INSUFFICIENT_BUDGET",
                f"주문 가능 예산({effective_budget:,}원)으로 1주({px:,.0f}원) 매수 불가",
            )

        est_gross = int(round(qty * px))
        est_fee = int(round(est_gross * self.buy_cost_rate))
        est_total = est_gross + est_fee
        return {
            "allowed": True,
            "ticker": code,
            "price": px,
            "qty": qty,
            "target_budget_krw": self.per_stock_budget_krw,
            "effective_budget_krw": effective_budget,
            "estimated_gross_krw": est_gross,
            "estimated_fee_krw": est_fee,
            "estimated_total_krw": est_total,
            "active_positions_count": len(active_tickers),
            "max_concurrent_positions": self.max_concurrent_positions,
            "remaining_slots": remaining_slots,
            "current_invested_krw": current_invested_krw,
            "strategy_budget_krw": self.strategy_budget_krw,
            "remaining_strategy_budget_krw": remaining_strategy_budget_krw,
            "reason_code": "OK",
            "reason": (
                f"매수 가능 ({qty:,}주 · 예상 {est_total:,}원 / 종목당 한도 {self.per_stock_budget_krw:,}원 · "
                f"잔여 슬롯 {remaining_slots}/{self.max_concurrent_positions})"
            ),
        }

    # -------------------------------------------------------------------------
    # 4) 주식 매수 / 매도 주문 전송 (kt10000 / kt10001) + 포지션 격리 + 자금 한도 + 멱등성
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

        # 1차 타 전략 포지션 보호 가드 (SELL: 전용 장부 미등록 종목 또는 보유 수량 초과 매도 원천 차단)
        if self.enforce_position_isolation and side == "SELL":
            owned_qty = self.position_ledger.get_owned_qty(ticker)
            if owned_qty <= 0:
                oid = f"KIWOOM-ISO-{req.trade_date.replace('-', '')}-{self._seq:04d}"
                msg = (
                    f"[타 전략 종목 보호 차단] {ticker}({req.name})는 전용 장부({self.position_ledger.path.name})에 "
                    "미등록된 종목이므로 매도를 원천 차단합니다."
                )
                self._log_api("WARN", msg)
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
                    status="FOREIGN_POSITION_BLOCKED",
                    message=msg,
                    trade_date=req.trade_date,
                    timestamp_kst=ts_now,
                    action_type=action_type,
                )
                if self.dry_run:
                    self.dry_run_log.append(fill)
                else:
                    self.order_history.append(fill)
                return fill

            if int(req.qty) > owned_qty:
                oid = f"KIWOOM-ISO-{req.trade_date.replace('-', '')}-{self._seq:04d}"
                msg = (
                    f"[타 전략 수량 초과 매도 차단] {ticker}({req.name}) 요청 {req.qty}주 > "
                    f"주봉 마스터 전용 장부 보유 {owned_qty}주"
                )
                self._log_api("WARN", msg)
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
                    status="FOREIGN_POSITION_BLOCKED",
                    message=msg,
                    trade_date=req.trade_date,
                    timestamp_kst=ts_now,
                    action_type=action_type,
                )
                if self.dry_run:
                    self.dry_run_log.append(fill)
                else:
                    self.order_history.append(fill)
                return fill

        # 2차 중복 주문 방지(멱등성 가드): 같은 날짜·같은 종목·같은 방향 차단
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

        # 3차 BUY 자금·보유종목 한도 안전 가드 (중복 종목 / 최대 2종목 / 종목당 750만 원 / 전략 총액 1,500만 원)
        if self.enforce_position_isolation and side == "BUY":
            if self.position_ledger.has_position(ticker):
                oid = f"KIWOOM-LIM-{req.trade_date.replace('-', '')}-{self._seq:04d}"
                msg = f"[중복 보유 차단] {ticker}({req.name})는 이미 주봉 마스터 전용 장부에 보유 중입니다."
                self._log_api("WARN", msg)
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
                    status="POSITION_LIMIT_BLOCKED",
                    message=msg,
                    trade_date=req.trade_date,
                    timestamp_kst=ts_now,
                    action_type=action_type,
                )
                if self.dry_run:
                    self.dry_run_log.append(fill)
                else:
                    self.order_history.append(fill)
                return fill

            cur_count = self.position_ledger.count()
            if cur_count >= self.max_concurrent_positions:
                oid = f"KIWOOM-LIM-{req.trade_date.replace('-', '')}-{self._seq:04d}"
                msg = (
                    f"[최대 동시 보유 한도 차단] 현재 주봉 마스터 보유 {cur_count}/{self.max_concurrent_positions}종목 "
                    f"— 신규 매수({ticker}) 차단"
                )
                self._log_api("WARN", msg)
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
                    status="POSITION_LIMIT_BLOCKED",
                    message=msg,
                    trade_date=req.trade_date,
                    timestamp_kst=ts_now,
                    action_type=action_type,
                )
                if self.dry_run:
                    self.dry_run_log.append(fill)
                else:
                    self.order_history.append(fill)
                return fill

            order_total_krw = gross_krw + fee_krw
            if order_total_krw > self.per_stock_budget_krw:
                oid = f"KIWOOM-BUD-{req.trade_date.replace('-', '')}-{self._seq:04d}"
                msg = (
                    f"[종목당 투자금 한도 차단] 주문금액 {order_total_krw:,}원 > "
                    f"종목당 한도 {self.per_stock_budget_krw:,}원 ({ticker})"
                )
                self._log_api("WARN", msg)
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
                    status="BUDGET_LIMIT_BLOCKED",
                    message=msg,
                    trade_date=req.trade_date,
                    timestamp_kst=ts_now,
                    action_type=action_type,
                )
                if self.dry_run:
                    self.dry_run_log.append(fill)
                else:
                    self.order_history.append(fill)
                return fill

            cur_invested = self.position_ledger.total_invested_krw()
            if cur_invested + order_total_krw > self.strategy_budget_krw:
                oid = f"KIWOOM-BUD-{req.trade_date.replace('-', '')}-{self._seq:04d}"
                msg = (
                    f"[전략 배정 총액 한도 차단] 기투자 {cur_invested:,}원 + 주문 {order_total_krw:,}원 > "
                    f"전략 배정 한도 {self.strategy_budget_krw:,}원 ({ticker})"
                )
                self._log_api("WARN", msg)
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
                    status="BUDGET_LIMIT_BLOCKED",
                    message=msg,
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
        # 주문 성공 시 전용 격리 장부(logs/weekly_master_positions.json) 즉시 반영
        if self.enforce_position_isolation:
            if side == "BUY":
                self.position_ledger.record_buy(
                    ticker=ticker,
                    name=req.name,
                    qty=int(req.qty),
                    price=float(req.price),
                    fee_krw=fee_krw,
                    section=req.section,
                    entry_date=req.trade_date,
                    order_no=ord_no,
                )
            else:
                self.position_ledger.record_sell(
                    ticker=ticker,
                    qty=int(req.qty),
                    price=float(req.price),
                    order_no=ord_no,
                    partial_tp_done=(True if action_type == "PARTIAL_TP" else None),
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
            "strategy_id": self.strategy_id,
            "strategy_budget_krw": self.strategy_budget_krw,
            "per_stock_budget_krw": self.per_stock_budget_krw,
            "max_concurrent_positions": self.max_concurrent_positions,
            "enforce_position_isolation": self.enforce_position_isolation,
            "position_ledger_path": str(self.position_ledger.path),
            "weekly_master_positions_count": self.position_ledger.count(),
            "weekly_master_invested_krw": self.position_ledger.total_invested_krw(),
            "dry_run_orders": len(self.dry_run_log),
            "submitted_mock_orders": len(self.order_history),
        }


def run_mock_self_test(
    *,
    env_path: Path | str | None = ENV_FILE_PATH,
    live_balance_check: bool = True,
) -> dict[str, Any]:
    """
    실주문(kt10000/kt10001)을 단 1건도 전송하지 않고 아래 5대 항목을 검증하는 셀프테스트:
      1) 실계좌(api.kiwoom.com / MODE=LIVE / is_mock_server=False / dry_run=False) 이중 안전잠금
      2) 키움 모의계좌 실시간 잔고 조회(kt00001 + kt00018, dry-run 전용) 및 전용 장부 상태 확인
      3) 종목당 750만 원 수량 자동 계산 및 1,500만 원 총액 한도 초과 차단
      4) 최대 동시 보유 2종목 한도 초과 신규 매수 차단
      5) 타 전략(daily_rebound_3m_scanner 등) 보유 종목 매도 원천 차단 및 동일 종목 초과 매도 차단
    """
    import tempfile

    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 1) LIVE / api.kiwoom.com 이중 안전잠금 검증
    live_blocks_ok = True
    with tempfile.TemporaryDirectory(prefix="wm_selftest_env_") as tmp_env_dir:
        tmp_root = Path(tmp_env_dir)
        bad_live_env = tmp_root / ".env.live"
        bad_live_env.write_text(
            "MODE=LIVE\nKIWOOM_BASE_URL=https://mockapi.kiwoom.com\nKIWOOM_APP_KEY=k\nKIWOOM_SECRET_KEY=s\n",
            encoding="utf-8",
        )
        bad_url_env = tmp_root / ".env.url"
        bad_url_env.write_text(
            "MODE=MOCK\nKIWOOM_BASE_URL=https://api.kiwoom.com\nKIWOOM_APP_KEY=k\nKIWOOM_SECRET_KEY=s\n",
            encoding="utf-8",
        )

        for probe in (
            lambda: validate_mock_only_url("https://api.kiwoom.com"),
            lambda: KiwoomApiAdapter(base_url="https://api.kiwoom.com", execution_mode="dry-run"),
            lambda: KiwoomApiAdapter(is_mock_server=False, execution_mode="dry-run"),
            lambda: KiwoomApiAdapter(execution_mode="live"),
            lambda: KiwoomApiAdapter(dry_run=False),
            lambda: KiwoomApiAdapter.from_env(execution_mode="dry-run", env_path=bad_live_env),
            lambda: KiwoomApiAdapter.from_env(execution_mode="dry-run", env_path=bad_url_env),
        ):
            try:
                probe()
                live_blocks_ok = False
            except LiveOrderBlockedError:
                pass
    checks["live_blocked"] = live_blocks_ok

    # 2) 실제 모의계좌 잔고 조회 (dry-run 전용 · 주문 전송 0건)
    balance_info: dict[str, Any] | None = None
    if live_balance_check:
        real_adapter = KiwoomApiAdapter.from_env(execution_mode="dry-run", env_path=env_path)
        real_adapter.position_ledger.ensure_initialized()
        bal = real_adapter.get_account_balance()
        ledger_pos = real_adapter.position_ledger.list_positions()
        foreign_in_account = [
            h for h in bal.get("holdings", []) if _normalize_ticker(h.get("ticker")) not in ledger_pos
        ]
        balance_info = {
            "base_url": real_adapter.base_url,
            "execution_mode": real_adapter.execution_mode,
            "cash_krw": bal["cash_krw"],
            "deposit_krw": bal["deposit_krw"],
            "total_eval_krw": bal["total_eval_krw"],
            "total_equity_krw": bal["total_equity_krw"],
            "account_holdings_count": bal["holdings_count"],
            "weekly_master_positions_count": len(ledger_pos),
            "foreign_holdings_count": len(foreign_in_account),
            "foreign_tickers": [h["ticker"] for h in foreign_in_account],
            "ledger_path": str(real_adapter.position_ledger.path),
        }
        checks["mock_balance_query"] = (
            real_adapter.base_url == ALLOWED_MOCK_BASE_URL
            and bal["cash_krw"] >= 0
            and bal["total_equity_krw"] >= 0
        )
    else:
        checks["mock_balance_query"] = True
    details["mock_balance"] = balance_info

    # 3~5) 750만 원 수량 계산 + 2종목 한도 + 1,500만 원 총액 한도 + 타 전략 격리 (임시 장부 사용 · 실주문 0건)
    with tempfile.TemporaryDirectory(prefix="wm_selftest_iso_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        sim_ledger_path = tmp_root / "weekly_master_positions.json"
        sim_adapter = KiwoomApiAdapter(
            app_key="SELFTEST_KEY",
            app_secret="SELFTEST_SECRET",
            base_url=ALLOWED_MOCK_BASE_URL,
            is_mock_server=True,
            execution_mode="dry-run",
            strategy_budget_krw=MOCK_STRATEGY_BUDGET_KRW,
            per_stock_budget_krw=MOCK_PER_STOCK_BUDGET_KRW,
            max_concurrent_positions=MOCK_MAX_CONCURRENT_POSITIONS,
            position_ledger_path=sim_ledger_path,
            idempotency_dir=tmp_root / "idem",
            error_log_path=tmp_root / "api.log",
            token_cache_path=tmp_root / "tok.json",
            enforce_position_isolation=True,
        )

        # (3) 750만 원 수량 자동 계산 (예: 70,000원 -> 107주, 총 7,493,745원 <= 7,500,000원)
        plan1 = sim_adapter.calculate_buy_order_plan(
            ticker="005930",
            price=70_000.0,
            available_cash_krw=50_000_000,
        )
        expected_qty1 = int(MOCK_PER_STOCK_BUDGET_KRW // (70_000.0 * 1.0005))
        over_budget_fill = sim_adapter.place_order(
            OrderRequest(
                ticker="005930",
                name="삼성전자",
                side="BUY",
                qty=expected_qty1 + 10,
                price=70_000.0,
                order_type="MARKET",
                reason="셀프테스트 750만 초과 차단",
                section="SECTION1_BREAKOUT",
                trade_date="2026-12-15",
                action_type="BUY",
            )
        )
        ok_dry_fill = sim_adapter.place_order(
            OrderRequest(
                ticker="005930",
                name="삼성전자",
                side="BUY",
                qty=plan1["qty"],
                price=70_000.0,
                order_type="MARKET",
                reason="셀프테스트 750만 정상 DRY-RUN",
                section="SECTION1_BREAKOUT",
                trade_date="2026-12-15",
                action_type="BUY",
            )
        )
        checks["sizing_7_5m"] = (
            plan1["allowed"] is True
            and plan1["qty"] == expected_qty1
            and plan1["estimated_total_krw"] <= MOCK_PER_STOCK_BUDGET_KRW
            and over_budget_fill.status == "BUDGET_LIMIT_BLOCKED"
            and ok_dry_fill.status == "DRY_RUN"
        )
        details["sizing_sample"] = {
            "ticker": "005930",
            "price": 70_000,
            "calc_qty": plan1["qty"],
            "estimated_total_krw": plan1["estimated_total_krw"],
            "per_stock_limit_krw": MOCK_PER_STOCK_BUDGET_KRW,
            "over_budget_status": over_budget_fill.status,
            "normal_dry_run_status": ok_dry_fill.status,
        }

        # (4) 최대 동시 보유 2종목 한도 + 1,500만 원 총액 한도 검증
        sim_adapter.position_ledger.record_buy(
            ticker="005930",
            name="삼성전자",
            qty=plan1["qty"],
            price=70_000.0,
            fee_krw=plan1["estimated_fee_krw"],
            section="SECTION1_BREAKOUT",
            entry_date="2026-12-15",
        )
        plan2 = sim_adapter.calculate_buy_order_plan(
            ticker="000660",
            price=200_000.0,
            available_cash_krw=42_000_000,
        )
        sim_adapter.position_ledger.record_buy(
            ticker="000660",
            name="SK하이닉스",
            qty=plan2["qty"],
            price=200_000.0,
            fee_krw=plan2["estimated_fee_krw"],
            section="SECTION3_WEEKLY_PULLBACK",
            entry_date="2026-12-15",
        )
        plan3 = sim_adapter.calculate_buy_order_plan(
            ticker="035420",
            price=200_000.0,
            available_cash_krw=35_000_000,
        )
        third_buy_fill = sim_adapter.place_order(
            OrderRequest(
                ticker="035420",
                name="NAVER",
                side="BUY",
                qty=10,
                price=200_000.0,
                order_type="MARKET",
                reason="셀프테스트 3번째 종목 차단",
                section="SECTION1_BREAKOUT",
                trade_date="2026-12-15",
                action_type="BUY",
            )
        )
        total_inv = sim_adapter.position_ledger.total_invested_krw()
        checks["max_2_positions_and_15m_cap"] = (
            plan2["allowed"] is True
            and total_inv <= MOCK_STRATEGY_BUDGET_KRW
            and sim_adapter.position_ledger.count() == 2
            and plan3["allowed"] is False
            and plan3["reason_code"] == "MAX_POSITIONS_REACHED"
            and third_buy_fill.status == "POSITION_LIMIT_BLOCKED"
        )
        details["slot_limit_sample"] = {
            "held_count": sim_adapter.position_ledger.count(),
            "total_invested_krw": total_inv,
            "strategy_limit_krw": MOCK_STRATEGY_BUDGET_KRW,
            "third_plan_reason_code": plan3["reason_code"],
            "third_order_status": third_buy_fill.status,
        }

        # (5) 타 전략(daily_rebound_3m_scanner) 포지션 격리 검증
        # 계좌에 단타 종목(035720 카카오 200주) + 공유 종목(005930 주봉마스터 107주 + 단타 50주 = 157주) 공존 가정
        recon = sim_adapter.position_ledger.reconcile_with_account_holdings(
            {
                "005930": {"ticker": "005930", "name": "삼성전자", "qty": plan1["qty"] + 50, "current_price": 71_000.0},
                "000660": {"ticker": "000660", "name": "SK하이닉스", "qty": plan2["qty"], "current_price": 205_000.0},
                "035720": {"ticker": "035720", "name": "카카오(단타)", "qty": 200, "current_price": 45_000.0},
            }
        )
        foreign_sell_fill = sim_adapter.place_order(
            OrderRequest(
                ticker="035720",
                name="카카오(단타)",
                side="SELL",
                qty=200,
                price=45_000.0,
                order_type="MARKET",
                reason="셀프테스트 타전략 매도 차단",
                section="SECTION1_BREAKOUT",
                trade_date="2026-12-15",
                action_type="FULL_EXIT",
            )
        )
        oversell_shared_fill = sim_adapter.place_order(
            OrderRequest(
                ticker="005930",
                name="삼성전자",
                side="SELL",
                qty=plan1["qty"] + 50,  # 단타 50주까지 합쳐서 매도 시도 -> 차단되어야 함!
                price=71_000.0,
                order_type="MARKET",
                reason="셀프테스트 공유종목 초과매도 차단",
                section="SECTION1_BREAKOUT",
                trade_date="2026-12-15",
                action_type="FULL_EXIT",
            )
        )
        own_sell_dry = sim_adapter.place_order(
            OrderRequest(
                ticker="005930",
                name="삼성전자",
                side="SELL",
                qty=plan1["qty"],  # 주봉 마스터 보유분(107주)만 매도 -> DRY_RUN 허용!
                price=71_000.0,
                order_type="MARKET",
                reason="셀프테스트 주봉마스터 보유분 정상 매도 DRY-RUN",
                section="SECTION1_BREAKOUT",
                trade_date="2026-12-15",
                action_type="FULL_EXIT",
            )
        )
        checks["foreign_strategy_isolation"] = (
            "035720" in recon["foreign_tickers"]
            and not sim_adapter.position_ledger.has_position("035720")
            and sim_adapter.position_ledger.get_owned_qty("005930") == plan1["qty"]
            and recon["shared_tickers"]["005930"]["foreign_qty"] == 50
            and foreign_sell_fill.status == "FOREIGN_POSITION_BLOCKED"
            and oversell_shared_fill.status == "FOREIGN_POSITION_BLOCKED"
            and own_sell_dry.status == "DRY_RUN"
        )
        details["isolation_sample"] = {
            "foreign_tickers_detected": recon["foreign_tickers"],
            "shared_ticker_protection": recon["shared_tickers"],
            "foreign_sell_status": foreign_sell_fill.status,
            "shared_oversell_status": oversell_shared_fill.status,
            "own_qty_sell_status": own_sell_dry.status,
        }

    all_passed = all(checks.values())
    return {
        "all_passed": all_passed,
        "checks": checks,
        "details": details,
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


def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="weekly_box_master 키움 모의투자(MODE=MOCK 전용) 브로커 어댑터 셀프테스트"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="실주문 없이 모의계좌 잔고 조회 + 750만 원 수량 계산 + 2종목 한도 + 타전략 격리 + LIVE 차단 검증",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="실제 모의계좌 잔고 API 조회를 생략하고 오프라인 규칙만 점검",
    )
    args = parser.parse_args()

    if not args.self_test:
        parser.print_help()
        return

    res = run_mock_self_test(live_balance_check=not args.offline)
    checks = res["checks"]
    details = res["details"]
    print("=" * 72)
    print("[weekly_box_master 키움 모의투자 안전장치 · 포지션 격리 셀프테스트]")
    print("=" * 72)
    for k, ok in checks.items():
        print(f"  - {k:<30}: {'PASS' if ok else 'FAIL'}")

    bal = details.get("mock_balance")
    if bal:
        print("-" * 72)
        print(f"  [모의계좌 실조회 (DRY-RUN · 주문 0건)] 서버: {bal['base_url']}")
        print(
            f"  예수금(주문가능): {bal['cash_krw']:,}원 | 총평가자산: {bal['total_equity_krw']:,}원 | "
            f"계좌 보유: {bal['account_holdings_count']}종목"
        )
        print(
            f"  주봉마스터 장부({bal['ledger_path']}): {bal['weekly_master_positions_count']}종목 | "
            f"타전략 격리 보호: {bal['foreign_holdings_count']}종목 {bal['foreign_tickers']}"
        )

    sz = details.get("sizing_sample", {})
    sl = details.get("slot_limit_sample", {})
    iso = details.get("isolation_sample", {})
    print("-" * 72)
    print(
        f"  [750만 원 수량 계산] {sz.get('ticker')} @ {sz.get('price', 0):,}원 -> "
        f"{sz.get('calc_qty', 0):,}주 (예상 {sz.get('estimated_total_krw', 0):,}원 / 한도 {sz.get('per_stock_limit_krw', 0):,}원) | "
        f"초과주문: {sz.get('over_budget_status')}"
    )
    print(
        f"  [2종목 / 1,500만 원 한도] 보유 {sl.get('held_count', 0)}/2종목 "
        f"(합계 {sl.get('total_invested_krw', 0):,}원 / 한도 {sl.get('strategy_limit_krw', 0):,}원) | "
        f"3번째 매수: {sl.get('third_order_status')}"
    )
    print(
        f"  [타전략 포지션 격리] 단타종목 감지={iso.get('foreign_tickers_detected')} | "
        f"단타매도={iso.get('foreign_sell_status')} | 공유종목 초과매도={iso.get('shared_oversell_status')} | "
        f"주봉마스터 보유분 매도={iso.get('own_qty_sell_status')}"
    )
    print("=" * 72)
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    _cli_main()
