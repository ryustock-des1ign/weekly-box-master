"""
주봉 박스상단(weekly_box_master) 100% 로컬 가상매매(모의매매) 엔진 + 순백색 리포트 생성기.

- config/optimal_trading_rules.json 자동 로드 (전략 배정 총액 1,500만 원, 종목당 750만 원, 최대 2종목, 왕복비용 0.30%, 시가 갭 필터 +3.0%/-1.5%)
- broker_adapter.py의 PaperBrokerAdapter(기본) / KiwoomApiAdapter(MODE=MOCK 전용 · 포지션 격리 안전 가드) 분리 연동
- 주봉 마스터 전용 격리 포지션 장부: logs/weekly_master_positions.json
- 가상매매 대시보드 상태: data/paper_positions.json
- 누적 청산 원장: logs/paper_ledger_weekly.csv
- 순백색 대시보드: reports/latest_weekly_paper_report.html
- --replay-test: 임시 경로에서 실제 원장 오염 없이 최근 6개월 실데이터 리플레이 시뮬레이션 실행
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import html as html_lib
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any
import webbrowser

import numpy as np
import pandas as pd

from broker_adapter import (
    ALLOWED_MOCK_BASE_URL,
    BaseBrokerAdapter,
    KiwoomApiAdapter,
    OrderFill,
    OrderRequest,
    PaperBrokerAdapter,
    create_broker_adapter,
    infer_action_type,
)
from config import (
    DATA_CACHE_DIR,
    DEFAULT_CONFIG,
    KST,
    LOGS_DIR,
    MOCK_MAX_CONCURRENT_POSITIONS,
    MOCK_PER_STOCK_BUDGET_KRW,
    MOCK_POSITION_WEIGHT_PCT,
    MOCK_STRATEGY_BUDGET_KRW,
    PROJECT_ROOT,
    REPORTS_DIR,
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
    WEEKLY_MASTER_POSITIONS_PATH,
    MasterConfig,
)
from data_loader import PARQUET_LOAD_MAX_WORKERS
from weekly_backtest_analyzer import (
    FP_EPS,
    OPTIMAL_RULES_JSON_PATH,
    SECTION_LABELS,
    SECTION_ORDER,
    SECTION_SHORT_LABELS,
    ExitRuleSpec,
    extract_all_historical_signals,
)


DEFAULT_POSITIONS_PATH = PROJECT_ROOT / "data" / "paper_positions.json"
DEFAULT_MOCK_POSITIONS_PATH = WEEKLY_MASTER_POSITIONS_PATH
DEFAULT_LEDGER_PATH = LOGS_DIR / "paper_ledger_weekly.csv"
DEFAULT_REPORT_PATH = REPORTS_DIR / "latest_weekly_paper_report.html"

LEDGER_COLUMNS: list[str] = [
    "진입일",
    "청산일",
    "섹션",
    "종목코드",
    "종목명",
    "진입가",
    "청산가",
    "청산수량",
    "청산비중",
    "청산사유",
    "순수익률(%)",
    "원화순손익(원)",
    "누적가상자산(원)",
]

SECTION_PRIORITY: dict[str, int] = {
    STRATEGY_SECTION1: 1,
    STRATEGY_SECTION3: 2,
    STRATEGY_SECTION2: 3,
}


# =============================================================================
# 1. 무창 실행 스트림/오류 로깅
# =============================================================================
def _configure_windowless_streams() -> None:
    """pythonw.exe 무콘솔 실행 시 stdout/stderr가 None이어도 안전하게 로그 파일에 기록."""
    if sys.stdout is None or sys.stderr is None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        fh = open(LOGS_DIR / "paper_last_run.log", "w", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = fh
        if sys.stderr is None:
            sys.stderr = fh


def _write_paper_error_log(exc: BaseException) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    err_path = LOGS_DIR / "paper_error.log"
    ts = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    with err_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n[{ts}] {type(exc).__name__}: {exc}\n{traceback.format_exc()}\n{'=' * 72}\n")
    return err_path


# =============================================================================
# 2. 설정 로드 (config/optimal_trading_rules.json)
# =============================================================================
@dataclass(frozen=True)
class PaperTradingConfig:
    initial_capital_krw: int = MOCK_STRATEGY_BUDGET_KRW
    position_weight_pct: float = MOCK_POSITION_WEIGHT_PCT
    slot_budget_krw: int = MOCK_PER_STOCK_BUDGET_KRW
    max_concurrent_positions: int = MOCK_MAX_CONCURRENT_POSITIONS
    allow_duplicate_ticker: bool = False
    round_trip_cost_pct: float = 0.30
    buy_cost_pct: float = 0.05
    sell_cost_pct: float = 0.25
    gap_filter_enabled: bool = True
    max_gap_up_pct: float = 3.0
    max_gap_down_pct: float = -1.5
    broker_mode: str = "paper"
    live_order_blocked: bool = True
    isolate_strategy_positions: bool = True
    positions_path: Path = DEFAULT_POSITIONS_PATH
    mock_positions_path: Path = DEFAULT_MOCK_POSITIONS_PATH
    ledger_path: Path = DEFAULT_LEDGER_PATH
    report_path: Path = DEFAULT_REPORT_PATH
    section_rules: dict[str, ExitRuleSpec] = field(default_factory=dict)


def _rule_spec_from_json(sec_key: str, sec_obj: dict[str, Any]) -> ExitRuleSpec:
    er = sec_obj["exit_rules"]
    tp_pct = er.get("take_profit_pct")
    ptp_pct = er.get("partial_take_profit_pct")
    sl_pct = er.get("stop_loss_pct")
    tr_pct = er.get("trailing_stop_pct")
    ts_min = er.get("time_stop_min_ret_pct")
    return ExitRuleSpec(
        rule_id=str(sec_obj.get("selected_rule_id", f"RULE_{sec_key}")),
        category=str(sec_obj.get("category", "CUSTOM")),
        label=str(sec_obj.get("selected_rule_label", sec_key)),
        stop_loss_type=str(er.get("stop_loss_type", "weekly_up_close")),
        stop_loss_pct=(float(sl_pct) / 100.0) if sl_pct is not None else None,
        take_profit_pct=(float(tp_pct) / 100.0) if tp_pct is not None else None,
        partial_tp_pct=(float(ptp_pct) / 100.0) if ptp_pct is not None else None,
        partial_tp_ratio=float(er.get("partial_take_profit_ratio", 0.0) or 0.0),
        trailing_stop_pct=(float(tr_pct) / 100.0) if tr_pct is not None else None,
        post_partial_up_exit=er.get("post_partial_up_exit"),
        move_sl_to_breakeven=bool(er.get("move_sl_to_breakeven", False)),
        time_stop_weeks=int(er["time_stop_weeks"]) if er.get("time_stop_weeks") is not None else None,
        time_stop_min_ret_pct=(float(ts_min) / 100.0) if ts_min is not None else 0.0,
        max_hold_days=int(er.get("max_hold_trading_days", 100)),
    )


def load_paper_trading_config(
    rules_json_path: Path = OPTIMAL_RULES_JSON_PATH,
) -> PaperTradingConfig:
    """config/optimal_trading_rules.json에서 가상매매 설정 및 섹션별 청산 규칙 자동 로드."""
    if not rules_json_path.exists():
        raise FileNotFoundError(f"최적 매매 규칙 JSON 파일이 없습니다: {rules_json_path}")

    raw = json.loads(rules_json_path.read_text(encoding="utf-8"))
    pt = raw.get("paper_trading", {})
    mt = raw.get("mock_trading", {})
    gf = pt.get("entry_gap_filter", {})

    section_rules: dict[str, ExitRuleSpec] = {}
    for sec_key, sec_obj in raw.get("sections", {}).items():
        section_rules[str(sec_key)] = _rule_spec_from_json(str(sec_key), sec_obj)

    def _resolve(rel_or_abs: str | None, default_path: Path) -> Path:
        if not rel_or_abs:
            return default_path
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    mock_pos_raw = mt.get("positions_ledger_file") or pt.get("mock_positions_file")
    return PaperTradingConfig(
        initial_capital_krw=int(
            pt.get("initial_capital_krw", mt.get("strategy_budget_krw", MOCK_STRATEGY_BUDGET_KRW))
        ),
        position_weight_pct=float(
            pt.get("position_weight_pct", mt.get("position_weight_pct", MOCK_POSITION_WEIGHT_PCT))
        ),
        slot_budget_krw=int(
            pt.get("slot_budget_krw", mt.get("per_stock_budget_krw", MOCK_PER_STOCK_BUDGET_KRW))
        ),
        max_concurrent_positions=int(
            pt.get(
                "max_concurrent_positions",
                mt.get("max_concurrent_positions", MOCK_MAX_CONCURRENT_POSITIONS),
            )
        ),
        allow_duplicate_ticker=bool(pt.get("allow_duplicate_ticker", False)),
        round_trip_cost_pct=float(pt.get("round_trip_cost_pct", 0.30)),
        buy_cost_pct=float(pt.get("buy_cost_pct", 0.05)),
        sell_cost_pct=float(pt.get("sell_cost_pct", 0.25)),
        gap_filter_enabled=bool(gf.get("enabled", True)),
        max_gap_up_pct=float(gf.get("max_gap_up_pct", 3.0)),
        max_gap_down_pct=float(gf.get("max_gap_down_pct", -1.5)),
        broker_mode=str(pt.get("broker_mode", "paper")),
        live_order_blocked=bool(pt.get("live_order_blocked", True)),
        isolate_strategy_positions=bool(mt.get("isolate_strategy_positions", True)),
        positions_path=_resolve(pt.get("positions_file"), DEFAULT_POSITIONS_PATH),
        mock_positions_path=_resolve(mock_pos_raw, DEFAULT_MOCK_POSITIONS_PATH),
        ledger_path=_resolve(pt.get("ledger_file"), DEFAULT_LEDGER_PATH),
        report_path=_resolve(pt.get("report_file"), DEFAULT_REPORT_PATH),
        section_rules=section_rules,
    )


# =============================================================================
# 3. 포지션 / 계좌 상태 모델 및 일별 가상매매 엔진
# =============================================================================
@dataclass
class PaperPosition:
    ticker: str
    name: str
    market: str
    section: str
    signal_date: str
    entry_date: str
    entry_price: float
    initial_qty: int
    qty: int
    remaining_weight: float
    buy_fee_total_krw: int
    buy_fee_remaining_krw: int
    box_top_stop: float
    partial_tp_done: bool = False
    partial_tp_price: float | None = None
    target_tp_price: float | None = None
    peak_high: float = 0.0
    current_price: float = 0.0
    hold_days: int = 0
    hold_weeks: float = 0.0
    time_stop_weeks: int | None = None
    time_stop_min_ret_pct: float | None = None
    rule_id: str = ""

    @property
    def market_value_krw(self) -> int:
        return int(round(self.qty * self.current_price))

    @property
    def cost_basis_krw(self) -> int:
        return int(round(self.qty * self.entry_price)) + int(self.buy_fee_remaining_krw)

    @property
    def unrealized_pnl_krw(self) -> int:
        return self.market_value_krw - self.cost_basis_krw

    @property
    def unrealized_pnl_pct(self) -> float:
        cb = self.cost_basis_krw
        if cb <= 0:
            return 0.0
        return round((self.unrealized_pnl_krw / cb) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["section_label"] = SECTION_SHORT_LABELS.get(self.section, self.section)
        d["market_value_krw"] = self.market_value_krw
        d["cost_basis_krw"] = self.cost_basis_krw
        d["unrealized_pnl_krw"] = self.unrealized_pnl_krw
        d["unrealized_pnl_pct"] = self.unrealized_pnl_pct
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PaperPosition":
        fields_keep = {f.name for f in cls.__dataclass_fields__.values()}
        cleaned = {k: v for k, v in d.items() if k in fields_keep}
        return cls(**cleaned)


class WeeklyPaperTrader:
    """
    주봉 박스상단 3-섹션 가상매매(모의매매) 계좌·시뮬레이션 엔진.
    - 정확 원화 회계 정합성 보장: 모든 포지션 청산 시 cash == initial_capital + sum(ledger 원화순손익) (±0원)
    - 브로커 어댑터(PaperBrokerAdapter / KiwoomApiAdapter) 분리
    """

    def __init__(
        self,
        pt_config: PaperTradingConfig,
        broker: BaseBrokerAdapter | None = None,
    ) -> None:
        self.cfg = pt_config
        self.broker: BaseBrokerAdapter = broker or create_broker_adapter(
            mode=pt_config.broker_mode,
            initial_capital_krw=pt_config.initial_capital_krw,
            buy_cost_pct=pt_config.buy_cost_pct,
            sell_cost_pct=pt_config.sell_cost_pct,
        )
        self.cash_krw: int = int(pt_config.initial_capital_krw)
        self.realized_pnl_krw: int = 0
        self.positions: dict[str, PaperPosition] = {}
        self.ledger_rows: list[dict[str, Any]] = []
        self.equity_curve: list[dict[str, Any]] = []
        self.peak_equity_krw: int = int(pt_config.initial_capital_krw)
        self.mdd_pct: float = 0.0
        self.last_run_date: str = ""
        self.all_gap_skipped: list[dict[str, Any]] = []
        self.last_day_events: dict[str, Any] = {
            "date": "",
            "new_entries": [],
            "gap_skipped": [],
            "exits": [],
        }

    # -------------------------------------------------------------------------
    # 회계 / 성과 지표
    # -------------------------------------------------------------------------
    def total_market_value_krw(self) -> int:
        return sum(p.market_value_krw for p in self.positions.values())

    def total_unrealized_pnl_krw(self) -> int:
        return sum(p.unrealized_pnl_krw for p in self.positions.values())

    def total_equity_krw(self) -> int:
        return int(self.cash_krw + self.total_market_value_krw())

    def total_return_pct(self) -> float:
        init = self.cfg.initial_capital_krw
        if init <= 0:
            return 0.0
        return round(((self.total_equity_krw() / init) - 1.0) * 100.0, 2)

    def compute_ledger_metrics(self) -> dict[str, Any]:
        """누적 청산 원장 기준 승률, PF, 평균 수익률, 거래 건수 산출."""
        n = len(self.ledger_rows)
        if n == 0:
            return {
                "closed_events": 0,
                "win_count": 0,
                "loss_count": 0,
                "win_rate_pct": 0.0,
                "avg_ret_pct": 0.0,
                "profit_factor": 0.0,
                "realized_pnl_krw": int(self.realized_pnl_krw),
                "mdd_pct": round(float(self.mdd_pct), 2),
            }

        pnls = np.array([float(r["원화순손익(원)"]) for r in self.ledger_rows], dtype=float)
        rets = np.array([float(r["순수익률(%)"]) for r in self.ledger_rows], dtype=float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        gp = float(np.sum(wins)) if len(wins) > 0 else 0.0
        gl = float(abs(np.sum(losses))) if len(losses) > 0 else 0.0
        if gl > FP_EPS:
            pf = gp / gl
        elif gp > 0:
            pf = 99.0
        else:
            pf = 0.0

        return {
            "closed_events": int(n),
            "win_count": int(len(wins)),
            "loss_count": int(len(losses)),
            "win_rate_pct": round((len(wins) / n) * 100.0, 2),
            "avg_ret_pct": round(float(np.mean(rets)), 2),
            "profit_factor": round(float(pf), 2),
            "realized_pnl_krw": int(round(float(np.sum(pnls)))),
            "mdd_pct": round(float(self.mdd_pct), 2),
        }

    # -------------------------------------------------------------------------
    # 시가 갭 필터 판정
    # -------------------------------------------------------------------------
    def evaluate_gap_filter(self, signal_close: float, entry_open: float) -> tuple[bool, float, str]:
        """
        1단계 실패 분석 기반 시가 갭 필터:
          - 익영업일 시가가 전일(신호일) 종가 대비 +3.0% 이상 -> 진입 보류 (GAP_SKIPPED)
          - 익영업일 시가가 전일(신호일) 종가 대비 -1.5% 이하 -> 진입 보류 (GAP_SKIPPED)
        반환: (통과 여부, gap_pct, 사유)
        """
        if signal_close <= 0 or entry_open <= 0:
            return False, 0.0, "유효하지 않은 시가/종가"
        gap_pct = ((entry_open / signal_close) - 1.0) * 100.0
        if not self.cfg.gap_filter_enabled:
            return True, gap_pct, ""
        if gap_pct >= self.cfg.max_gap_up_pct - FP_EPS:
            return (
                False,
                gap_pct,
                f"시가 갭상승 추격 방지 ({gap_pct:+.2f}% ≥ +{self.cfg.max_gap_up_pct:.1f}%)",
            )
        if gap_pct <= self.cfg.max_gap_down_pct + FP_EPS:
            return (
                False,
                gap_pct,
                f"시가 갭하락 약세 회피 ({gap_pct:+.2f}% ≤ {self.cfg.max_gap_down_pct:.1f}%)",
            )
        return True, gap_pct, ""

    # -------------------------------------------------------------------------
    # 단일 매도 체결 + 원장 기록 헬퍼
    # -------------------------------------------------------------------------
    def _execute_sell(
        self,
        pos: PaperPosition,
        sell_qty: int,
        exit_price: float,
        trade_date: str,
        order_type: str,
        exit_reason: str,
    ) -> dict[str, Any] | None:
        qty_to_sell = min(int(sell_qty), int(pos.qty))
        if qty_to_sell <= 0:
            return None

        req = OrderRequest(
            ticker=pos.ticker,
            name=pos.name,
            side="SELL",
            qty=qty_to_sell,
            price=float(exit_price),
            order_type=order_type,
            reason=exit_reason,
            section=pos.section,
            trade_date=trade_date,
        )
        fill = self.broker.place_order(req)
        if fill.status != "FILLED" or fill.filled_qty <= 0:
            return None

        # 매수 수수료 비례 배분 (전량 청산 시 잔여 매수 수수료 전액 정산 -> 0원 오차 보장)
        is_full_exit = fill.filled_qty >= pos.qty
        if is_full_exit:
            buy_fee_part = int(pos.buy_fee_remaining_krw)
            pos.buy_fee_remaining_krw = 0
        else:
            buy_fee_part = int(round(pos.buy_fee_remaining_krw * (fill.filled_qty / pos.qty)))
            pos.buy_fee_remaining_krw = max(0, pos.buy_fee_remaining_krw - buy_fee_part)

        buy_gross_part = int(round(fill.filled_qty * pos.entry_price))
        cost_part = buy_gross_part + buy_fee_part
        proceeds_net = int(fill.net_cash_delta_krw)  # sell_gross - sell_fee
        net_pnl_krw = proceeds_net - cost_part
        net_ret_pct = round((net_pnl_krw / cost_part) * 100.0, 2) if cost_part > 0 else 0.0

        self.cash_krw += proceeds_net
        self.realized_pnl_krw += net_pnl_krw

        sold_weight = round(fill.filled_qty / max(pos.initial_qty, 1), 2)
        pos.qty -= fill.filled_qty
        pos.remaining_weight = round(pos.qty / max(pos.initial_qty, 1), 2)
        pos.current_price = float(exit_price)

        if pos.qty <= 0:
            self.positions.pop(pos.ticker, None)

        cum_equity = self.total_equity_krw()
        ledger_row = {
            "진입일": pos.entry_date,
            "청산일": trade_date,
            "섹션": SECTION_SHORT_LABELS.get(pos.section, pos.section),
            "종목코드": pos.ticker,
            "종목명": pos.name,
            "진입가": int(round(pos.entry_price)),
            "청산가": int(round(exit_price)),
            "청산수량": int(fill.filled_qty),
            "청산비중": f"{int(round(sold_weight * 100))}%",
            "청산사유": exit_reason,
            "순수익률(%)": net_ret_pct,
            "원화순손익(원)": int(net_pnl_krw),
            "누적가상자산(원)": int(cum_equity),
        }
        self.ledger_rows.append(ledger_row)
        return ledger_row

    # -------------------------------------------------------------------------
    # 단일 영업일 가상매매 처리 (0봉 오차 · 미래참조 차단)
    # -------------------------------------------------------------------------
    def process_trading_day(
        self,
        trade_date: str,
        daily_bars: dict[str, dict[str, Any]],
        pending_signals: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        단일 영업일(trade_date)에 대해:
          1) 전일 확정 신호 -> 당일 시가(Open) 갭 필터링 및 신규 진입 (최대 5슬롯, 종목당 20%, 중복금지)
          2) 보유 포지션 장중 익절/분할익절/손절 및 종가 주봉UP 이탈·시간손절 처리
          3) 장 마감 평가자산 및 MDD 갱신
        """
        day_entries: list[dict[str, Any]] = []
        day_gap_skipped: list[dict[str, Any]] = []
        day_exits: list[dict[str, Any]] = []

        # 1단계: 장 시작(09:00) 전일 확정 신호 익영업일 시가 진입
        if pending_signals:
            ordered = sorted(
                pending_signals,
                key=lambda s: (
                    SECTION_PRIORITY.get(str(s.get("section", "")), 9),
                    -float(s.get("score", 0.0) or 0.0),
                    str(s.get("ticker", "")),
                ),
            )
            for sig in ordered:
                ticker = str(sig["ticker"]).zfill(6)
                name = str(sig.get("name", ticker))
                market = str(sig.get("market", ""))
                section = str(sig["section"])
                sig_date = str(sig["signal_date"])
                sig_close = float(sig["signal_close"])
                box_top = float(sig["box_top"])

                bar = daily_bars.get(ticker)
                if not bar:
                    continue
                open_px = float(bar["open"])
                if np.isnan(open_px) or open_px <= 0:
                    continue

                # 중복 종목 진입 금지
                if not self.cfg.allow_duplicate_ticker and ticker in self.positions:
                    continue

                # 시가 갭 필터 (+3.0% 이상 / -1.5% 이하 보류)
                gap_ok, gap_pct, gap_reason = self.evaluate_gap_filter(sig_close, open_px)
                if not gap_ok:
                    skip_rec = {
                        "date": trade_date,
                        "signal_date": sig_date,
                        "section": section,
                        "section_label": SECTION_SHORT_LABELS.get(section, section),
                        "ticker": ticker,
                        "name": name,
                        "market": market,
                        "signal_close": int(round(sig_close)),
                        "open_price": int(round(open_px)),
                        "gap_pct": round(gap_pct, 2),
                        "status": "GAP_SKIPPED",
                        "reason": gap_reason,
                    }
                    day_gap_skipped.append(skip_rec)
                    self.all_gap_skipped.append(skip_rec)
                    continue

                # 최대 동시 보유 5종목 슬롯 제한
                if len(self.positions) >= self.cfg.max_concurrent_positions:
                    continue

                # 종목당 배분 예산 (전략 총액 1,500만 원 / 종목당 750만 원 / 최대 2종목 한도 준수)
                est_equity = self.cash_krw + sum(
                    int(round(p.qty * float(daily_bars.get(p.ticker, {}).get("open", p.current_price))))
                    for p in self.positions.values()
                )
                weight_budget = int(round(est_equity * (self.cfg.position_weight_pct / 100.0)))
                target_budget = min(self.cfg.slot_budget_krw, weight_budget) if self.cfg.slot_budget_krw > 0 else weight_budget
                budget = min(self.cash_krw, target_budget)
                unit_cost = open_px * (1.0 + self.cfg.buy_cost_pct / 100.0)
                qty = int(budget // unit_cost) if unit_cost > 0 else 0
                if qty <= 0:
                    continue

                req = OrderRequest(
                    ticker=ticker,
                    name=name,
                    side="BUY",
                    qty=qty,
                    price=open_px,
                    order_type="MARKET_OPEN",
                    reason=f"{SECTION_SHORT_LABELS.get(section, section)} 익영업일 시가 진입",
                    section=section,
                    trade_date=trade_date,
                )
                fill = self.broker.place_order(req)
                if fill.status != "FILLED" or fill.filled_qty <= 0:
                    continue

                # 현금 부족 방지 (반올림 1원 차이 안전 보정)
                if self.cash_krw + fill.net_cash_delta_krw < 0:
                    continue
                self.cash_krw += fill.net_cash_delta_krw

                rule = self.cfg.section_rules.get(section)
                ptp_px = (
                    round(open_px * (1.0 + rule.partial_tp_pct), 2)
                    if (rule and rule.partial_tp_pct is not None and rule.partial_tp_ratio > 0)
                    else None
                )
                tp_px = (
                    round(open_px * (1.0 + rule.take_profit_pct), 2)
                    if (rule and rule.take_profit_pct is not None)
                    else None
                )

                pos = PaperPosition(
                    ticker=ticker,
                    name=name,
                    market=market,
                    section=section,
                    signal_date=sig_date,
                    entry_date=trade_date,
                    entry_price=open_px,
                    initial_qty=fill.filled_qty,
                    qty=fill.filled_qty,
                    remaining_weight=1.0,
                    buy_fee_total_krw=fill.fee_amount_krw,
                    buy_fee_remaining_krw=fill.fee_amount_krw,
                    box_top_stop=box_top,
                    partial_tp_done=False,
                    partial_tp_price=ptp_px,
                    target_tp_price=tp_px,
                    peak_high=open_px,
                    current_price=open_px,
                    hold_days=0,
                    hold_weeks=0.0,
                    time_stop_weeks=rule.time_stop_weeks if rule else None,
                    time_stop_min_ret_pct=(
                        round(rule.time_stop_min_ret_pct * 100.0, 2)
                        if (rule and rule.time_stop_weeks is not None)
                        else None
                    ),
                    rule_id=rule.rule_id if rule else "",
                )
                self.positions[ticker] = pos
                day_entries.append(
                    {
                        "date": trade_date,
                        "section": section,
                        "section_label": SECTION_SHORT_LABELS.get(section, section),
                        "ticker": ticker,
                        "name": name,
                        "entry_price": int(round(open_px)),
                        "qty": fill.filled_qty,
                        "invested_krw": fill.gross_amount_krw + fill.fee_amount_krw,
                        "gap_pct": round(gap_pct, 2),
                        "box_top_stop": int(round(box_top)),
                        "target_price": int(round(ptp_px or tp_px or 0)),
                    }
                )

        # 2단계: 보유 종목 장중·종가 청산 규칙 평가
        for ticker in list(self.positions.keys()):
            pos = self.positions.get(ticker)
            if pos is None:
                continue
            bar = daily_bars.get(ticker)
            if not bar:
                continue

            o = float(bar["open"])
            h = float(bar["high"])
            l = float(bar["low"])
            c = float(bar["close"])
            is_wk_end = bool(bar.get("is_week_end", False))
            if np.isnan(c) or c <= 0:
                continue
            if np.isnan(o) or o <= 0:
                o = c
            if np.isnan(h) or h <= 0:
                h = max(o, c)
            if np.isnan(l) or l <= 0:
                l = min(o, c)

            pos.hold_days += 1
            pos.hold_weeks = round(pos.hold_days / 5.0, 1)
            pos.current_price = c

            rule = self.cfg.section_rules.get(pos.section)
            if rule is None:
                continue

            tp1_px = pos.partial_tp_price
            tp_full_px = pos.target_tp_price
            fixed_sl_px = (
                pos.entry_price * (1.0 + rule.stop_loss_pct)
                if rule.stop_loss_pct is not None
                else None
            )

            # 전일 고점 기준 유효 장중 손절가 (인과적, 미래참조 차단)
            active_intraday_sl: float | None = None
            if not pos.partial_tp_done:
                if rule.stop_loss_type in ("fixed_pct", "max_up_or_fixed_daily", "max_up_or_fixed_weekly"):
                    active_intraday_sl = fixed_sl_px
            else:
                cands: list[float] = []
                if rule.trailing_stop_pct is not None:
                    cands.append(pos.peak_high * (1.0 + rule.trailing_stop_pct))
                if rule.move_sl_to_breakeven:
                    cands.append(pos.entry_price)
                if cands:
                    active_intraday_sl = max(cands)

            closed_today = False

            # (2-1) 시가 갭 체결 (진입 당일 hold_days==1은 시가가 매수가이므로 제외)
            if pos.hold_days >= 2:
                if active_intraday_sl is not None and o <= active_intraday_sl * (1.0 + FP_EPS):
                    reason = "트레일링손절(시가갭)" if pos.partial_tp_done else "고정손절(시가갭)"
                    ev = self._execute_sell(pos, pos.qty, o, trade_date, "MARKET_OPEN", reason)
                    if ev:
                        day_exits.append(ev)
                    closed_today = True
                elif (
                    not pos.partial_tp_done
                    and tp1_px is not None
                    and rule.partial_tp_ratio > 0
                    and o >= tp1_px * (1.0 - FP_EPS)
                ):
                    sell_qty = max(1, int(round(pos.qty * rule.partial_tp_ratio)))
                    ev = self._execute_sell(
                        pos, sell_qty, o, trade_date, "MARKET_OPEN",
                        f"1차분할익절(+{int(round((rule.partial_tp_pct or 0)*100))}%,시가)",
                    )
                    if ev:
                        day_exits.append(ev)
                    pos.partial_tp_done = True
                    pos.peak_high = max(pos.peak_high, o)
                    if ticker not in self.positions:
                        closed_today = True
                elif tp_full_px is not None and o >= tp_full_px * (1.0 - FP_EPS):
                    ev = self._execute_sell(
                        pos, pos.qty, o, trade_date, "MARKET_OPEN",
                        f"목표익절(+{int(round((rule.take_profit_pct or 0)*100))}%,시가)",
                    )
                    if ev:
                        day_exits.append(ev)
                    closed_today = True

            # (2-2) 장중 고가/저가 체결 (동시 터치 시 보수적 손절 우선)
            if not closed_today and ticker in self.positions:
                sl_hit = active_intraday_sl is not None and l <= active_intraday_sl * (1.0 + FP_EPS)
                tp1_hit = (
                    (not pos.partial_tp_done)
                    and (tp1_px is not None)
                    and (rule.partial_tp_ratio > 0)
                    and (h >= tp1_px * (1.0 - FP_EPS))
                )
                tp_full_hit = (tp_full_px is not None) and (h >= tp_full_px * (1.0 - FP_EPS))

                if sl_hit:
                    reason = "트레일링손절" if pos.partial_tp_done else "고정손절"
                    ev = self._execute_sell(
                        pos, pos.qty, float(active_intraday_sl), trade_date, "LIMIT", reason  # type: ignore[arg-type]
                    )
                    if ev:
                        day_exits.append(ev)
                    closed_today = True
                else:
                    if tp1_hit:
                        sell_qty = max(1, int(round(pos.qty * rule.partial_tp_ratio)))
                        ev = self._execute_sell(
                            pos, sell_qty, float(tp1_px), trade_date, "LIMIT",  # type: ignore[arg-type]
                            f"1차분할익절(+{int(round((rule.partial_tp_pct or 0)*100))}%)",
                        )
                        if ev:
                            day_exits.append(ev)
                        pos.partial_tp_done = True
                        pos.peak_high = max(pos.peak_high, float(tp1_px))  # type: ignore[arg-type]
                        if ticker not in self.positions:
                            closed_today = True

                    if not closed_today and tp_full_hit and ticker in self.positions:
                        ev = self._execute_sell(
                            pos, pos.qty, float(tp_full_px), trade_date, "LIMIT",  # type: ignore[arg-type]
                            f"목표익절(+{int(round((rule.take_profit_pct or 0)*100))}%)",
                        )
                        if ev:
                            day_exits.append(ev)
                        closed_today = True

            # (2-3) 종가 기준 차트 구조 손절 (주봉/일봉 종가 UP 이탈)
            if not closed_today and ticker in self.positions:
                check_up = False
                up_reason = ""
                if not pos.partial_tp_done:
                    if rule.stop_loss_type in ("daily_up_close", "max_up_or_fixed_daily"):
                        check_up = True
                        up_reason = "일봉UP이탈손절"
                    elif is_wk_end and rule.stop_loss_type in ("weekly_up_close", "max_up_or_fixed_weekly"):
                        check_up = True
                        up_reason = "주봉UP이탈손절"
                else:
                    if rule.post_partial_up_exit == "daily_up_close":
                        check_up = True
                        up_reason = "잔여일봉UP이탈청산"
                    elif is_wk_end and rule.post_partial_up_exit == "weekly_up_close":
                        check_up = True
                        up_reason = "잔여주봉UP이탈청산"

                if check_up and c < pos.box_top_stop * (1.0 - FP_EPS):
                    ev = self._execute_sell(pos, pos.qty, c, trade_date, "MARKET_CLOSE", up_reason)
                    if ev:
                        day_exits.append(ev)
                    closed_today = True

            # (2-4) 시간 손절 (8주/12주 경과 후 수익 미달 시 종가 청산)
            if (
                not closed_today
                and ticker in self.positions
                and rule.time_stop_weeks is not None
                and pos.hold_days == rule.time_stop_weeks * 5
            ):
                cur_ret = (c / pos.entry_price) - 1.0
                if cur_ret < rule.time_stop_min_ret_pct - FP_EPS:
                    ev = self._execute_sell(
                        pos, pos.qty, c, trade_date, "MARKET_CLOSE",
                        f"시간손절({rule.time_stop_weeks}주<{int(round(rule.time_stop_min_ret_pct*100))}%)",
                    )
                    if ev:
                        day_exits.append(ev)
                    closed_today = True

            # (2-5) 최대 보유 기간(20주=100거래일) 만기 청산
            if not closed_today and ticker in self.positions and pos.hold_days >= rule.max_hold_days:
                ev = self._execute_sell(
                    pos, pos.qty, c, trade_date, "MARKET_CLOSE", "최대보유20주만기청산"
                )
                if ev:
                    day_exits.append(ev)
                closed_today = True

            # (2-6) 익일 트레일링 기준 고점 갱신
            if not closed_today and ticker in self.positions:
                if h > pos.peak_high:
                    pos.peak_high = h

        # 3단계: 장 마감 평가자산 및 MDD 갱신
        eq = self.total_equity_krw()
        if eq > self.peak_equity_krw:
            self.peak_equity_krw = eq
        dd = ((eq / self.peak_equity_krw) - 1.0) * 100.0 if self.peak_equity_krw > 0 else 0.0
        if dd < self.mdd_pct:
            self.mdd_pct = dd

        self.equity_curve.append(
            {
                "date": trade_date,
                "equity_krw": eq,
                "cash_krw": self.cash_krw,
                "positions_count": len(self.positions),
                "drawdown_pct": round(dd, 2),
            }
        )
        self.last_run_date = trade_date
        self.last_day_events = {
            "date": trade_date,
            "new_entries": day_entries,
            "gap_skipped": day_gap_skipped,
            "exits": day_exits,
        }
        return self.last_day_events

    # -------------------------------------------------------------------------
    # 영속성 저장/로드 (data/paper_positions.json & logs/paper_ledger_weekly.csv)
    # -------------------------------------------------------------------------
    def save_state(
        self,
        positions_path: Path | None = None,
        ledger_path: Path | None = None,
    ) -> tuple[Path, Path]:
        p_path = positions_path or self.cfg.positions_path
        l_path = ledger_path or self.cfg.ledger_path
        p_path.parent.mkdir(parents=True, exist_ok=True)
        l_path.parent.mkdir(parents=True, exist_ok=True)

        metrics = self.compute_ledger_metrics()
        payload = {
            "schema_version": "1.0",
            "updated_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
            "last_run_date": self.last_run_date,
            "broker_mode": self.broker.mode,
            "live_order_blocked": self.cfg.live_order_blocked,
            "account": {
                "initial_capital_krw": self.cfg.initial_capital_krw,
                "cash_krw": self.cash_krw,
                "market_value_krw": self.total_market_value_krw(),
                "total_equity_krw": self.total_equity_krw(),
                "total_return_pct": self.total_return_pct(),
                "realized_pnl_krw": self.realized_pnl_krw,
                "unrealized_pnl_krw": self.total_unrealized_pnl_krw(),
                "peak_equity_krw": self.peak_equity_krw,
                "mdd_pct": round(float(self.mdd_pct), 2),
                "open_slots": len(self.positions),
                "max_slots": self.cfg.max_concurrent_positions,
            },
            "metrics": metrics,
            "positions": [p.to_dict() for p in self.positions.values()],
            "last_day_events": self.last_day_events,
            "recent_gap_skipped": self.all_gap_skipped[-30:],
            "equity_curve": self.equity_curve[-260:],
        }
        p_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        df_led = (
            pd.DataFrame(self.ledger_rows, columns=LEDGER_COLUMNS)
            if self.ledger_rows
            else pd.DataFrame(columns=LEDGER_COLUMNS)
        )
        df_led.to_csv(l_path, index=False, encoding="utf-8-sig")
        return p_path, l_path

    def load_state(
        self,
        positions_path: Path | None = None,
        ledger_path: Path | None = None,
    ) -> bool:
        p_path = positions_path or self.cfg.positions_path
        l_path = ledger_path or self.cfg.ledger_path
        loaded = False
        if p_path.exists():
            raw = json.loads(p_path.read_text(encoding="utf-8"))
            acc = raw.get("account", {})
            self.cash_krw = int(acc.get("cash_krw", self.cfg.initial_capital_krw))
            self.realized_pnl_krw = int(acc.get("realized_pnl_krw", 0))
            self.peak_equity_krw = int(acc.get("peak_equity_krw", self.cfg.initial_capital_krw))
            self.mdd_pct = float(acc.get("mdd_pct", 0.0))
            self.last_run_date = str(raw.get("last_run_date", ""))
            self.positions = {}
            for p_dict in raw.get("positions", []):
                pos = PaperPosition.from_dict(p_dict)
                self.positions[pos.ticker] = pos
            self.last_day_events = raw.get("last_day_events", self.last_day_events)
            self.all_gap_skipped = list(raw.get("recent_gap_skipped", []))
            self.equity_curve = list(raw.get("equity_curve", []))
            loaded = True

        if l_path.exists():
            try:
                df_led = pd.read_csv(l_path, dtype={"종목코드": str}, encoding="utf-8-sig")
                if not df_led.empty:
                    df_led["종목코드"] = df_led["종목코드"].astype(str).str.zfill(6)
                    self.ledger_rows = df_led.to_dict(orient="records")
            except Exception:
                self.ledger_rows = []
        return loaded


# =============================================================================
# 4. 순백색(#FFFFFF) 가상매매 대시보드 HTML 렌더러
# =============================================================================
def _pnl_cls(val: float) -> str:
    return "up" if val > 0 else ("down" if val < 0 else "")


def render_paper_dashboard_html(
    trader: WeeklyPaperTrader,
    *,
    mode_badge: str = "100% 로컬 가상매매 (실계좌 주문 차단)",
    subtitle_note: str = "",
) -> str:
    """순백색(#FFFFFF) 고대비 가상매매 통합 대시보드 HTML 생성."""
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    eq = trader.total_equity_krw()
    ret_pct = trader.total_return_pct()
    real_pnl = trader.realized_pnl_krw
    unreal_pnl = trader.total_unrealized_pnl_krw()
    m = trader.compute_ledger_metrics()
    slots_txt = f"{len(trader.positions)} / {trader.cfg.max_concurrent_positions}"
    as_of_str = trader.last_run_date or datetime.now(KST).strftime("%Y-%m-%d")

    # 1) 현재 보유 종목 표
    pos_rows: list[str] = []
    for pos in sorted(trader.positions.values(), key=lambda x: x.entry_date):
        tp_target = pos.partial_tp_price if (not pos.partial_tp_done and pos.partial_tp_price) else pos.target_tp_price
        tp_txt = f"{int(round(tp_target)):,}원" if tp_target else "주봉UP 추세추종"
        if pos.partial_tp_done:
            part_badge = "<span class='pill-ok'>1차 익절완료 (잔여 50%)</span>"
        elif pos.partial_tp_price:
            part_badge = "<span class='pill-wait'>미도달 (목표 +15%)</span>"
        else:
            part_badge = "<span class='pill-muted'>일괄청산 규칙</span>"

        ts_txt = (
            f"{pos.hold_weeks:.1f}주 / {pos.time_stop_weeks}주"
            if pos.time_stop_weeks
            else f"{pos.hold_weeks:.1f}주 / 20주"
        )
        pos_rows.append(
            f"<tr>"
            f"<td class='bold'>{html_lib.escape(pos.name)}<div class='sub'>{html_lib.escape(pos.ticker)} · {html_lib.escape(pos.market)}</div></td>"
            f"<td class='ctr'>{html_lib.escape(SECTION_SHORT_LABELS.get(pos.section, pos.section))}</td>"
            f"<td class='num'>{int(round(pos.entry_price)):,}원<div class='sub'>{pos.qty:,}주 ({int(round(pos.remaining_weight*100))}%)</div></td>"
            f"<td class='num bold'>{int(round(pos.current_price)):,}원<div class='sub'>{pos.market_value_krw:,}원</div></td>"
            f"<td class='num bold {_pnl_cls(pos.unrealized_pnl_krw)}'>{pos.unrealized_pnl_krw:+,}원<div class='sub'>{pos.unrealized_pnl_pct:+.2f}%</div></td>"
            f"<td class='num up'>{tp_txt}</td>"
            f"<td class='num down'>{int(round(pos.box_top_stop)):,}원</td>"
            f"<td class='ctr'>{part_badge}</td>"
            f"<td class='ctr'>{ts_txt}</td>"
            f"</tr>"
        )
    if pos_rows:
        positions_html = (
            "<div class='table-wrap'><table><thead><tr>"
            "<th>종목명(코드)</th><th>섹션</th><th>진입가 / 수량</th><th>현재가 / 평가액</th>"
            "<th>평가손익(원/%)</th><th>목표 익절가</th><th>주봉 UP 손절가</th><th>분할익절 상태</th><th>경과 주수</th>"
            "</tr></thead><tbody>"
            + "".join(pos_rows)
            + "</tbody></table></div>"
        )
    else:
        positions_html = "<div class='empty-box'>현재 보유 중인 가상매매 포지션이 없습니다. (전액 현금 방어 상태)</div>"

    # 2) 최신 영업일 신규 진입 / 시가 갭 보류(GAP_SKIPPED) / 청산 내역 표
    ev = trader.last_day_events
    ev_date = ev.get("date") or as_of_str
    ev_rows: list[str] = []
    for item in ev.get("new_entries", []):
        ev_rows.append(
            f"<tr>"
            f"<td class='ctr'><span class='pill-buy'>신규진입</span></td>"
            f"<td class='bold'>{html_lib.escape(item['name'])} ({html_lib.escape(item['ticker'])})</td>"
            f"<td class='ctr'>{html_lib.escape(item['section_label'])}</td>"
            f"<td class='num'>{int(item['entry_price']):,}원 ({int(item['qty']):,}주)</td>"
            f"<td class='num'>{item['gap_pct']:+.2f}%</td>"
            f"<td>투자금 {int(item['invested_krw']):,}원 · 주봉UP 손절 {int(item['box_top_stop']):,}원</td>"
            f"</tr>"
        )
    for item in ev.get("gap_skipped", []):
        ev_rows.append(
            f"<tr class='row-skip'>"
            f"<td class='ctr'><span class='pill-skip'>GAP_SKIPPED</span></td>"
            f"<td class='bold'>{html_lib.escape(item['name'])} ({html_lib.escape(item['ticker'])})</td>"
            f"<td class='ctr'>{html_lib.escape(item['section_label'])}</td>"
            f"<td class='num'>종가 {int(item['signal_close']):,} → 시가 {int(item['open_price']):,}원</td>"
            f"<td class='num down bold'>{item['gap_pct']:+.2f}%</td>"
            f"<td>{html_lib.escape(item['reason'])}</td>"
            f"</tr>"
        )
    for item in ev.get("exits", []):
        pnl_v = int(item["원화순손익(원)"])
        ev_rows.append(
            f"<tr>"
            f"<td class='ctr'><span class='pill-sell'>청산완료</span></td>"
            f"<td class='bold'>{html_lib.escape(str(item['종목명']))} ({html_lib.escape(str(item['종목코드']))})</td>"
            f"<td class='ctr'>{html_lib.escape(str(item['섹션']))}</td>"
            f"<td class='num'>{int(item['진입가']):,} → {int(item['청산가']):,}원 ({item['청산비중']})</td>"
            f"<td class='num bold {_pnl_cls(pnl_v)}'>{float(item['순수익률(%)']):+.2f}%</td>"
            f"<td class='{_pnl_cls(pnl_v)}'>{html_lib.escape(str(item['청산사유']))} · 순손익 {pnl_v:+,}원</td>"
            f"</tr>"
        )
    if ev_rows:
        today_events_html = (
            "<div class='table-wrap'><table><thead><tr>"
            "<th>구분</th><th>종목</th><th>섹션</th><th>체결/가격</th><th>갭 / 수익률</th><th>상세 사유</th>"
            "</tr></thead><tbody>"
            + "".join(ev_rows)
            + "</tbody></table></div>"
        )
    else:
        today_events_html = (
            f"<div class='empty-box'>최신 영업일({html_lib.escape(ev_date)}) 기준 신규 진입, 시가 갭 보류, 청산 내역이 없습니다.</div>"
        )

    # 3) 누적 GAP_SKIPPED 최근 이력 (있는 경우 표시)
    gap_hist_html = ""
    if trader.all_gap_skipped:
        g_rows = []
        for g in reversed(trader.all_gap_skipped[-15:]):
            g_rows.append(
                f"<tr>"
                f"<td class='ctr'>{html_lib.escape(str(g['date']))}</td>"
                f"<td class='bold'>{html_lib.escape(str(g['name']))} ({html_lib.escape(str(g['ticker']))})</td>"
                f"<td class='ctr'>{html_lib.escape(str(g['section_label']))}</td>"
                f"<td class='num'>{int(g['signal_close']):,} → {int(g['open_price']):,}원</td>"
                f"<td class='num down bold'>{float(g['gap_pct']):+.2f}%</td>"
                f"<td>{html_lib.escape(str(g['reason']))}</td>"
                f"</tr>"
            )
        gap_hist_html = (
            "<section class='panel'>"
            f"<div class='sec-head'><h2>시가 갭 필터 보류 이력 (GAP_SKIPPED · 누적 {len(trader.all_gap_skipped)}건 중 최근 15건)</h2>"
            "<span class='sec-sub'>익영업일 시가 +3.0%↑ 추격 / -1.5%↓ 약세 자동 차단</span></div>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>보류일</th><th>종목</th><th>섹션</th><th>전일종가 → 시가</th><th>시가 갭</th><th>보류 사유</th>"
            "</tr></thead><tbody>"
            + "".join(g_rows)
            + "</tbody></table></div></section>"
        )

    # 3-B) 키움 모의투자 주문 내역 (dry-run / mock-live 실행 시 표시)
    kiwoom_orders = ev.get("kiwoom_orders", [])
    kiwoom_orders_html = ""
    if kiwoom_orders:
        ko_rows: list[str] = []
        for ko in kiwoom_orders:
            st = str(ko.get("status", ""))
            if st == "FILLED":
                st_badge = "<span class='pill-ok'>모의주문접수</span>"
            elif st == "DRY_RUN":
                st_badge = "<span class='pill-wait'>DRY-RUN 시뮬레이션</span>"
            elif st == "DUPLICATE_BLOCKED":
                st_badge = "<span class='pill-skip'>중복주문차단</span>"
            elif st == "DUPLICATE_SERVER_ORDER_SKIPPED":
                st_badge = "<span class='pill-skip'>서버중복차단</span>"
            elif st == "FOREIGN_POSITION_BLOCKED":
                st_badge = "<span class='pill-skip'>타전략격리차단</span>"
            elif st in ("POSITION_LIMIT_BLOCKED", "BUDGET_LIMIT_BLOCKED"):
                st_badge = "<span class='pill-skip'>한도초과차단</span>"
            else:
                st_badge = f"<span class='pill-muted'>{html_lib.escape(st)}</span>"
            side_txt = "매수" if str(ko.get("side", "")).upper() == "BUY" else "매도"
            side_cls = "pill-buy" if side_txt == "매수" else "pill-sell"
            ko_rows.append(
                f"<tr>"
                f"<td class='ctr'>{st_badge}</td>"
                f"<td class='ctr'><span class='{side_cls}'>{side_txt}</span></td>"
                f"<td class='bold'>{html_lib.escape(str(ko.get('name', '')))} ({html_lib.escape(str(ko.get('ticker', '')))})</td>"
                f"<td class='ctr'>{html_lib.escape(str(ko.get('action_type', '')))}</td>"
                f"<td class='num'>{int(ko.get('requested_qty', 0)):,}주</td>"
                f"<td class='num'>{int(round(float(ko.get('price', 0)))):,}원</td>"
                f"<td class='ctr'>{html_lib.escape(str(ko.get('broker_order_no') or ko.get('order_id', '')))}</td>"
                f"<td>{html_lib.escape(str(ko.get('message', '')))}</td>"
                f"</tr>"
            )
        kiwoom_orders_html = (
            "<section class='panel'>"
            f"<div class='sec-head'><h2>키움 모의투자 주문 로그 ({len(kiwoom_orders)}건 · 서버 {ALLOWED_MOCK_BASE_URL})</h2>"
            "<span class='sec-sub'>실전 서버(api.kiwoom.com) 원천 차단 · 일별 멱등성 중복 주문 방지 적용</span></div>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>상태</th><th>구분</th><th>종목</th><th>유형</th><th>주문수량</th><th>기준가격</th><th>주문번호</th><th>상세 메시지</th>"
            "</tr></thead><tbody>"
            + "".join(ko_rows)
            + "</tbody></table></div></section>"
        )

    iso_info = ev.get("isolation", {}) if isinstance(ev, dict) else {}
    pos_file_label = (
        f"전용 격리 장부: logs/weekly_master_positions.json"
        if str(trader.broker.mode).startswith("kiwoom_mock")
        else "상태 파일: data/paper_positions.json"
    )
    if iso_info and int(iso_info.get("foreign_holdings_count", 0) or 0) > 0:
        f_cnt = int(iso_info["foreign_holdings_count"])
        pos_file_label += f" · 타 전략 보유 {f_cnt}종목 격리 보호(매도 제외)"

    # 4) 누적 청산 원장 최근 내역 표
    led_recent = list(reversed(trader.ledger_rows[-30:]))
    if led_recent:
        l_rows = []
        for r in led_recent:
            pnl_v = int(r["원화순손익(원)"])
            ret_v = float(r["순수익률(%)"])
            l_rows.append(
                f"<tr>"
                f"<td class='ctr'>{html_lib.escape(str(r['진입일']))}</td>"
                f"<td class='ctr'>{html_lib.escape(str(r['청산일']))}</td>"
                f"<td class='ctr'>{html_lib.escape(str(r['섹션']))}</td>"
                f"<td class='bold'>{html_lib.escape(str(r['종목명']))}<div class='sub'>{html_lib.escape(str(r['종목코드']))}</div></td>"
                f"<td class='num'>{int(r['진입가']):,}원</td>"
                f"<td class='num'>{int(r['청산가']):,}원</td>"
                f"<td class='ctr'>{int(r['청산수량']):,}주 ({html_lib.escape(str(r['청산비중']))})</td>"
                f"<td class='ctr'>{html_lib.escape(str(r['청산사유']))}</td>"
                f"<td class='num bold {_pnl_cls(ret_v)}'>{ret_v:+.2f}%</td>"
                f"<td class='num bold {_pnl_cls(pnl_v)}'>{pnl_v:+,}원</td>"
                f"<td class='num'>{int(r['누적가상자산(원)']):,}원</td>"
                f"</tr>"
            )
        ledger_html = (
            "<div class='table-wrap'><table><thead><tr>"
            "<th>진입일</th><th>청산일</th><th>섹션</th><th>종목</th><th>진입가</th><th>청산가</th>"
            "<th>청산수량(비중)</th><th>청산사유</th><th>순수익률</th><th>원화순손익</th><th>누적가상자산</th>"
            "</tr></thead><tbody>"
            + "".join(l_rows)
            + "</tbody></table></div>"
        )
    else:
        ledger_html = "<div class='empty-box'>아직 청산 완료된 거래 원장(logs/paper_ledger_weekly.csv) 내역이 없습니다.</div>"

    # 적용 매매 규칙 요약
    rules_summary_rows = []
    for sec in SECTION_ORDER:
        rule = trader.cfg.section_rules.get(sec)
        if not rule:
            continue
        rules_summary_rows.append(
            f"<tr><td class='bold'>{html_lib.escape(SECTION_LABELS[sec])}</td>"
            f"<td>{html_lib.escape(rule.label)}</td>"
            f"<td class='ctr'>{html_lib.escape(rule.rule_id)}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>주봉 박스상단 가상매매(모의매매) 대시보드 ({as_of_str})</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --border: #E2E8F0;
    --text: #111827;
    --muted: #475569;
    --up: #DC2626;
    --down: #2563EB;
    --ok: #059669;
    --warn: #D97706;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: #FFFFFF; color: var(--text);
    font-family: "Malgun Gothic", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1460px; margin: 0 auto; background: #FFFFFF; }}
  header {{
    border-bottom: 2px solid #111827; padding-bottom: 12px; margin-bottom: 16px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 10px;
  }}
  h1 {{ margin: 0; font-size: 1.5rem; color: #111827; }}
  h2 {{ margin: 0; font-size: 1.08rem; color: #111827; }}
  .meta {{ font-size: 0.83rem; color: var(--muted); margin-top: 4px; }}
  .mode-pill {{
    font-size: 0.78rem; font-weight: 700; padding: 5px 11px; border-radius: 999px;
    background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0;
  }}

  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #FFFFFF; border: 1px solid var(--border); border-top: 3px solid #1D4ED8; border-radius: 8px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 0.78rem; color: var(--muted); }}
  .kpi-val {{ font-size: 1.32rem; font-weight: 800; margin-top: 3px; }}
  .kpi-sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 3px; }}

  .panel {{ background: #FFFFFF; border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }}
  .sec-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    padding-bottom: 9px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
  }}
  .sec-sub {{ font-size: 0.81rem; color: var(--muted); font-weight: 600; }}

  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; min-width: 780px; background: #FFFFFF; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ background: #F8FAFC; color: #334155; font-weight: 700; text-align: center; border-top: 1px solid #CBD5E1; }}
  tr:hover td {{ background: #F8FAFC; }}
  tr.row-skip td {{ background: #FFFBEB; }}

  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .ctr {{ text-align: center; }}
  .bold {{ font-weight: 700; }}
  .sub {{ font-size: 0.73rem; color: var(--muted); font-weight: 400; margin-top: 2px; }}
  .up {{ color: var(--up); }}
  .down {{ color: var(--down); }}

  .pill-ok {{ background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; padding: 2px 7px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill-wait {{ background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; padding: 2px 7px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill-muted {{ background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; padding: 2px 7px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill-buy {{ background: #FEE2E2; color: #B91C1C; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill-sell {{ background: #DBEAFE; color: #1D4ED8; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .pill-skip {{ background: #FEF3C7; color: #B45309; border: 1px solid #FDE68A; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; }}
  .empty-box {{ padding: 20px; text-align: center; color: var(--muted); background: #F8FAFC; border-radius: 8px; font-size: 0.85rem; }}
  footer {{ text-align: center; font-size: 0.78rem; color: var(--muted); margin-top: 18px; padding-top: 10px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>주봉 박스상단 가상매매(모의매매) 대시보드</h1>
      <div class="meta">
        기준 영업일: {html_lib.escape(as_of_str)} · 생성 시각: {now_str} · 브로커: {html_lib.escape(trader.broker.mode)} ·
        원금 {trader.cfg.initial_capital_krw:,}원 (종목당 {trader.cfg.position_weight_pct:.0f}%, 최대 {trader.cfg.max_concurrent_positions}슬롯, 왕복비용 {trader.cfg.round_trip_cost_pct:.2f}%)
        {(' · ' + html_lib.escape(subtitle_note)) if subtitle_note else ''}
      </div>
    </div>
    <span class="mode-pill">{html_lib.escape(mode_badge)}</span>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">총 가상 자산 (원)</div>
      <div class="kpi-val">{eq:,}원</div>
      <div class="kpi-sub">초기 원금 {trader.cfg.initial_capital_krw:,}원</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">누적 수익률 (%)</div>
      <div class="kpi-val {_pnl_cls(ret_pct)}">{ret_pct:+.2f}%</div>
      <div class="kpi-sub">총 순손익 {eq - trader.cfg.initial_capital_krw:+,}원</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">실현 / 평가 손익 (원)</div>
      <div class="kpi-val {_pnl_cls(real_pnl + unreal_pnl)}">{real_pnl:+,}원</div>
      <div class="kpi-sub">평가손익 {unreal_pnl:+,}원 (보유 {len(trader.positions)}종목)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">승률 · PF · MDD</div>
      <div class="kpi-val">{m['win_rate_pct']:.1f}% · PF {m['profit_factor']:.2f}</div>
      <div class="kpi-sub">최대낙폭(MDD) <strong class="down">{m['mdd_pct']:.2f}%</strong> · 청산 {m['closed_events']}건</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">가용 현금 / 보유 슬롯</div>
      <div class="kpi-val">{trader.cash_krw:,}원</div>
      <div class="kpi-sub">보유 슬롯 <strong>{slots_txt}</strong> · 시가 갭 필터 (+{trader.cfg.max_gap_up_pct:.1f}% / {trader.cfg.max_gap_down_pct:.1f}%)</div>
    </div>
  </div>

  <section class="panel">
    <div class="sec-head">
      <h2>1. 현재 보유 종목 ({len(trader.positions)} / {trader.cfg.max_concurrent_positions} 슬롯)</h2>
      <span class="sec-sub">{html_lib.escape(pos_file_label)}</span>
    </div>
    {positions_html}
  </section>

  <section class="panel">
    <div class="sec-head">
      <h2>2. 최신 영업일 ({html_lib.escape(ev_date)}) 신규 진입 / 시가 갭 보류(GAP_SKIPPED) / 청산 내역</h2>
      <span class="sec-sub">신규 {len(ev.get('new_entries', []))}건 · 갭보류 {len(ev.get('gap_skipped', []))}건 · 청산 {len(ev.get('exits', []))}건</span>
    </div>
    {today_events_html}
  </section>

  {gap_hist_html}

  {kiwoom_orders_html}

  <section class="panel">
    <div class="sec-head">
      <h2>3. 누적 청산 원장 최근 내역 (총 {len(trader.ledger_rows)}건)</h2>
      <span class="sec-sub">원장 파일: logs/paper_ledger_weekly.csv</span>
    </div>
    {ledger_html}
  </section>

  <section class="panel">
    <div class="sec-head">
      <h2>4. 적용 중인 최적 매매 규칙 (config/optimal_trading_rules.json 자동 로드)</h2>
      <span class="sec-sub">시가 갭 +{trader.cfg.max_gap_up_pct:.1f}%↑ / {trader.cfg.max_gap_down_pct:.1f}%↓ 자동 보류 · 중복 종목 진입 금지</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>섹션</th><th>적용 청산 규칙</th><th>규칙 ID</th></tr></thead>
        <tbody>{''.join(rules_summary_rows)}</tbody>
      </table>
    </div>
  </section>

  <footer>weekly_box_master 가상매매 엔진 · broker_adapter.py (PaperBrokerAdapter 활성 / KiwoomApiAdapter Dry-run 분리)</footer>
</div>
</body>
</html>
"""


# =============================================================================
# 5. 실데이터 리플레이 테스트 & 일일 실행 오케스트레이터
# =============================================================================
def _build_date_bar_index(
    daily_arr_map: dict[str, dict[str, Any]],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """지정 기간의 거래일별 {ticker: {open, high, low, close, is_week_end}} 인덱스 구축."""
    bars_by_date: dict[str, dict[str, dict[str, Any]]] = {}
    s_i8 = pd.Timestamp(start_date).value
    e_i8 = pd.Timestamp(end_date).value

    for ticker, darr in daily_arr_map.items():
        dates_i8 = darr["dates_i8"]
        lo = int(np.searchsorted(dates_i8, s_i8, side="left"))
        hi = int(np.searchsorted(dates_i8, e_i8, side="right"))
        if lo >= hi:
            continue
        dates = darr["dates"]
        o_arr = darr["open"]
        h_arr = darr["high"]
        l_arr = darr["low"]
        c_arr = darr["close"]
        w_arr = darr["is_week_end"]
        for i in range(lo, hi):
            d_str = pd.Timestamp(dates[i]).strftime("%Y-%m-%d")
            day_map = bars_by_date.get(d_str)
            if day_map is None:
                day_map = {}
                bars_by_date[d_str] = day_map
            day_map[ticker] = {
                "open": float(o_arr[i]),
                "high": float(h_arr[i]),
                "low": float(l_arr[i]),
                "close": float(c_arr[i]),
                "is_week_end": bool(w_arr[i]),
            }

    all_dates = sorted(bars_by_date.keys())
    return all_dates, bars_by_date


def _group_signals_by_entry_date(signals_df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """포착 신호 DataFrame을 익영업일 진입일(entry_date) 기준으로 그룹화."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for _, r in signals_df.iterrows():
        ed = pd.Timestamp(r["entry_date"]).strftime("%Y-%m-%d")
        score = (
            float(r["pullback_score"])
            if ("pullback_score" in r.index and pd.notna(r["pullback_score"]))
            else (float(r["chart85"]) if ("chart85" in r.index and pd.notna(r["chart85"])) else 0.0)
        )
        grouped.setdefault(ed, []).append(
            {
                "section": str(r["section"]),
                "ticker": str(r["ticker"]).zfill(6),
                "name": str(r["name"]),
                "market": str(r["market"]),
                "signal_date": pd.Timestamp(r["signal_date"]).strftime("%Y-%m-%d"),
                "signal_close": float(r["signal_close"]),
                "box_top": float(r["box_top"]),
                "score": score,
            }
        )
    return grouped


def run_replay_test(
    *,
    months: int = 6,
    replay_from: str | None = None,
    rules_json_path: Path = OPTIMAL_RULES_JSON_PATH,
    cache_dir: Path = DATA_CACHE_DIR,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    config: MasterConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """
    임시 경로에서 실제 원장(data/paper_positions.json, logs/paper_ledger_weekly.csv) 오염 없이
    최근 N개월 실데이터 가상매매 리플레이 시뮬레이션을 실행한다.
    """
    t0 = time.perf_counter()
    pt_cfg = load_paper_trading_config(rules_json_path)
    signals_df, daily_arr_map, meta = extract_all_historical_signals(
        config=config,
        cache_dir=cache_dir,
        max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers))),
    )

    daily_max_ts = pd.Timestamp(meta["daily_max_date"])
    sig_max_ts = pd.Timestamp(meta["signal_max_date"]) if meta["signal_max_date"] else daily_max_ts

    if replay_from:
        start_ts = pd.Timestamp(replay_from)
        window_note = f"사용자 지정 구간 ({start_ts.strftime('%Y-%m-%d')} ~ {daily_max_ts.strftime('%Y-%m-%d')})"
    else:
        # 최신 6개월 활성 신호 구간(signal_max_date - 6개월)부터 캐시 최신일까지 추적
        # (2026년 하반기 약세장 방어 구간까지 온전히 검증)
        cal_6m_start = daily_max_ts - timedelta(days=30 * int(months))
        cal_6m_signals = signals_df[signals_df["signal_date"] >= cal_6m_start]
        if len(cal_6m_signals) >= 5:
            start_ts = cal_6m_start
            window_note = f"최근 {months}개월 ({start_ts.strftime('%Y-%m-%d')} ~ {daily_max_ts.strftime('%Y-%m-%d')})"
        else:
            start_ts = sig_max_ts - timedelta(days=30 * int(months))
            window_note = (
                f"최근 {months}개월 활성 신호 구간({start_ts.strftime('%Y-%m-%d')}~{sig_max_ts.strftime('%Y-%m-%d')}) "
                f"+ 하반기 약세장 방어(~{daily_max_ts.strftime('%Y-%m-%d')})"
            )

    sub_sigs = signals_df[signals_df["entry_date"] >= start_ts].copy()
    sig_by_entry = _group_signals_by_entry_date(sub_sigs)
    all_dates, bars_by_date = _build_date_bar_index(daily_arr_map, start_ts, daily_max_ts)

    trader = WeeklyPaperTrader(pt_cfg)
    total_new_entries = 0
    for d_str in all_dates:
        ev = trader.process_trading_day(
            trade_date=d_str,
            daily_bars=bars_by_date[d_str],
            pending_signals=sig_by_entry.get(d_str),
        )
        total_new_entries += len(ev["new_entries"])

    # 임시 디렉토리에만 저장/검증 -> 실제 운영 원장 무오염 보장
    with tempfile.TemporaryDirectory(prefix="weekly_paper_replay_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        tmp_pos = tmp_root / "paper_positions.json"
        tmp_led = tmp_root / "paper_ledger_weekly.csv"
        tmp_html = tmp_root / "replay_report.html"
        trader.save_state(positions_path=tmp_pos, ledger_path=tmp_led)
        html_str = render_paper_dashboard_html(
            trader,
            mode_badge="리플레이 테스트 (임시 경로 · 실제 원장 무오염)",
            subtitle_note=window_note,
        )
        tmp_html.write_text(html_str, encoding="utf-8")
        assert tmp_pos.exists() and tmp_led.exists() and tmp_html.exists()

    m = trader.compute_ledger_metrics()
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "window_note": window_note,
        "start_date": start_ts.strftime("%Y-%m-%d"),
        "end_date": daily_max_ts.strftime("%Y-%m-%d"),
        "signal_max_date": sig_max_ts.strftime("%Y-%m-%d"),
        "candidate_signals": len(sub_sigs),
        "executed_entries": total_new_entries,
        "gap_skipped_count": len(trader.all_gap_skipped),
        "closed_events": m["closed_events"],
        "open_positions_end": len(trader.positions),
        "win_rate_pct": m["win_rate_pct"],
        "profit_factor": m["profit_factor"],
        "initial_capital_krw": pt_cfg.initial_capital_krw,
        "final_equity_krw": trader.total_equity_krw(),
        "total_return_pct": trader.total_return_pct(),
        "realized_pnl_krw": trader.realized_pnl_krw,
        "unrealized_pnl_krw": trader.total_unrealized_pnl_krw(),
        "mdd_pct": m["mdd_pct"],
        "elapsed_sec": elapsed,
    }


def _get_daily_cache_max_date(
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
) -> pd.Timestamp | None:
    """Parquet 푸터 메타데이터만으로 일봉 캐시 최신 영업일을 초저메모리(<0.05s)로 조회."""
    fname = f"daily_signaled_{config.cache_start}_{config.cache_end}.parquet"
    p = cache_dir / fname
    if not p.exists():
        return None
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(p)
        idx = pf.schema_arrow.get_field_index("date")
        max_dt = None
        if idx >= 0:
            for rg_i in range(pf.num_row_groups):
                cm = pf.metadata.row_group(rg_i).column(idx)
                if cm.is_stats_set and cm.statistics.has_min_max:
                    rg_max = pd.Timestamp(cm.statistics.max)
                    if max_dt is None or rg_max > max_dt:
                        max_dt = rg_max
            if max_dt is None:
                tbl = pf.read(columns=["date"], use_threads=False)
                val = pc.max(tbl["date"]).as_py()
                if val is not None:
                    max_dt = pd.Timestamp(val)
        return max_dt
    except Exception:
        return None


def run_daily_paper_session(
    *,
    reset_clean: bool = False,
    rules_json_path: Path = OPTIMAL_RULES_JSON_PATH,
    cache_dir: Path = DATA_CACHE_DIR,
    positions_path: Path | None = None,
    ledger_path: Path | None = None,
    report_path: Path | None = None,
    open_browser: bool = False,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    config: MasterConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """
    운영 가상매매 일일 갱신(또는 깨끗한 초기화) 및 순백색 리포트 생성.
    - reset_clean=True: 최신 영업일 기준으로 3,000만 원 현금 100%, 0포지션, 빈 원장으로 깨끗하게 초기화
    - reset_clean=False: 기존 포지션/원장 로드 후 last_run_date 이후 신규 영업일만 순차 반영 (중복실행 멱등성·초고속 패스)
    """
    t0 = time.perf_counter()
    pt_cfg = load_paper_trading_config(rules_json_path)
    p_path = positions_path or pt_cfg.positions_path
    l_path = ledger_path or pt_cfg.ledger_path
    r_path = report_path or pt_cfg.report_path

    fast_max_dt = _get_daily_cache_max_date(config=config, cache_dir=cache_dir)
    trader = WeeklyPaperTrader(pt_cfg)

    if reset_clean or not p_path.exists():
        if fast_max_dt is not None:
            latest_dt = fast_max_dt
        else:
            _, _, meta = extract_all_historical_signals(
                config=config,
                cache_dir=cache_dir,
                max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers))),
            )
            latest_dt = pd.Timestamp(meta["daily_max_date"])
        latest_str = latest_dt.strftime("%Y-%m-%d")
        trader.last_run_date = latest_str
        trader.equity_curve = [
            {
                "date": latest_str,
                "equity_krw": pt_cfg.initial_capital_krw,
                "cash_krw": pt_cfg.initial_capital_krw,
                "positions_count": 0,
                "drawdown_pct": 0.0,
            }
        ]
        trader.last_day_events = {
            "date": latest_str,
            "new_entries": [],
            "gap_skipped": [],
            "exits": [],
        }
    else:
        trader.load_state(positions_path=p_path, ledger_path=l_path)
        last_str = trader.last_run_date
        if fast_max_dt is not None and last_str and last_str >= fast_max_dt.strftime("%Y-%m-%d"):
            latest_str = fast_max_dt.strftime("%Y-%m-%d")
        else:
            signals_df, daily_arr_map, meta = extract_all_historical_signals(
                config=config,
                cache_dir=cache_dir,
                max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers))),
            )
            latest_dt = pd.Timestamp(meta["daily_max_date"])
            latest_str = latest_dt.strftime("%Y-%m-%d")
            if last_str and last_str < latest_str:
                start_next = pd.Timestamp(last_str) + timedelta(days=1)
                sub_sigs = signals_df[signals_df["entry_date"] >= start_next].copy()
                sig_by_entry = _group_signals_by_entry_date(sub_sigs)
                all_dates, bars_by_date = _build_date_bar_index(daily_arr_map, start_next, latest_dt)
                for d_str in all_dates:
                    trader.process_trading_day(
                        trade_date=d_str,
                        daily_bars=bars_by_date[d_str],
                        pending_signals=sig_by_entry.get(d_str),
                    )
            elif not last_str:
                trader.last_run_date = latest_str

    saved_pos, saved_led = trader.save_state(positions_path=p_path, ledger_path=l_path)
    r_path.parent.mkdir(parents=True, exist_ok=True)
    subtitle = (
        f"최신 영업일({latest_str}) 기준 초기화 완료"
        if reset_clean
        else f"로컬 캐시 최신일({latest_str}) 자동 동기화"
    )
    html_str = render_paper_dashboard_html(trader, subtitle_note=subtitle)
    r_path.write_text(html_str, encoding="utf-8")

    if open_browser:
        try:
            webbrowser.open(r_path.resolve().as_uri())
        except Exception:
            pass

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "as_of_date": trader.last_run_date,
        "total_equity_krw": trader.total_equity_krw(),
        "cash_krw": trader.cash_krw,
        "open_positions": len(trader.positions),
        "closed_events": len(trader.ledger_rows),
        "positions_path": saved_pos,
        "ledger_path": saved_led,
        "report_path": r_path,
        "elapsed_sec": elapsed,
    }


# =============================================================================
# 6. B안 자동매매 스케줄 로직 (금요일 15:15 실시간 봉 결합 매수/손절 + 평일 15:15 익절 감시)
# =============================================================================
def is_last_business_day_of_week(
    now_kst: datetime,
    holidays: set[str] | None = None,
) -> bool:
    """매주 금요일 또는 해당 주 마지막 영업일(금요일 공휴일 시 목요일 등) 여부 판정."""
    wd = now_kst.weekday()
    if wd >= 5:
        return False
    hol = holidays or set()
    today_str = now_kst.strftime("%Y-%m-%d")
    if today_str in hol:
        return False
    if wd == 4:
        return True
    # 오늘 이후 같은 주의 금요일까지 남은 평일이 모두 공휴일이면 오늘이 주 마지막 영업일
    for offset in range(1, 5 - wd):
        cand = (now_kst + timedelta(days=offset)).strftime("%Y-%m-%d")
        if cand not in hol:
            return False
    return True


def is_after_decision_time(now_kst: datetime, cutoff: tuple[int, int] = (15, 15)) -> bool:
    """지정 시각(기본 15:15 KST) 이후 여부 판정."""
    return (now_kst.hour, now_kst.minute) >= cutoff


def wait_until_kst_time(
    target_hhmm: tuple[int, int] = (15, 15),
    *,
    max_wait_minutes: int = 30,
    now_fn: Any | None = None,
    sleep_fn: Any | None = None,
    poll_interval_sec: float = 5.0,
) -> dict[str, Any]:
    """
    GitHub Actions 등 스케줄러가 평일 15:05경 미리 기동됐을 때 KST 15:15 정각까지 안전하게 대기한다.
      - 이미 목표 시각 이후이거나 주말이면 즉시 반환 (대기 0초).
      - 남은 대기 시간이 max_wait_minutes(기본 30분)를 초과하면 무한 대기 방지를 위해 즉시 반환.
    """
    get_now = now_fn or (lambda: datetime.now(KST))
    do_sleep = sleep_fn or time.sleep

    start_dt = get_now()
    if start_dt.weekday() >= 5:
        return {"waited": False, "waited_sec": 0.0, "reason": "주말(즉시 진행)", "now_kst": start_dt.isoformat()}

    target_dt = start_dt.replace(hour=target_hhmm[0], minute=target_hhmm[1], second=0, microsecond=0)
    remaining = (target_dt - start_dt).total_seconds()
    if remaining <= 0:
        return {"waited": False, "waited_sec": 0.0, "reason": "이미 15:15 이후(즉시 진행)", "now_kst": start_dt.isoformat()}

    if remaining > max_wait_minutes * 60:
        return {
            "waited": False,
            "waited_sec": 0.0,
            "reason": f"목표 시각까지 {remaining / 60.0:.1f}분 남음(최대 대기 {max_wait_minutes}분 초과로 즉시 진행)",
            "now_kst": start_dt.isoformat(),
        }

    print(
        f"[대기] 현재 {start_dt.strftime('%H:%M:%S KST')} -> "
        f"{target_hhmm[0]:02d}:{target_hhmm[1]:02d}:00 KST까지 약 {int(round(remaining))}초 대기합니다...",
        flush=True,
    )
    total_slept = 0.0
    step = max(0.1, float(poll_interval_sec))
    while True:
        cur = get_now()
        rem = (target_dt - cur).total_seconds()
        if rem <= 0:
            break
        chunk = min(step, rem)
        do_sleep(chunk)
        total_slept += chunk
        if total_slept >= max_wait_minutes * 60:
            break

    end_dt = get_now()
    return {
        "waited": True,
        "waited_sec": round(total_slept, 2),
        "reason": f"{target_hhmm[0]:02d}:{target_hhmm[1]:02d} KST 도달 완료",
        "now_kst": end_dt.isoformat(),
    }


def compute_elapsed_weeks(
    entry_date_str: str,
    trade_date_str: str,
    hold_days: int = 0,
) -> float:
    """진입일 대비 보유 경과 주수 산출 (달력일/7과 거래일/5 중 큰 값 사용)."""
    cal_weeks = 0.0
    try:
        if entry_date_str and trade_date_str:
            delta_days = (pd.Timestamp(trade_date_str) - pd.Timestamp(entry_date_str)).days
            cal_weeks = max(0.0, delta_days / 7.0)
    except Exception:
        cal_weeks = 0.0
    td_weeks = max(0.0, float(hold_days) / 5.0)
    return round(max(cal_weeks, td_weeks), 2)


def combine_daily_cache_with_realtime_bar(
    daily_df: pd.DataFrame | None,
    live_quote: dict[str, Any] | None,
    trade_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """
    로컬 일봉 캐시 DataFrame에 당일 15:15 키움 실시간 OHLCV를 인메모리 임시 결합한다.
    - 디스크 data_cache는 절대 수정/재수집하지 않는다.
    - Volume=0 / O=H=L=C 가짜 봉 / 거래정지 / 장전(PREOPEN) / 주말 봉은 원천 차단한다.
    """
    cols = ["open", "high", "low", "close", "volume", "trade_value"]
    base = (
        daily_df.copy()
        if (daily_df is not None and not daily_df.empty)
        else pd.DataFrame(columns=cols)
    )
    if not base.empty:
        base.index = pd.to_datetime(base.index)
        base = base.sort_index()

    if live_quote is None or live_quote.get("is_halted", False):
        return base

    mkt_status = str(live_quote.get("market_status", "")).upper()
    if mkt_status == "PREOPEN":
        return base

    trade_ts = pd.Timestamp(trade_date).normalize()
    if trade_ts.weekday() >= 5:
        return base

    o = float(live_quote.get("open", np.nan))
    h = float(live_quote.get("high", np.nan))
    l = float(live_quote.get("low", np.nan))
    c = float(live_quote.get("close", np.nan))
    v = float(live_quote.get("volume", np.nan))

    if any(np.isnan(x) for x in (o, c, v)) or o <= 0 or c <= 0 or v <= 0:
        return base

    h_val = max(h, o, c) if (not np.isnan(h) and h > 0) else max(o, c)
    l_val = min(l, o, c) if (not np.isnan(l) and l > 0) else min(o, c)
    tv = float(live_quote.get("trade_value", np.nan))
    if np.isnan(tv) or tv <= 0:
        tv = c * v

    new_row = pd.DataFrame(
        [
            {
                "open": o,
                "high": h_val,
                "low": l_val,
                "close": c,
                "volume": v,
                "trade_value": tv,
            }
        ],
        index=pd.DatetimeIndex([trade_ts], name="Date"),
    )
    if base.empty:
        return new_row

    for col in cols:
        if col not in base.columns:
            base[col] = np.nan
    base = base[base.index != trade_ts]
    merged = pd.concat([base, new_row]).sort_index()
    return merged


def build_friday_realtime_weekly_df(
    hist_weekly_df: pd.DataFrame | None,
    recent_daily_df: pd.DataFrame | None,
    live_quote: dict[str, Any] | None,
    trade_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """
    로컬 확정 주봉(직전 금요일까지) + 이번 주 일봉 + 금요일 15:15 키움 실시간 봉을 인메모리 결합해
    이번 주 주봉이 실시간 완성된 (weekly_df, combined_daily_df)를 반환한다.
    """
    from data_loader import resample_to_weekly

    trade_ts = pd.Timestamp(trade_date).normalize()
    this_week_monday = trade_ts - timedelta(days=trade_ts.weekday())
    this_week_friday = this_week_monday + timedelta(days=4)
    last_completed_friday = this_week_friday - timedelta(days=7)

    combined_daily = combine_daily_cache_with_realtime_bar(recent_daily_df, live_quote, trade_ts)
    if combined_daily.empty:
        return (hist_weekly_df.sort_index().copy() if hist_weekly_df is not None else None), combined_daily

    week_daily = combined_daily[
        (combined_daily.index >= this_week_monday) & (combined_daily.index <= this_week_friday)
    ]
    if week_daily.empty:
        return (hist_weekly_df.sort_index().copy() if hist_weekly_df is not None else None), combined_daily

    prov_weekly = resample_to_weekly(week_daily)
    if prov_weekly.empty:
        return (hist_weekly_df.sort_index().copy() if hist_weekly_df is not None else None), combined_daily

    if this_week_friday in prov_weekly.index:
        this_week_bar = prov_weekly.loc[[this_week_friday]].copy()
    else:
        this_week_bar = prov_weekly.iloc[[-1]].copy()

    if hist_weekly_df is None or hist_weekly_df.empty:
        return this_week_bar, combined_daily

    hist_clean = hist_weekly_df.copy()
    hist_clean.index = pd.to_datetime(hist_clean.index)
    hist_clean = hist_clean[hist_clean.index <= last_completed_friday].sort_index()
    combined_weekly = pd.concat([hist_clean, this_week_bar])
    combined_weekly = combined_weekly[~combined_weekly.index.duplicated(keep="last")].sort_index()
    return combined_weekly, combined_daily


def _fill_to_event_dict(fill: OrderFill, *, price: float, reason: str, section: str) -> dict[str, Any]:
    return {
        "order_id": fill.order_id,
        "broker_order_no": fill.broker_order_no,
        "ticker": fill.ticker,
        "name": fill.name,
        "side": fill.side,
        "action_type": fill.action_type,
        "requested_qty": int(fill.requested_qty),
        "filled_qty": int(fill.filled_qty),
        "price": float(price),
        "gross_amount_krw": int(fill.gross_amount_krw),
        "fee_amount_krw": int(fill.fee_amount_krw),
        "status": fill.status,
        "reason": reason,
        "section": section,
        "message": fill.message,
        "timestamp_kst": fill.timestamp_kst,
    }


def sync_trader_with_mock_account(
    trader: WeeklyPaperTrader,
    broker: KiwoomApiAdapter,
    *,
    trade_date: str,
) -> dict[str, Any]:
    """
    키움 모의투자 계좌의 실시간 예수금·보유 종목 잔고를 조회하되,
    전용 격리 장부(logs/weekly_master_positions.json)에 등록된 weekly_box_master 종목만
    동기화한다.

    타 전략(daily_rebound_3m_scanner 등) 격리 보장:
      - 계좌(kt00018)에 존재하더라도 weekly_master_positions.json에 미등록된 종목은
        절대 trader.positions에 편입하지 않는다 (매도 대상 원천 제외).
      - 동일 종목을 타 전략과 함께 보유해도 weekly_master_positions.json 수량을 초과해
        부풀리지 않으며, 전략 배정 총액(1,500만 원) 한도 내에서 가용 예산을 산출한다.
    """
    balance = broker.get_account_balance()
    account_cash_krw = int(balance["cash_krw"])
    live_holdings = {str(h["ticker"]).zfill(6): h for h in balance.get("holdings", [])}

    prev_positions = dict(trader.positions)
    recon = broker.position_ledger.reconcile_with_account_holdings(live_holdings)
    active_ledger = recon["active_positions"]

    synced_positions: dict[str, PaperPosition] = {}
    for ticker, rec in active_ledger.items():
        owned_qty = int(rec.get("qty", 0))
        if owned_qty <= 0:
            continue

        prev = prev_positions.get(ticker)
        live_h = live_holdings.get(ticker, {})
        sec = str(rec.get("section") or (prev.section if prev else STRATEGY_SECTION1) or STRATEGY_SECTION1)
        rule = trader.cfg.section_rules.get(sec) or trader.cfg.section_rules.get(STRATEGY_SECTION1)

        avg_px = float(rec.get("avg_entry_price") or 0.0)
        if avg_px <= 0 and prev is not None and prev.entry_price > 0:
            avg_px = float(prev.entry_price)
        if avg_px <= 0:
            avg_px = float(live_h.get("avg_price") or live_h.get("current_price") or 0.0)

        cur_px = float(live_h.get("current_price") or rec.get("current_price") or avg_px)
        if cur_px <= 0:
            cur_px = avg_px

        entry_date = str(rec.get("entry_date") or (prev.entry_date if prev else trade_date) or trade_date)
        signal_date = str(rec.get("signal_date") or (prev.signal_date if prev else entry_date) or entry_date)
        init_qty = max(
            int(rec.get("initial_qty", owned_qty) or owned_qty),
            int(prev.initial_qty) if prev is not None else owned_qty,
            owned_qty,
        )
        buy_fee_total = int(
            rec.get(
                "buy_fee_total_krw",
                prev.buy_fee_total_krw
                if prev is not None
                else int(round(init_qty * avg_px * (trader.cfg.buy_cost_pct / 100.0))),
            )
            or 0
        )
        buy_fee_rem = int(
            rec.get(
                "buy_fee_remaining_krw",
                prev.buy_fee_remaining_krw
                if prev is not None
                else int(round(owned_qty * avg_px * (trader.cfg.buy_cost_pct / 100.0))),
            )
            or 0
        )
        box_top_stop = float(
            rec.get("box_top_stop")
            or (prev.box_top_stop if prev is not None else 0.0)
            or round(avg_px * 0.85, 2)
        )
        partial_done = bool(
            rec.get("partial_tp_done", prev.partial_tp_done if prev is not None else False)
        )
        ptp_px = rec.get("partial_tp_price")
        if ptp_px is None and prev is not None:
            ptp_px = prev.partial_tp_price
        if ptp_px is None and rule and rule.partial_tp_pct is not None and rule.partial_tp_ratio > 0:
            ptp_px = round(avg_px * (1.0 + rule.partial_tp_pct), 2)

        tp_px = rec.get("target_tp_price")
        if tp_px is None and prev is not None:
            tp_px = prev.target_tp_price
        if tp_px is None and rule and rule.take_profit_pct is not None:
            tp_px = round(avg_px * (1.0 + rule.take_profit_pct), 2)

        hold_days = int(rec.get("hold_days", prev.hold_days if prev is not None else 0) or 0)
        hold_weeks = compute_elapsed_weeks(entry_date, trade_date, hold_days)
        peak_high = max(
            float(rec.get("peak_high", 0.0) or 0.0),
            float(prev.peak_high) if prev is not None else 0.0,
            avg_px,
            cur_px,
        )
        ts_weeks = rec.get("time_stop_weeks")
        if ts_weeks is None and prev is not None:
            ts_weeks = prev.time_stop_weeks
        if ts_weeks is None and rule is not None:
            ts_weeks = rule.time_stop_weeks

        ts_min_ret = rec.get("time_stop_min_ret_pct")
        if ts_min_ret is None and prev is not None:
            ts_min_ret = prev.time_stop_min_ret_pct
        if ts_min_ret is None and rule is not None and rule.time_stop_weeks is not None:
            ts_min_ret = round(rule.time_stop_min_ret_pct * 100.0, 2)

        synced_positions[ticker] = PaperPosition(
            ticker=ticker,
            name=str(rec.get("name") or live_h.get("name") or (prev.name if prev else ticker)),
            market=str(rec.get("market") or (prev.market if prev else "")),
            section=sec,
            signal_date=signal_date,
            entry_date=entry_date,
            entry_price=avg_px,
            initial_qty=init_qty,
            qty=owned_qty,
            remaining_weight=round(owned_qty / max(init_qty, 1), 2),
            buy_fee_total_krw=buy_fee_total,
            buy_fee_remaining_krw=buy_fee_rem,
            box_top_stop=box_top_stop,
            partial_tp_done=partial_done,
            partial_tp_price=float(ptp_px) if ptp_px is not None else None,
            target_tp_price=float(tp_px) if tp_px is not None else None,
            peak_high=peak_high,
            current_price=cur_px,
            hold_days=hold_days,
            hold_weeks=hold_weeks,
            time_stop_weeks=int(ts_weeks) if ts_weeks is not None else None,
            time_stop_min_ret_pct=float(ts_min_ret) if ts_min_ret is not None else None,
            rule_id=str(rec.get("rule_id") or (prev.rule_id if prev else "") or (rule.rule_id if rule else "")),
        )

    trader.positions = synced_positions

    strategy_invested_krw = broker.position_ledger.total_invested_krw()
    strategy_remaining_budget_krw = max(0, int(broker.strategy_budget_krw) - int(strategy_invested_krw))
    effective_usable_cash_krw = min(account_cash_krw, strategy_remaining_budget_krw)
    trader.cash_krw = int(effective_usable_cash_krw)

    balance["account_cash_krw"] = account_cash_krw
    balance["strategy_budget_krw"] = int(broker.strategy_budget_krw)
    balance["per_stock_budget_krw"] = int(broker.per_stock_budget_krw)
    balance["max_concurrent_positions"] = int(broker.max_concurrent_positions)
    balance["strategy_invested_krw"] = int(strategy_invested_krw)
    balance["strategy_remaining_budget_krw"] = int(strategy_remaining_budget_krw)
    balance["effective_usable_cash_krw"] = int(effective_usable_cash_krw)
    balance["weekly_master_positions_count"] = len(trader.positions)
    balance["foreign_holdings"] = recon["foreign_holdings"]
    balance["foreign_tickers"] = recon["foreign_tickers"]
    balance["shared_tickers"] = recon["shared_tickers"]
    balance["isolation_reconciliation"] = recon
    return balance


def evaluate_intraday_take_profit_orders(
    trader: WeeklyPaperTrader,
    broker: KiwoomApiAdapter,
    quotes: dict[str, dict[str, Any]],
    *,
    trade_date: str,
) -> dict[str, Any]:
    """
    [평일(월~금) 15:15 익절 감시]
    optimal_trading_rules.json 기준:
      - 섹션 1: +15% 도달 시 보유 수량 50% 분할매도 (action_type="PARTIAL_TP")
      - 섹션 2: +40% 도달 시 전량매도 (action_type="FULL_EXIT")
      - 섹션 3: +30% 도달 시 전량매도 (action_type="FULL_EXIT")
    """
    order_logs: list[dict[str, Any]] = []
    exits: list[dict[str, Any]] = []
    simulated_closed: set[str] = set()
    simulated_partial_sold: dict[str, int] = {}

    for ticker in list(trader.positions.keys()):
        pos = trader.positions.get(ticker)
        if pos is None or pos.qty <= 0:
            continue
        # 타 전략 포지션 격리: 전용 장부(weekly_master_positions.json) 미등록 종목은 절대 매도 금지
        owned_qty = int(pos.qty)
        if broker.enforce_position_isolation:
            ledger_qty = broker.position_ledger.get_owned_qty(ticker)
            if ledger_qty <= 0:
                continue
            owned_qty = min(owned_qty, ledger_qty)
            if owned_qty <= 0:
                continue
        q = quotes.get(ticker)
        if q and not q.get("is_halted", False) and float(q.get("close", 0.0) or 0.0) > 0:
            cur_px = float(q["close"])
        else:
            cur_px = float(pos.current_price)
        if cur_px <= 0:
            continue
        pos.current_price = cur_px
        pos.peak_high = max(float(pos.peak_high), cur_px)

        rule = trader.cfg.section_rules.get(pos.section)
        if rule is None:
            continue

        # 1) 섹션 1: +15% 50% 분할익절
        if (
            not pos.partial_tp_done
            and rule.partial_tp_pct is not None
            and rule.partial_tp_ratio > 0
        ):
            tp1_px = pos.partial_tp_price or (pos.entry_price * (1.0 + rule.partial_tp_pct))
            if cur_px >= tp1_px * (1.0 - FP_EPS):
                sell_qty = min(owned_qty, max(1, int(round(owned_qty * rule.partial_tp_ratio))))
                reason = f"1차분할익절(+{int(round(rule.partial_tp_pct * 100))}%)"
                req = OrderRequest(
                    ticker=pos.ticker,
                    name=pos.name,
                    side="SELL",
                    qty=sell_qty,
                    price=cur_px,
                    order_type="MARKET",
                    reason=reason,
                    section=pos.section,
                    trade_date=trade_date,
                    action_type="PARTIAL_TP",
                )
                fill = broker.place_order(req)
                order_logs.append(_fill_to_event_dict(fill, price=cur_px, reason=reason, section=pos.section))
                if fill.status == "FILLED" and fill.filled_qty > 0:
                    led_row = _apply_filled_sell_to_trader(trader, pos, fill, reason)
                    if led_row:
                        exits.append(led_row)
                    pos.partial_tp_done = True
                elif fill.status == "DRY_RUN":
                    simulated_partial_sold[ticker] = sell_qty
                    if sell_qty >= owned_qty:
                        simulated_closed.add(ticker)
                continue

        # 2) 섹션 2(+40%) / 섹션 3(+30%): 목표 수익률 전량 익절
        if rule.take_profit_pct is not None:
            tp_px = pos.target_tp_price or (pos.entry_price * (1.0 + rule.take_profit_pct))
            if cur_px >= tp_px * (1.0 - FP_EPS):
                sell_qty = int(owned_qty)
                reason = f"목표익절(+{int(round(rule.take_profit_pct * 100))}%)"
                req = OrderRequest(
                    ticker=pos.ticker,
                    name=pos.name,
                    side="SELL",
                    qty=sell_qty,
                    price=cur_px,
                    order_type="MARKET",
                    reason=reason,
                    section=pos.section,
                    trade_date=trade_date,
                    action_type="FULL_EXIT",
                )
                fill = broker.place_order(req)
                order_logs.append(_fill_to_event_dict(fill, price=cur_px, reason=reason, section=pos.section))
                if fill.status == "FILLED" and fill.filled_qty > 0:
                    led_row = _apply_filled_sell_to_trader(trader, pos, fill, reason)
                    if led_row:
                        exits.append(led_row)
                elif fill.status == "DRY_RUN":
                    simulated_closed.add(ticker)

    return {
        "kiwoom_orders": order_logs,
        "exits": exits,
        "simulated_closed": simulated_closed,
        "simulated_partial_sold": simulated_partial_sold,
    }


def _apply_filled_sell_to_trader(
    trader: WeeklyPaperTrader,
    pos: PaperPosition,
    fill: OrderFill,
    exit_reason: str,
) -> dict[str, Any] | None:
    """실제 체결된 모의투자 매도 결과를 trader 현금·포지션·누적 원장에 반영."""
    if fill.filled_qty <= 0:
        return None
    filled_qty = min(int(fill.filled_qty), int(pos.qty))
    is_full_exit = filled_qty >= pos.qty
    if is_full_exit:
        buy_fee_part = int(pos.buy_fee_remaining_krw)
        pos.buy_fee_remaining_krw = 0
    else:
        buy_fee_part = int(round(pos.buy_fee_remaining_krw * (filled_qty / max(pos.qty, 1))))
        pos.buy_fee_remaining_krw = max(0, pos.buy_fee_remaining_krw - buy_fee_part)

    buy_gross_part = int(round(filled_qty * pos.entry_price))
    cost_part = buy_gross_part + buy_fee_part
    proceeds_net = int(fill.net_cash_delta_krw)
    net_pnl_krw = proceeds_net - cost_part
    net_ret_pct = round((net_pnl_krw / cost_part) * 100.0, 2) if cost_part > 0 else 0.0

    trader.cash_krw += proceeds_net
    trader.realized_pnl_krw += net_pnl_krw

    sold_weight = round(filled_qty / max(pos.initial_qty, 1), 2)
    pos.qty -= filled_qty
    pos.remaining_weight = round(pos.qty / max(pos.initial_qty, 1), 2)
    pos.current_price = float(fill.fill_price)
    if pos.qty <= 0:
        trader.positions.pop(pos.ticker, None)

    ledger_row = {
        "진입일": pos.entry_date,
        "청산일": fill.trade_date,
        "섹션": SECTION_SHORT_LABELS.get(pos.section, pos.section),
        "종목코드": pos.ticker,
        "종목명": pos.name,
        "진입가": int(round(pos.entry_price)),
        "청산가": int(round(fill.fill_price)),
        "청산수량": int(filled_qty),
        "청산비중": f"{int(round(sold_weight * 100))}%",
        "청산사유": exit_reason,
        "순수익률(%)": net_ret_pct,
        "원화순손익(원)": int(net_pnl_krw),
        "누적가상자산(원)": int(trader.total_equity_krw()),
    }
    trader.ledger_rows.append(ledger_row)
    return ledger_row


def evaluate_friday_stop_orders(
    trader: WeeklyPaperTrader,
    broker: KiwoomApiAdapter,
    quotes: dict[str, dict[str, Any]],
    *,
    trade_date: str,
    simulated_closed: set[str] | None = None,
    simulated_partial_sold: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    [금요일 15:15 이후 주봉 손절 & 시간손절]
      1) 금요일 15:15 현재가 < 주봉 박스 상단선(UP) -> 전량 매도
      2) 시간손절:
         - 섹션 1: 12주 경과 & 수익률 < +3% -> 전량 매도
         - 섹션 2: 8주 경과 & 수익률 < 0% -> 전량 매도
      3) 최대 보유 기간(20주) 만기 -> 전량 매도
    """
    closed_set = set(simulated_closed or set())
    partial_map = dict(simulated_partial_sold or {})
    order_logs: list[dict[str, Any]] = []
    exits: list[dict[str, Any]] = []

    for ticker in list(trader.positions.keys()):
        if ticker in closed_set:
            continue
        pos = trader.positions.get(ticker)
        if pos is None or pos.qty <= 0:
            continue
        # 타 전략 포지션 격리: 전용 장부(weekly_master_positions.json) 미등록 종목은 절대 매도 금지
        owned_qty = int(pos.qty)
        if broker.enforce_position_isolation:
            ledger_qty = broker.position_ledger.get_owned_qty(ticker)
            if ledger_qty <= 0:
                continue
            owned_qty = min(owned_qty, ledger_qty)
            if owned_qty <= 0:
                continue

        q = quotes.get(ticker)
        if q and not q.get("is_halted", False) and float(q.get("close", 0.0) or 0.0) > 0:
            cur_px = float(q["close"])
        else:
            cur_px = float(pos.current_price)
        if cur_px <= 0:
            continue
        pos.current_price = cur_px

        rule = trader.cfg.section_rules.get(pos.section)
        if rule is None:
            continue

        elapsed_weeks = compute_elapsed_weeks(pos.entry_date, trade_date, pos.hold_days)
        pos.hold_weeks = elapsed_weeks
        cur_ret_pct = ((cur_px / pos.entry_price) - 1.0) * 100.0 if pos.entry_price > 0 else 0.0
        already_partial = pos.partial_tp_done or (ticker in partial_map)

        stop_reason = ""
        # 1) 주봉 박스 상단선(UP) 이탈 손절
        if pos.box_top_stop > 0 and cur_px < pos.box_top_stop * (1.0 - FP_EPS):
            stop_reason = "잔여주봉UP이탈청산" if already_partial else "주봉UP이탈손절"
        # 2) 시간손절 (섹션1: 12주 < +3%, 섹션2: 8주 < 0%)
        elif (
            rule.time_stop_weeks is not None
            and elapsed_weeks >= float(rule.time_stop_weeks) - FP_EPS
            and cur_ret_pct < (rule.time_stop_min_ret_pct * 100.0) - FP_EPS
        ):
            stop_reason = f"시간손절({rule.time_stop_weeks}주<{int(round(rule.time_stop_min_ret_pct * 100))}%)"
        # 3) 최대 보유 20주 만기 청산
        elif elapsed_weeks >= (rule.max_hold_days / 5.0) - FP_EPS:
            stop_reason = "최대보유20주만기청산"

        if not stop_reason:
            continue

        sell_qty = max(0, int(owned_qty) - int(partial_map.get(ticker, 0)))
        if sell_qty <= 0:
            continue

        req = OrderRequest(
            ticker=pos.ticker,
            name=pos.name,
            side="SELL",
            qty=sell_qty,
            price=cur_px,
            order_type="MARKET",
            reason=stop_reason,
            section=pos.section,
            trade_date=trade_date,
            action_type="FULL_EXIT",
        )
        fill = broker.place_order(req)
        order_logs.append(_fill_to_event_dict(fill, price=cur_px, reason=stop_reason, section=pos.section))
        if fill.status == "FILLED" and fill.filled_qty > 0:
            led_row = _apply_filled_sell_to_trader(trader, pos, fill, stop_reason)
            if led_row:
                exits.append(led_row)
            closed_set.add(ticker)
        elif fill.status == "DRY_RUN":
            closed_set.add(ticker)

    return {
        "kiwoom_orders": order_logs,
        "exits": exits,
        "simulated_closed": closed_set,
    }


def scan_friday_realtime_signals_with_kiwoom(
    *,
    broker: KiwoomApiAdapter,
    trade_date: str,
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    ignore_regime: bool = False,
    weekly_map_override: dict[str, pd.DataFrame] | None = None,
    daily_map_override: dict[str, pd.DataFrame] | None = None,
    universe_df_override: pd.DataFrame | None = None,
    regime_override: dict[str, dict[str, Any]] | None = None,
    regime_df_override: pd.DataFrame | None = None,
    allow_fdr_this_week: bool = True,
) -> dict[str, Any]:
    """
    [금요일 15:15 이후 실시간 봉 결합 검색 (섹션 1·2·3)]
    1) 기존 data_cache(읽기 전용, 재수집 금지)에서 1단계 사전 후보 추출
    2) 사전 후보 종목들의 당일 15:15 실시간 OHLCV를 키움 모의 API(ka10001)로 조회
    3) 로컬 일봉/주봉 캐시에 임시 당일 봉을 인메모리 결합해 이번 주 주봉을 실시간 완성
    4) 기존 weekly_box_master 엔진(engine_section1 / engine_pullback) 로직으로 섹션 1·2·3 포착
    """
    from data_loader import (
        WEEKLY_RECENT_WEEKS,
        WEEKLY_REQUIRED_COLS,
        evaluate_live_market_regime,
        fetch_daily_fdr,
        load_daily_signaled_cache,
        load_index_regime_cache,
        load_weekly_universe_cache,
        split_weekly_universe_to_map,
    )
    from engine_pullback import (
        detect_daily_pullback_bullish,
        detect_weekly_box_entries_with_regime,
        detect_weekly_pullback_bullish,
    )
    from engine_section1 import (
        compute_chart_confidence_from_df,
        generate_weekly_signals,
        prescreen_t2_t1_candidates,
    )
    from universe_filter import load_live_filtered_universe

    trade_ts = pd.Timestamp(trade_date).normalize()
    this_week_monday = trade_ts - timedelta(days=trade_ts.weekday())
    this_week_friday = this_week_monday + timedelta(days=4)
    last_completed_friday = this_week_friday - timedelta(days=7)
    recent_entry_cutoff = trade_ts - timedelta(weeks=config.max_lookback_weeks + 2)
    io_workers = min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers)))

    # 1) 유니버스 & 시장 국면(20주선) 로드 (기존 data_cache 재사용, 무수정)
    if universe_df_override is not None:
        universe_df = universe_df_override.copy()
    else:
        universe_df, _ = load_live_filtered_universe(
            config=config,
            offline=False,
            cache_dir=cache_dir,
        )
    valid_codes = set(universe_df["code"].astype(str).str.zfill(6).tolist())
    name_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["name"]))
    market_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["market"]))

    regime_df = (
        regime_df_override
        if regime_df_override is not None
        else load_index_regime_cache(config=config, cache_dir=cache_dir)
    )
    regime = (
        regime_override
        if regime_override is not None
        else evaluate_live_market_regime(config=config, now_dt=trade_ts, offline=False, cache_dir=cache_dir)
    )

    if weekly_map_override is not None:
        weekly_map = weekly_map_override
    else:
        weekly_all, _ = load_weekly_universe_cache(
            config=config,
            cache_dir=cache_dir,
            keep_recent_weeks=WEEKLY_RECENT_WEEKS,
            columns=WEEKLY_REQUIRED_COLS,
            max_workers=io_workers,
        )
        weekly_map = split_weekly_universe_to_map(weekly_all)
        del weekly_all

    # 2) 1단계 사전 후보 추출 (섹션 1: 2봉전 돌파+1봉전 유지 / 섹션 2·3: 최근 N주 1차 돌파 이력)
    s1_prescreened = prescreen_t2_t1_candidates(
        weekly_map=weekly_map,
        valid_codes=valid_codes,
        last_completed_friday=last_completed_friday,
        config=config,
        cache_dir=cache_dir,
        cache_meta=None,
    )

    pb_candidates: dict[str, pd.DataFrame] = {}
    for code in valid_codes:
        wdf = weekly_map.get(code)
        if wdf is None or wdf.empty:
            continue
        w_sub = wdf[wdf.index <= last_completed_friday]
        if len(w_sub) < config.period + 5:
            continue
        mkt = market_map.get(code, "")
        sdf = detect_weekly_box_entries_with_regime(
            w_sub,
            market=mkt,
            regime_df=regime_df,
            config=config,
            min_soft_score=config.min_soft_score,
            use_market_regime=not ignore_regime,
        )
        recent_sigs = sdf[(sdf.index >= recent_entry_cutoff) & sdf["final_signal"]]
        if not recent_sigs.empty:
            pb_candidates[code] = sdf

    union_cand_codes = sorted(set(s1_prescreened.keys()) | set(pb_candidates.keys()))

    # 3) 사전 후보 종목들의 당일 15:15 실시간 OHLCV를 키움 모의 API로 조회
    live_quotes = (
        broker.get_quotes_batch(union_cand_codes, as_of_date=trade_date)
        if union_cand_codes
        else {}
    )

    # 4) 로컬 일봉 캐시(읽기 전용) 로드 + 필요 시 당주 월~목 일봉 인메모리 보강
    if daily_map_override is not None:
        daily_base_map = {
            str(k).zfill(6): v.copy() for k, v in daily_map_override.items()
        }
    elif union_cand_codes:
        daily_base_map = load_daily_signaled_cache(
            union_cand_codes,
            config=config,
            cache_dir=cache_dir,
            min_date=recent_entry_cutoff - timedelta(days=20),
            max_workers=io_workers,
        )
    else:
        daily_base_map = {}

    if allow_fdr_this_week and daily_map_override is None and union_cand_codes:
        start_s = (recent_entry_cutoff - timedelta(days=15)).strftime("%Y-%m-%d")
        end_s = trade_ts.strftime("%Y-%m-%d")
        for code in union_cand_codes:
            ddf = daily_base_map.get(code)
            need_week_fill = (
                ddf is None
                or ddf.empty
                or pd.Timestamp(ddf.index.max()) < this_week_monday
            )
            if need_week_fill:
                try:
                    fetched = fetch_daily_fdr(code, start_s, end_s)
                    if not fetched.empty:
                        if ddf is not None and not ddf.empty:
                            merged_d = pd.concat([ddf, fetched])
                            daily_base_map[code] = merged_d[~merged_d.index.duplicated(keep="last")].sort_index()
                        else:
                            daily_base_map[code] = fetched
                except Exception:
                    pass

    signals: list[dict[str, Any]] = []

    # 5) 섹션 1 평가 (실시간 봉 결합 -> 이번 주 주봉 완성 -> 1차 돌파 판정)
    for code, hist_w in s1_prescreened.items():
        quote = live_quotes.get(code)
        if not quote or not quote.get("ohl_valid", False):
            continue
        combined_w, _ = build_friday_realtime_weekly_df(
            hist_weekly_df=hist_w,
            recent_daily_df=daily_base_map.get(code),
            live_quote=quote,
            trade_date=trade_ts,
        )
        if combined_w is None or combined_w.empty or combined_w.index[-1] != this_week_friday:
            continue

        sdf = generate_weekly_signals(combined_w, config=config, min_soft_score=config.min_soft_score)
        row = sdf.iloc[-1]
        if not bool(row["raw_signal"]) or not bool(row["hard_filters_ok"]):
            continue
        cur_px = float(row["close"])
        fri_vol = float(row["fri_volume"])
        soft_score = int(row["soft_score"])
        box_top = float(row["box_top"])
        mkt = market_map.get(code, "KOSPI")
        regime_ok = (
            True
            if (ignore_regime or not config.use_market_regime)
            else bool(regime.get(mkt, {}).get("is_bull", True))
        )
        if not regime_ok:
            continue
        if cur_px < config.min_price or soft_score < config.min_soft_score or fri_vol < config.min_daily_vol:
            continue

        chart_res = compute_chart_confidence_from_df(sdf, pos=len(sdf) - 1, market=mkt)
        signals.append(
            {
                "section": STRATEGY_SECTION1,
                "ticker": code,
                "name": name_map.get(code, quote.get("name", code)),
                "market": mkt,
                "signal_date": trade_date,
                "signal_close": cur_px,
                "box_top": box_top,
                "score": float(chart_res.chart_score),
                "soft_score": soft_score,
                "fri_volume": fri_vol,
            }
        )

    # 6) 섹션 2 (일봉 눌림) & 섹션 3 (주봉 눌림) 평가
    for code, sdf_base in pb_candidates.items():
        quote = live_quotes.get(code)
        if not quote or not quote.get("ohl_valid", False):
            continue
        mkt = market_map.get(code, "KOSPI")
        nm = name_map.get(code, quote.get("name", code))
        regime_ok = (
            True
            if (ignore_regime or not config.use_market_regime)
            else bool(regime.get(mkt, {}).get("is_bull", True))
        )
        if not regime_ok:
            continue

        combined_w, combined_d = build_friday_realtime_weekly_df(
            hist_weekly_df=weekly_map.get(code),
            recent_daily_df=daily_base_map.get(code),
            live_quote=quote,
            trade_date=trade_ts,
        )

        # 섹션 2: 일봉 눌림 반등 양봉 (당일 15:15 결합 일봉 기준)
        if not combined_d.empty and combined_d.index.max() == trade_ts:
            pb_d = detect_daily_pullback_bullish(
                daily_df=combined_d,
                weekly_signals=sdf_base,
                entry_col="final_signal",
                max_lookback_days=config.max_lookback_days,
                min_body_pct=config.min_body_pct,
                allow_reclaim_entry=config.allow_reclaim_entry,
                strict_daily_support=config.strict_daily_support,
                first_signal_only=False,
                ticker=code,
                name=nm,
                market=mkt,
                config=config,
            )
            if not pb_d.empty:
                latest_d = pb_d[pb_d["signal_date"] == trade_ts].sort_values("entry_date").tail(1)
                if not latest_d.empty:
                    r = latest_d.iloc[0]
                    cur_px = float(r["signal_close"])
                    if cur_px >= config.min_price:
                        signals.append(
                            {
                                "section": STRATEGY_SECTION2,
                                "ticker": code,
                                "name": nm,
                                "market": mkt,
                                "signal_date": trade_date,
                                "signal_close": cur_px,
                                "box_top": float(r["entry_box_top"]),
                                "score": float(r.get("pullback_score", 70.0) or 70.0),
                                "soft_score": int(r.get("pullback_score", 70) or 70),
                                "fri_volume": float(quote.get("volume", 0.0) or 0.0),
                            }
                        )

        # 섹션 3: 주봉 눌림 반등 양봉 (실시간 완성 이번 주 주봉 기준)
        if combined_w is not None and not combined_w.empty and combined_w.index[-1] == this_week_friday:
            w_eval = detect_weekly_box_entries_with_regime(
                combined_w,
                market=mkt,
                regime_df=regime_df,
                config=config,
                min_soft_score=config.min_soft_score,
                use_market_regime=not ignore_regime,
            )
            # 직전 확정 주봉까지의 final_signal 유지 + 당주 눌림 평가
            w_eval.loc[this_week_friday, "final_signal"] = False
            pb_w = detect_weekly_pullback_bullish(
                weekly_signals=w_eval,
                entry_col="final_signal",
                max_lookback_weeks=config.max_lookback_weeks,
                min_body_pct=config.min_body_pct,
                allow_reclaim_entry=config.allow_reclaim_entry,
                first_signal_only=False,
                ticker=code,
                name=nm,
                market=mkt,
                config=config,
            )
            if not pb_w.empty:
                latest_w = pb_w[pb_w["signal_date"] == this_week_friday].sort_values("entry_date").tail(1)
                if not latest_w.empty:
                    r = latest_w.iloc[0]
                    cur_px = float(r["signal_close"])
                    if cur_px >= config.min_price:
                        signals.append(
                            {
                                "section": STRATEGY_SECTION3,
                                "ticker": code,
                                "name": nm,
                                "market": mkt,
                                "signal_date": trade_date,
                                "signal_close": cur_px,
                                "box_top": float(r["entry_box_top"]),
                                "score": float(r.get("pullback_score", 75.0) or 75.0),
                                "soft_score": int(r.get("pullback_score", 75) or 75),
                                "fri_volume": float(quote.get("volume", 0.0) or 0.0),
                            }
                        )

    # 동일 종목 복수 섹션 포착 시 우선순위(섹션1 > 섹션3 > 섹션2) 및 점수 순 정렬 후 1건 유지
    signals.sort(
        key=lambda s: (
            SECTION_PRIORITY.get(str(s["section"]), 9),
            -float(s.get("score", 0.0) or 0.0),
            str(s["ticker"]),
        )
    )
    dedup_signals: list[dict[str, Any]] = []
    seen_tickers: set[str] = set()
    for s in signals:
        tk = str(s["ticker"]).zfill(6)
        if tk not in seen_tickers:
            seen_tickers.add(tk)
            dedup_signals.append(s)

    return {
        "trade_date": trade_date,
        "s1_prescreen_count": len(s1_prescreened),
        "pb_prescreen_count": len(pb_candidates),
        "quotes_fetched": len(live_quotes),
        "signals": dedup_signals,
        "regime": regime,
    }


def execute_friday_new_buys(
    trader: WeeklyPaperTrader,
    broker: KiwoomApiAdapter,
    signals: list[dict[str, Any]],
    *,
    trade_date: str,
    total_equity_krw: int,
    available_cash_krw: int,
    simulated_closed: set[str] | None = None,
) -> dict[str, Any]:
    """
    [금요일 15:15 이후 신규 자동 매수 — 전략 격리 자금 배정 기준]
      - 전략 배정 총액: 15,000,000원 (1,500만 원)
      - 종목당 투자금: 7,500,000원 (750만 원, 주문 수량 자동 계산)
      - 최대 동시 보유 종목: 2종목 (750만 원 × 2 = 1,500만 원 한도 초과 시 신규 매수 차단)
      - 보유 슬롯·투자금 집계는 오직 weekly_master_positions.json(주봉 마스터 전용 장부) 기준만 사용한다.
      - dry-run: 주문 수량·금액 계산 및 시뮬레이션 로그 기록
      - mock-live: 키움 모의투자 서버(mockapi.kiwoom.com)로 매수 주문 전송 + 전용 장부(logs/weekly_master_positions.json) 등록
    """
    closed_set = set(simulated_closed or set())
    rem_cash = max(0, int(available_cash_krw))
    max_slots = min(int(trader.cfg.max_concurrent_positions), int(broker.max_concurrent_positions))

    # 전용 장부(또는 trader.positions) 기준 현재 weekly_box_master 활성 포지션 집계
    if broker.enforce_position_isolation:
        base_active_tickers = set(broker.position_ledger.list_positions().keys()) - closed_set
    else:
        base_active_tickers = set(trader.positions.keys()) - closed_set

    dry_opened_tickers: set[str] = set()
    dry_extra_invested_krw = 0

    ordered = sorted(
        signals,
        key=lambda s: (
            SECTION_PRIORITY.get(str(s.get("section", "")), 9),
            -float(s.get("score", 0.0) or 0.0),
            str(s.get("ticker", "")),
        ),
    )

    new_entries: list[dict[str, Any]] = []
    order_logs: list[dict[str, Any]] = []

    for sig in ordered:
        ticker = str(sig["ticker"]).zfill(6)
        price = float(sig.get("signal_close", 0.0) or 0.0)
        box_top = float(sig.get("box_top", 0.0) or 0.0)
        if price <= 0:
            continue

        if broker.enforce_position_isolation:
            plan = broker.calculate_buy_order_plan(
                ticker=ticker,
                price=price,
                available_cash_krw=rem_cash,
                extra_active_tickers=dry_opened_tickers,
                simulated_closed_tickers=closed_set,
                extra_invested_krw=dry_extra_invested_krw,
            )
            if not plan["allowed"]:
                if plan["reason_code"] in ("MAX_POSITIONS_REACHED", "STRATEGY_BUDGET_EXCEEDED"):
                    break
                continue
            qty = int(plan["qty"])
        else:
            active_now = (set(trader.positions.keys()) - closed_set) | dry_opened_tickers
            if len(active_now) >= max_slots:
                break
            if not trader.cfg.allow_duplicate_ticker and ticker in active_now:
                continue
            target_budget = min(
                int(trader.cfg.slot_budget_krw),
                int(broker.per_stock_budget_krw),
            )
            budget = min(rem_cash, target_budget)
            unit_cost = price * (1.0 + trader.cfg.buy_cost_pct / 100.0)
            qty = int(budget // unit_cost) if unit_cost > 0 else 0
            if qty <= 0:
                continue

        section = str(sig["section"])
        name = str(sig.get("name", ticker))
        market = str(sig.get("market", ""))
        reason = f"{SECTION_SHORT_LABELS.get(section, section)} 금요일 15:15 자동매수"

        req = OrderRequest(
            ticker=ticker,
            name=name,
            side="BUY",
            qty=qty,
            price=price,
            order_type="MARKET",
            reason=reason,
            section=section,
            trade_date=trade_date,
            action_type="BUY",
        )
        fill = broker.place_order(req)
        order_logs.append(_fill_to_event_dict(fill, price=price, reason=reason, section=section))

        if fill.status in (
            "DUPLICATE_BLOCKED",
            "DUPLICATE_SERVER_ORDER_SKIPPED",
            "POSITION_LIMIT_BLOCKED",
            "BUDGET_LIMIT_BLOCKED",
            "FOREIGN_POSITION_BLOCKED",
        ):
            continue

        rule = trader.cfg.section_rules.get(section)
        ptp_px = (
            round(price * (1.0 + rule.partial_tp_pct), 2)
            if (rule and rule.partial_tp_pct is not None and rule.partial_tp_ratio > 0)
            else None
        )
        tp_px = (
            round(price * (1.0 + rule.take_profit_pct), 2)
            if (rule and rule.take_profit_pct is not None)
            else None
        )
        ts_weeks = rule.time_stop_weeks if rule else None
        ts_min_ret = (
            round(rule.time_stop_min_ret_pct * 100.0, 2)
            if (rule and rule.time_stop_weeks is not None)
            else None
        )
        rule_id = rule.rule_id if rule else ""

        if fill.status == "FILLED" and fill.filled_qty > 0:
            trader.cash_krw = max(0, trader.cash_krw + fill.net_cash_delta_krw)
            rem_cash = max(0, rem_cash + fill.net_cash_delta_krw)
            # 전용 격리 장부(logs/weekly_master_positions.json)에 주봉 손절/익절 메타 보강 저장
            if broker.enforce_position_isolation:
                broker.position_ledger.update_position_meta(
                    ticker,
                    market=market,
                    signal_date=trade_date,
                    box_top_stop=box_top,
                    partial_tp_done=False,
                    partial_tp_price=ptp_px,
                    target_tp_price=tp_px,
                    time_stop_weeks=ts_weeks,
                    time_stop_min_ret_pct=ts_min_ret,
                    rule_id=rule_id,
                )
            trader.positions[ticker] = PaperPosition(
                ticker=ticker,
                name=name,
                market=market,
                section=section,
                signal_date=trade_date,
                entry_date=trade_date,
                entry_price=price,
                initial_qty=fill.filled_qty,
                qty=fill.filled_qty,
                remaining_weight=1.0,
                buy_fee_total_krw=fill.fee_amount_krw,
                buy_fee_remaining_krw=fill.fee_amount_krw,
                box_top_stop=box_top,
                partial_tp_done=False,
                partial_tp_price=ptp_px,
                target_tp_price=tp_px,
                peak_high=price,
                current_price=price,
                hold_days=1,
                hold_weeks=0.0,
                time_stop_weeks=ts_weeks,
                time_stop_min_ret_pct=ts_min_ret,
                rule_id=rule_id,
            )
            base_active_tickers.add(ticker)
            new_entries.append(
                {
                    "date": trade_date,
                    "section": section,
                    "section_label": SECTION_SHORT_LABELS.get(section, section),
                    "ticker": ticker,
                    "name": name,
                    "entry_price": int(round(price)),
                    "qty": fill.filled_qty,
                    "invested_krw": fill.gross_amount_krw + fill.fee_amount_krw,
                    "gap_pct": 0.0,
                    "box_top_stop": int(round(box_top)),
                    "target_price": int(round(ptp_px or tp_px or 0)),
                    "status": "FILLED",
                    "order_no": fill.broker_order_no,
                }
            )
        elif fill.status == "DRY_RUN":
            order_cost_krw = fill.gross_amount_krw + fill.fee_amount_krw
            rem_cash = max(0, rem_cash - order_cost_krw)
            dry_opened_tickers.add(ticker)
            dry_extra_invested_krw += order_cost_krw
            new_entries.append(
                {
                    "date": trade_date,
                    "section": section,
                    "section_label": SECTION_SHORT_LABELS.get(section, section),
                    "ticker": ticker,
                    "name": name,
                    "entry_price": int(round(price)),
                    "qty": fill.requested_qty,
                    "invested_krw": order_cost_krw,
                    "gap_pct": 0.0,
                    "box_top_stop": int(round(box_top)),
                    "target_price": int(round(ptp_px or tp_px or 0)),
                    "status": "DRY_RUN",
                    "order_no": fill.order_id,
                }
            )

    final_active_count = len(
        ((set(broker.position_ledger.list_positions().keys()) if broker.enforce_position_isolation else set(trader.positions.keys())) - closed_set)
        | dry_opened_tickers
    )
    return {
        "new_entries": new_entries,
        "kiwoom_orders": order_logs,
        "remaining_slots": max(0, max_slots - final_active_count),
        "remaining_cash_krw": rem_cash,
    }


def run_plan_b_mock_session(
    *,
    execution_mode: str = "dry-run",
    now_kst: datetime | None = None,
    force_friday: bool = False,
    ignore_time_check: bool = False,
    ignore_regime: bool = False,
    holidays: set[str] | None = None,
    rules_json_path: Path = OPTIMAL_RULES_JSON_PATH,
    cache_dir: Path = DATA_CACHE_DIR,
    positions_path: Path | None = None,
    mock_positions_path: Path | None = None,
    ledger_path: Path | None = None,
    report_path: Path | None = None,
    open_browser: bool = False,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    config: MasterConfig = DEFAULT_CONFIG,
    broker_override: KiwoomApiAdapter | None = None,
    scan_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    B안 자동매매 통합 실행기 (키움 모의투자 REST API 연동 · MODE=MOCK 전용):
      - 자금 배정: 전략 총액 15,000,000원 / 종목당 7,500,000원 / 최대 동시 보유 2종목
      - 포지션 격리: 오직 logs/weekly_master_positions.json에 등록된 주봉 마스터 종목만 관리·매도
      - 평일(월~금) 15:15 실행: 모의계좌 잔고 동기화 + 주봉 마스터 보유 종목 실시간 익절 감시
      - 금요일(또는 주 마지막 영업일) 15:15 이후 실행:
          1) 주봉 마스터 보유 종목 실시간 익절 감시 (섹션1 +15% 50%분할 / 섹션2 +40% / 섹션3 +30%)
          2) 주봉 마스터 보유 종목 주봉 박스 상단선(UP) 손절 & 시간손절 (섹션1 12주<+3%, 섹션2 8주<0%)
          3) 1단계 사전 후보 당일 15:15 실시간 OHLCV 결합 -> 이번 주 주봉 완성 -> 섹션 1·2·3 검색
          4) 주봉 마스터 잔여 슬롯(최대 2종목)·종목당 750만 원(총액 1,500만 원 한도)으로 신규 자동 매수
      - 결과는 logs/weekly_master_positions.json, data/paper_positions.json, logs/paper_ledger_weekly.csv,
        순백색 대시보드 reports/latest_weekly_paper_report.html에 자동 기록.
    """
    t0 = time.perf_counter()
    norm_mode = str(execution_mode).strip().lower().replace("_", "-")
    if norm_mode not in ("dry-run", "mock-live"):
        raise ValueError(f"B안 실행 모드는 'dry-run' 또는 'mock-live'여야 합니다: {execution_mode!r}")

    now_dt = now_kst or datetime.now(KST)
    trade_date = now_dt.strftime("%Y-%m-%d")

    pt_cfg = load_paper_trading_config(rules_json_path)
    p_path = positions_path or pt_cfg.positions_path
    mp_path = mock_positions_path or pt_cfg.mock_positions_path
    l_path = ledger_path or pt_cfg.ledger_path
    r_path = report_path or pt_cfg.report_path

    broker = broker_override or KiwoomApiAdapter.from_env(
        execution_mode=norm_mode,
        buy_cost_pct=pt_cfg.buy_cost_pct,
        sell_cost_pct=pt_cfg.sell_cost_pct,
        strategy_budget_krw=pt_cfg.initial_capital_krw,
        per_stock_budget_krw=pt_cfg.slot_budget_krw,
        max_concurrent_positions=pt_cfg.max_concurrent_positions,
        position_ledger_path=mp_path,
        enforce_position_isolation=pt_cfg.isolate_strategy_positions,
    )
    broker.position_ledger.ensure_initialized()
    trader = WeeklyPaperTrader(pt_cfg, broker=broker)
    if p_path.exists() or l_path.exists():
        trader.load_state(positions_path=p_path, ledger_path=l_path)

    # 1) 키움 모의투자 계좌 잔고·예수금 실시간 동기화 (타 전략 종목 격리 보장)
    balance = sync_trader_with_mock_account(trader, broker, trade_date=trade_date)
    total_equity_krw = trader.total_equity_krw()
    avail_cash_krw = int(balance["effective_usable_cash_krw"])

    # 2) 주봉 마스터 보유 종목 실시간 시세 조회 (키움 모의 API ka10001)
    held_tickers = list(trader.positions.keys())
    held_quotes = broker.get_quotes_batch(held_tickers, as_of_date=trade_date) if held_tickers else {}

    all_kiwoom_orders: list[dict[str, Any]] = []
    all_exits: list[dict[str, Any]] = []
    all_entries: list[dict[str, Any]] = []

    # 3) 평일 15:15 익절 감시 (월~금 공통 — 주봉 마스터 보유 종목 한정)
    tp_res = evaluate_intraday_take_profit_orders(
        trader,
        broker,
        held_quotes,
        trade_date=trade_date,
    )
    all_kiwoom_orders.extend(tp_res["kiwoom_orders"])
    all_exits.extend(tp_res["exits"])
    sim_closed: set[str] = set(tp_res["simulated_closed"])
    sim_partial: dict[str, int] = dict(tp_res["simulated_partial_sold"])

    # 4) 금요일(또는 주 마지막 영업일) 15:15 이후 판별
    is_friday_day = force_friday or is_last_business_day_of_week(now_dt, holidays=holidays)
    after_1515 = ignore_time_check or is_after_decision_time(now_dt, cutoff=(15, 15))
    run_friday_flow = is_friday_day and after_1515

    scan_summary: dict[str, Any] = {
        "executed": False,
        "s1_prescreen_count": 0,
        "pb_prescreen_count": 0,
        "quotes_fetched": 0,
        "signals_found": 0,
    }

    if run_friday_flow:
        # (4-1) 주봉 UP 손절 및 시간손절 (주봉 마스터 보유 종목 한정)
        stop_res = evaluate_friday_stop_orders(
            trader,
            broker,
            held_quotes,
            trade_date=trade_date,
            simulated_closed=sim_closed,
            simulated_partial_sold=sim_partial,
        )
        all_kiwoom_orders.extend(stop_res["kiwoom_orders"])
        all_exits.extend(stop_res["exits"])
        sim_closed = set(stop_res["simulated_closed"])

        # (4-2) 1단계 사전 후보 실시간 봉 결합 -> 이번 주 주봉 완성 -> 섹션 1·2·3 검색
        s_kw = dict(scan_overrides or {})
        scan_res = scan_friday_realtime_signals_with_kiwoom(
            broker=broker,
            trade_date=trade_date,
            config=config,
            cache_dir=cache_dir,
            max_workers=max_workers,
            ignore_regime=ignore_regime,
            **s_kw,
        )
        scan_summary = {
            "executed": True,
            "s1_prescreen_count": scan_res["s1_prescreen_count"],
            "pb_prescreen_count": scan_res["pb_prescreen_count"],
            "quotes_fetched": scan_res["quotes_fetched"],
            "signals_found": len(scan_res["signals"]),
        }

        # (4-3) 잔여 슬롯(최대 2종목)·종목당 750만 원(전략 총액 1,500만 원 한도)으로 신규 매수
        buy_cash = (
            min(
                int(balance["account_cash_krw"]) + sum(int(e.get("청산가", 0)) * int(e.get("청산수량", 0)) for e in all_exits),
                max(0, int(broker.strategy_budget_krw) - broker.position_ledger.total_invested_krw()),
            )
            if norm_mode == "mock-live"
            else avail_cash_krw
        )
        buy_res = execute_friday_new_buys(
            trader,
            broker,
            scan_res["signals"],
            trade_date=trade_date,
            total_equity_krw=int(broker.strategy_budget_krw),
            available_cash_krw=buy_cash,
            simulated_closed=sim_closed,
        )
        all_entries.extend(buy_res["new_entries"])
        all_kiwoom_orders.extend(buy_res["kiwoom_orders"])

    # 5) 평가자산·MDD·이벤트 기록 및 저장
    eq = trader.total_equity_krw()
    if eq > trader.peak_equity_krw:
        trader.peak_equity_krw = eq
    dd = ((eq / trader.peak_equity_krw) - 1.0) * 100.0 if trader.peak_equity_krw > 0 else 0.0
    if dd < trader.mdd_pct:
        trader.mdd_pct = dd

    trader.last_run_date = trade_date
    trader.last_day_events = {
        "date": trade_date,
        "execution_mode": norm_mode,
        "friday_flow_executed": run_friday_flow,
        "new_entries": all_entries,
        "gap_skipped": [],
        "exits": all_exits,
        "kiwoom_orders": all_kiwoom_orders,
        "isolation": {
            "ledger_path": str(broker.position_ledger.path),
            "strategy_budget_krw": int(broker.strategy_budget_krw),
            "per_stock_budget_krw": int(broker.per_stock_budget_krw),
            "max_concurrent_positions": int(broker.max_concurrent_positions),
            "account_cash_krw": int(balance["account_cash_krw"]),
            "foreign_holdings_count": len(balance.get("foreign_tickers", [])),
            "foreign_tickers": list(balance.get("foreign_tickers", [])),
        },
    }
    if not trader.equity_curve or trader.equity_curve[-1].get("date") != trade_date:
        trader.equity_curve.append(
            {
                "date": trade_date,
                "equity_krw": eq,
                "cash_krw": trader.cash_krw,
                "positions_count": len(trader.positions),
                "drawdown_pct": round(dd, 2),
            }
        )
    else:
        trader.equity_curve[-1] = {
            "date": trade_date,
            "equity_krw": eq,
            "cash_krw": trader.cash_krw,
            "positions_count": len(trader.positions),
            "drawdown_pct": round(dd, 2),
        }

    saved_pos, saved_led = trader.save_state(positions_path=p_path, ledger_path=l_path)

    mode_badge = (
        f"키움 모의투자 DRY-RUN (주문 전송 생략 · {ALLOWED_MOCK_BASE_URL})"
        if norm_mode == "dry-run"
        else f"키움 모의투자 MOCK-LIVE (실전 서버 원천 차단 · {ALLOWED_MOCK_BASE_URL})"
    )
    flow_txt = "금요일 15:15 익절+손절+신규매수" if run_friday_flow else "평일 15:15 익절 감시 전용"
    html_str = render_paper_dashboard_html(
        trader,
        mode_badge=mode_badge,
        subtitle_note=f"B안 자동매매 · {flow_txt} · 배정 {broker.strategy_budget_krw:,}원(종목당 {broker.per_stock_budget_krw:,}원/최대 {broker.max_concurrent_positions}종목) · 모의주문로그 {len(all_kiwoom_orders)}건",
    )
    r_path.parent.mkdir(parents=True, exist_ok=True)
    r_path.write_text(html_str, encoding="utf-8")

    if open_browser:
        try:
            webbrowser.open(r_path.resolve().as_uri())
        except Exception:
            pass

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "execution_mode": norm_mode,
        "as_of_date": trade_date,
        "friday_flow_executed": run_friday_flow,
        "account_balance": balance,
        "total_equity_krw": trader.total_equity_krw(),
        "cash_krw": trader.cash_krw,
        "open_positions": len(trader.positions),
        "foreign_tickers": list(balance.get("foreign_tickers", [])),
        "new_entries_count": len(all_entries),
        "exits_count": len(all_exits),
        "kiwoom_orders": all_kiwoom_orders,
        "scan_summary": scan_summary,
        "positions_path": saved_pos,
        "mock_positions_path": broker.position_ledger.path,
        "ledger_path": saved_led,
        "report_path": r_path,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    _configure_windowless_streams()
    parser = argparse.ArgumentParser(
        description="weekly_box_master 가상매매 · B안 키움 모의투자 자동매매 엔진"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dry-run", "mock-live", "paper"],
        default="dry-run",
        help="실행 모드: dry-run(기본값, 모의서버 조회·계산 후 주문 직전 시뮬레이션) | mock-live(키움 모의투자 실주문) | paper(100%% 로컬 캐시)",
    )
    parser.add_argument("--force-friday", action="store_true", help="평일에도 금요일 15:15 매수·손절 파이프라인 강제 실행 (점검용)")
    parser.add_argument("--ignore-time-check", action="store_true", help="15:15 이전 시각에도 금요일 매수·손절 로직 실행 허용 (점검용)")
    parser.add_argument("--wait-until-1515", action="store_true", help="평일 15:05~15:14 기동 시 KST 15:15 정각까지 안전하게 대기 후 실행 (GitHub Actions용)")
    parser.add_argument("--ignore-regime", action="store_true", help="시장 국면(20주선) 필터 해제")
    parser.add_argument("--replay-test", action="store_true", help="임시 경로에서 최근 N개월 리플레이 테스트 실행 (실제 원장 무오염)")
    parser.add_argument("--replay-months", type=int, default=6, help="리플레이 기간(개월, 기본 6)")
    parser.add_argument("--replay-from", type=str, default=None, help="리플레이 시작일(YYYY-MM-DD)")
    parser.add_argument("--reset-clean", action="store_true", help="최신 영업일 기준으로 실제 원장/포지션을 1,500만 원 초기 상태로 리셋")
    parser.add_argument("--open-browser", action="store_true", help="완료 후 reports/latest_weekly_paper_report.html 자동 오픈")
    parser.add_argument("--no-browser", action="store_true", help="브라우저 자동 오픈 생략 (테스트·배치 실행용)")
    parser.add_argument("--max-workers", type=int, default=PARQUET_LOAD_MAX_WORKERS)
    args = parser.parse_args()

    try:
        if args.replay_test:
            res = run_replay_test(
                months=args.replay_months,
                replay_from=args.replay_from,
                max_workers=args.max_workers,
            )
            print(f"[리플레이 테스트 완료] {res['window_note']} (소요 {res['elapsed_sec']}s)")
            print(
                f"  - 후보 신호 {res['candidate_signals']}건 -> 실제 진입 {res['executed_entries']}건 "
                f"(시가 갭 보류 GAP_SKIPPED {res['gap_skipped_count']}건)"
            )
            print(
                f"  - 청산 이벤트 {res['closed_events']}건 · 잔여 보유 {res['open_positions_end']}종목 · "
                f"승률 {res['win_rate_pct']:.2f}% · PF {res['profit_factor']:.2f}"
            )
            print(
                f"  - 초기 원금 {res['initial_capital_krw']:,}원 -> 최종 가상 자산 {res['final_equity_krw']:,}원 "
                f"({res['total_return_pct']:+.2f}%) · MDD {res['mdd_pct']:.2f}%"
            )
            return

        if args.reset_clean or args.mode == "paper":
            res = run_daily_paper_session(
                reset_clean=args.reset_clean,
                open_browser=bool(args.open_browser and not args.no_browser),
                max_workers=args.max_workers,
            )
            print(
                f"[가상매매 갱신 완료] 기준일 {res['as_of_date']} · "
                f"총자산 {res['total_equity_krw']:,}원 · 보유 {res['open_positions']}종목 · "
                f"누적청산 {res['closed_events']}건 (소요 {res['elapsed_sec']}s)"
            )
            print(f"  - 포지션: {res['positions_path']}")
            print(f"  - 원장:   {res['ledger_path']}")
            print(f"  - 리포트: {res['report_path']}")
            return

        if args.wait_until_1515:
            wait_res = wait_until_kst_time(target_hhmm=(15, 15))
            print(f"[시각 대기 체크] {wait_res['reason']} (대기 {wait_res['waited_sec']}s)", flush=True)

        res = run_plan_b_mock_session(
            execution_mode=args.mode,
            force_friday=args.force_friday,
            ignore_time_check=args.ignore_time_check,
            ignore_regime=args.ignore_regime,
            open_browser=bool(args.open_browser and not args.no_browser),
            max_workers=args.max_workers,
        )
        flow_tag = "금요일(익절+손절+신규매수)" if res["friday_flow_executed"] else "평일(익절감시)"
        print(
            f"[B안 키움 모의투자 완료 | {res['execution_mode']} | {flow_tag}] "
            f"기준일 {res['as_of_date']} · 총자산 {res['total_equity_krw']:,}원 · "
            f"예수금 {res['cash_krw']:,}원 · 보유 {res['open_positions']}종목 · "
            f"주문로그 {len(res['kiwoom_orders'])}건 (소요 {res['elapsed_sec']}s)"
        )
        print(f"  - 격리장부: {res['mock_positions_path']}")
        print(f"  - 포지션:   {res['positions_path']}")
        print(f"  - 원장:     {res['ledger_path']}")
        print(f"  - 리포트:   {res['report_path']}")
    except Exception as exc:
        err_p = _write_paper_error_log(exc)
        print(f"[오류] {type(exc).__name__}: {exc} (로그: {err_p})", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
