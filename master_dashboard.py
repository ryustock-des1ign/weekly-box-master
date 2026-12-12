"""
주봉 박스상단 3-in-1 실시간 통합 대시보드 마스터 CLI (reports/latest_master_dashboard.html):
  - 보유 종목 실시간 익절(+40%)·손절 감시 (holdings.csv) + 주봉 차트 기본 펼침
  - 요일 자동 판별 배지 (월~목 예비 후보 vs 금요일 주봉 확정)
  - 섹션 1: 기존 1차 주봉 돌파 (종합신뢰도 100점 = 차트85 + 뉴스·테마15 + 악재주의)
  - 섹션 2: 일봉 눌림 반등 양봉 (모드 A, 1~40거래일, 손절 max(박스상단, -10%))
  - 섹션 3: 주봉 눌림 반등 양봉 (모드 B, 1~8주, 손절 박스상단 단독)
  - 장중 자동 갱신 모드 (--watch --interval 10 -> HTML meta refresh 600초 자동 삽입)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from email.message import EmailMessage
import html as html_lib
import io
import os
from pathlib import Path
import re
import smtplib
import sys
import time
import traceback
import warnings
import webbrowser

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore", category=DeprecationWarning)

from chart_renderer import render_weekly_box_chart_b64
from config import (
    DATA_CACHE_DIR,
    DEFAULT_CONFIG,
    ENV_FILE_PATH,
    HOLDINGS_CSV_PATH,
    KST,
    LOGS_DIR,
    MasterConfig,
    PROJECT_ROOT,
    REPORTS_DIR,
    STRATEGY_SECTION1,
    STRATEGY_SECTION2,
    STRATEGY_SECTION3,
)
from data_loader import (
    PARQUET_LOAD_MAX_WORKERS,
    WEEKLY_RECENT_WEEKS,
    WEEKLY_REQUIRED_COLS,
    build_provisional_weekly_df,
    evaluate_live_market_regime,
    fetch_realtime_stock_quotes_batch,
    find_latest_weekly_cache,
    get_weekly_cache_metadata,
    load_index_regime_cache,
    load_weekly_universe_cache,
    split_weekly_universe_to_map,
    update_weekly_cache_if_stale,
)
from engine_pullback import load_cached_prescreen_pb_codes, run_pullback_scan
from engine_section1 import (
    fetch_naver_theme_list,
    load_cached_prescreen_s1_codes,
    run_section1_scan,
)
from universe_filter import load_live_filtered_universe


WEEKDAY_KR = ("월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일")
FP_EPS = 1e-9

STRATEGY_LABELS = {
    STRATEGY_SECTION1: "섹션1 · 1차 주봉 돌파",
    STRATEGY_SECTION2: "섹션2 · 일봉 눌림(모드A)",
    STRATEGY_SECTION3: "섹션3 · 주봉 눌림(모드B)",
}


# =============================================================================
# 1. 무창 실행 스트림/에러 로깅 & KST 시각·요일 배지
# =============================================================================
def _configure_windowless_streams() -> None:
    """pythonw.exe 무콘솔 실행 시 stdout/stderr가 None이어도 안전하게 로그 파일로 기록."""
    if sys.stdout is None or sys.stderr is None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        run_log = open(LOGS_DIR / "master_last_run.log", "w", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = run_log
        if sys.stderr is None:
            sys.stderr = run_log


def _write_error_log(exc: BaseException) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    err_path = LOGS_DIR / "master_error.log"
    ts = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    with err_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n[{ts}] {type(exc).__name__}: {exc}\n{traceback.format_exc()}\n{'=' * 72}\n")
    return err_path


def get_kst_now() -> datetime:
    return datetime.now(KST)


def get_weekday_badges(now_kst: datetime) -> dict[str, object]:
    """
    명세서 4.1장 요일 자동 판별 배지:
      - 월~목요일: 섹션 1·3 [예비 후보 · 금요일 최종 확정 필요], 섹션 2 [오늘 14:30 실전 매수 판단 가능]
      - 금요일:   섹션 1·3 [금요일 주봉 확정 · 실전 매수 판단], 섹션 2 [오늘 14:30 실전 매수 판단 가능]
      - 주말:     직전 금요일 주봉 확정 기준 안내
    """
    wd = now_kst.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    wd_kr = WEEKDAY_KR[wd]

    if wd == 4:  # 금요일
        return {
            "weekday_idx": wd,
            "weekday_kr": wd_kr,
            "is_friday": True,
            "is_weekend": False,
            "header_text": f"금요일 ({now_kst.strftime('%Y-%m-%d')}) · 주봉 확정일 · 전 섹션(1·2·3) 실전 매수 판단 가능",
            "header_cls": "day-banner-fri",
            "sec1_text": "[금요일 주봉 확정 · 실전 매수 판단]",
            "sec1_cls": "day-confirm",
            "sec2_text": "[오늘 14:30 실전 매수 판단 가능]",
            "sec2_cls": "day-action",
            "sec3_text": "[금요일 주봉 확정 · 실전 매수 판단]",
            "sec3_cls": "day-confirm",
        }
    if wd in (5, 6):  # 주말
        return {
            "weekday_idx": wd,
            "weekday_kr": wd_kr,
            "is_friday": False,
            "is_weekend": True,
            "header_text": f"{wd_kr} ({now_kst.strftime('%Y-%m-%d')}) · 휴장일 · 직전 금요일 주봉 확정 기준",
            "header_cls": "day-banner-wknd",
            "sec1_text": "[주말 · 직전 금요일 확정 기준]",
            "sec1_cls": "day-weekend",
            "sec2_text": "[주말 · 직전 거래일 확정 기준]",
            "sec2_cls": "day-weekend",
            "sec3_text": "[주말 · 직전 금요일 확정 기준]",
            "sec3_cls": "day-weekend",
        }
    # 월~목요일
    return {
        "weekday_idx": wd,
        "weekday_kr": wd_kr,
        "is_friday": False,
        "is_weekend": False,
        "header_text": f"{wd_kr} ({now_kst.strftime('%Y-%m-%d')}) · 주봉 예비 스캔 · 섹션 2(일봉 눌림) 오늘 14:30 매수 가능",
        "header_cls": "day-banner-mon-thu",
        "sec1_text": "[예비 후보 · 금요일 최종 확정 필요]",
        "sec1_cls": "day-prelim",
        "sec2_text": "[오늘 14:30 실전 매수 판단 가능]",
        "sec2_cls": "day-action",
        "sec3_text": "[예비 후보 · 금요일 최종 확정 필요]",
        "sec3_cls": "day-prelim",
    }


def is_krx_market_hours(now_kst: datetime, config: MasterConfig = DEFAULT_CONFIG) -> bool:
    """한국 주식 정규장(평일 09:00 ~ 15:30 KST) 여부 판정."""
    if now_kst.weekday() >= 5:
        return False
    cur_hm = (now_kst.hour, now_kst.minute)
    return config.market_open_hhmm <= cur_hm <= config.market_close_hhmm


# =============================================================================
# 2. 보유 종목 실시간 익절·손절 감시 (holdings.csv, 명세서 4.2장)
# =============================================================================
def load_holdings_csv(holdings_path: Path = HOLDINGS_CSV_PATH) -> pd.DataFrame:
    """holdings.csv 안전 로드 (미존재·빈 파일·# 주석 행 모두 오류 없이 처리)."""
    cols = ["code", "name", "strategy", "entry_date", "entry_price", "box_top"]
    if not holdings_path.exists():
        return pd.DataFrame(columns=cols)

    raw_text = holdings_path.read_text(encoding="utf-8-sig")
    clean_lines = [
        line for line in raw_text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(clean_lines) <= 1:
        return pd.DataFrame(columns=cols)

    try:
        df = pd.read_csv(io.StringIO("\n".join(clean_lines)), dtype={"code": str})
    except Exception:
        return pd.DataFrame(columns=cols)

    for c in cols:
        if c not in df.columns:
            return pd.DataFrame(columns=cols)

    df = df[cols].copy()
    df["code"] = df["code"].astype(str).str.strip().str.zfill(6)
    df["name"] = df["name"].astype(str).str.strip()
    df["strategy"] = df["strategy"].astype(str).str.strip().str.upper()
    df["entry_date"] = df["entry_date"].astype(str).str.strip()
    df["entry_price"] = pd.to_numeric(df["entry_price"], errors="coerce")
    df["box_top"] = pd.to_numeric(df["box_top"], errors="coerce")
    df = df.dropna(subset=["entry_price", "box_top"])
    df = df[(df["entry_price"] > 0) & (df["box_top"] > 0)].reset_index(drop=True)
    return df


def compute_holding_stop_loss(
    strategy: str,
    entry_price: float,
    box_top: float,
    config: MasterConfig = DEFAULT_CONFIG,
) -> tuple[float, str]:
    """명세서 4.2장 전략별 1차 손절가 계산."""
    st = str(strategy).strip().upper()
    if st == STRATEGY_SECTION2:
        sl = max(box_top, entry_price * (1.0 + config.section2_stop_loss_pct))
        return sl, "손절(상단/-10%)"
    if st == STRATEGY_SECTION3:
        return box_top, "손절(박스상단)"
    # 기본: SECTION1_BREAKOUT
    sl = max(box_top, entry_price * (1.0 + config.section1_stop_loss_pct))
    return sl, "손절(상단/-15%)"


def classify_holding_status(
    cur_price: float,
    entry_price: float,
    stop_loss: float,
    config: MasterConfig = DEFAULT_CONFIG,
) -> tuple[str, str]:
    """현재가 기준 보유 종목 상태 배지 판정 (부동소수점 경계 오차 방어 포함)."""
    tp_price = entry_price * (1.0 + config.take_profit_pct)
    if cur_price >= tp_price * (1.0 - FP_EPS):
        return "[익절 도달 +40%↑]", "hold-tp"
    if cur_price <= stop_loss * (1.0 + FP_EPS):
        return "[손절 이탈]", "hold-sl"
    if cur_price <= stop_loss * (1.0 + config.holding_sl_warn_pct) * (1.0 + FP_EPS):
        return "[손절 주의]", "hold-warn"
    return "[보유 유지]", "hold-ok"


def evaluate_holdings(
    *,
    holdings_path: Path,
    weekly_map: dict[str, pd.DataFrame],
    market_map: dict[str, str],
    now_dt: pd.Timestamp,
    offline: bool = False,
    config: MasterConfig = DEFAULT_CONFIG,
) -> list[dict]:
    """보유 종목 실시간 시세 조회, 익절/손절 상태 판정 및 base64 주봉 차트 생성."""
    hdf = load_holdings_csv(holdings_path)
    if hdf.empty:
        return []

    codes = hdf["code"].tolist()
    quotes = {} if offline else fetch_realtime_stock_quotes_batch(codes, batch_size=40)

    today_date = now_dt.normalize()
    this_week_monday = today_date - timedelta(days=today_date.weekday())
    this_week_friday = this_week_monday + timedelta(days=4)

    items: list[dict] = []
    for _, row in hdf.iterrows():
        code = str(row["code"])
        name = str(row["name"])
        strategy = str(row["strategy"])
        entry_date_str = str(row["entry_date"])
        entry_price = float(row["entry_price"])
        box_top = float(row["box_top"])
        mkt = market_map.get(code, "")

        quote = quotes.get(code)
        hist_w = weekly_map.get(code)
        w_df = build_provisional_weekly_df(
            hist_w=hist_w,
            code=code,
            this_week_monday=this_week_monday,
            this_week_friday=this_week_friday,
            today_date=today_date,
            live_quote=quote,
            offline=offline,
        )

        cur_price = np.nan
        if quote and not np.isnan(quote.get("close", np.nan)) and quote["close"] > 0:
            cur_price = float(quote["close"])
        elif w_df is not None and not w_df.empty:
            cur_price = float(w_df["close"].iloc[-1])
        else:
            cur_price = entry_price

        sl_price, sl_label = compute_holding_stop_loss(strategy, entry_price, box_top, config=config)
        tp_price = entry_price * (1.0 + config.take_profit_pct)
        pnl_pct = ((cur_price - entry_price) / entry_price) * 100.0
        dist_sl_pct = ((cur_price - sl_price) / sl_price) * 100.0 if sl_price > 0 else 0.0
        dist_tp_pct = ((tp_price - cur_price) / cur_price) * 100.0 if cur_price > 0 else 0.0
        status_label, status_cls = classify_holding_status(cur_price, entry_price, sl_price, config=config)

        try:
            entry_ts = pd.Timestamp(entry_date_str)
        except Exception:
            entry_ts = None

        chart_b64 = ""
        if w_df is not None and not w_df.empty:
            try:
                chart_b64 = render_weekly_box_chart_b64(
                    w_df,
                    ticker=code,
                    name=name,
                    market=mkt,
                    grade=status_label.strip("[]"),
                    strategy_label=STRATEGY_LABELS.get(strategy, strategy),
                    entry_date=entry_ts,
                    entry_label="보유매수",
                    entry_price=entry_price,
                    pullback_price=cur_price,
                    box_top_override=box_top,
                    stop_loss_price=sl_price,
                    stop_loss_label=sl_label,
                    take_profit_price=tp_price,
                )
            except Exception:
                chart_b64 = ""

        items.append(
            {
                "code": code,
                "name": name,
                "market": mkt,
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
                "entry_date": entry_date_str,
                "entry_price": entry_price,
                "box_top": box_top,
                "cur_price": cur_price,
                "pnl_pct": pnl_pct,
                "stop_loss": sl_price,
                "stop_loss_label": sl_label,
                "take_profit": tp_price,
                "dist_sl_pct": dist_sl_pct,
                "dist_tp_pct": dist_tp_pct,
                "status_label": status_label,
                "status_cls": status_cls,
                "traded_at": str(quote.get("traded_at", ""))[:19] if quote else "",
                "_chart_b64": chart_b64,
            }
        )

    return items


# =============================================================================
# 3. 선택 알림 발송 (.env 설정 시 텔레그램 / Gmail)
# =============================================================================
def _load_env_file(env_path: Path = ENV_FILE_PATH) -> dict[str, str]:
    env_map: dict[str, str] = {}
    if not env_path.exists():
        return env_map
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        env_map[k.strip()] = v.strip().strip('"').strip("'")
    return env_map


def send_optional_notifications(summary_text: str, env_path: Path = ENV_FILE_PATH) -> None:
    cfg = _load_env_file(env_path)
    if cfg.get("ENABLE_NOTIFICATIONS", "0") != "1":
        return

    tg_token = cfg.get("TELEGRAM_BOT_TOKEN", "")
    tg_chat = cfg.get("TELEGRAM_CHAT_ID", "")
    if tg_token and tg_chat:
        try:
            requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": summary_text[:4000]},
                timeout=8,
            )
        except Exception:
            pass

    gm_user = cfg.get("GMAIL_USER", "")
    gm_pass = cfg.get("GMAIL_APP_PASSWORD", "")
    gm_to = cfg.get("GMAIL_TO", "")
    if gm_user and gm_pass and gm_to:
        try:
            msg = EmailMessage()
            msg["Subject"] = "[weekly_box_master] 3-in-1 실시간 스캔 요약"
            msg["From"] = gm_user
            msg["To"] = gm_to
            msg.set_content(summary_text)
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
                smtp.login(gm_user, gm_pass)
                smtp.send_message(msg)
        except Exception:
            pass


# =============================================================================
# 4. PC·모바일 반응형 HTML 통합 대시보드 생성 (명세서 4·5·6장)
# =============================================================================
def _grade_key(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if s.startswith("S"):
        return "S"
    if s.startswith("A"):
        return "A"
    if s.startswith("B"):
        return "B"
    return "C"


def _grade_pill_html(raw: str) -> str:
    gk = _grade_key(raw)
    cls = {"S": "g-s", "A": "g-a", "B": "g-b", "C": "g-c"}[gk]
    star = "★ " if gk in ("S", "A") else ""
    return f'<span class="grade-pill {cls}">{star}{gk}등급</span>'


def _render_holdings_section(holdings: list[dict]) -> str:
    if not holdings:
        return (
            '<section class="panel holdings-empty-panel" id="holdingsSec">'
            '<div class="holdings-empty">'
            '<strong>보유 종목 실시간 감시 (holdings.csv)</strong> · '
            '현재 등록된 보유 종목이 없습니다. 프로젝트 루트의 <code>holdings.csv</code>에 매수 종목을 입력하면 '
            '실시간 익절(+40%)·손절 상태 배지와 주봉 차트가 최상단에 자동 표시됩니다.'
            "</div></section>"
        )

    cards_html: list[str] = []
    for h in holdings:
        code = html_lib.escape(h["code"])
        name = html_lib.escape(h["name"])
        mkt = html_lib.escape(h["market"])
        strat = html_lib.escape(h["strategy_label"])
        status_lbl = html_lib.escape(h["status_label"])
        status_cls = h["status_cls"]
        pnl_cls = "up" if h["pnl_pct"] >= 0 else "down"
        chart_b64 = h.get("_chart_b64", "")
        chart_block = (
            f'<details class="chart-details hold-chart" open>'
            f'<summary>보유 종목 주봉 차트 · {name} ({code}) (기본 펼침 · 최근 260주 · 박스상단(45,2) / MA120·EMA224 / 매수신호)</summary>'
            f'<div class="chart-img-wrap"><img src="{chart_b64}" alt="{name} 보유 주봉 차트" /></div>'
            f"</details>"
            if chart_b64
            else ""
        )
        cards_html.append(
            f'<div class="hold-card {status_cls}">'
            f'  <div class="hold-top">'
            f'    <div>'
            f'      <a class="hold-name" href="https://finance.naver.com/item/main.naver?code={code}" target="_blank" rel="noopener">{name}</a>'
            f'      <span class="hold-code">{code}{(" · " + mkt) if mkt else ""}</span>'
            f'      <span class="hold-strat">{strat}</span>'
            f'    </div>'
            f'    <span class="hold-badge {status_cls}">{status_lbl}</span>'
            f'  </div>'
            f'  <div class="hold-metrics">'
            f'    <div><span class="hm-lbl">현재가</span><strong class="{pnl_cls}">{h["cur_price"]:,.0f}원 ({h["pnl_pct"]:+.2f}%)</strong></div>'
            f'    <div><span class="hm-lbl">매수가 ({html_lib.escape(h["entry_date"])})</span><strong>{h["entry_price"]:,.0f}원</strong></div>'
            f'    <div><span class="hm-lbl">박스상단</span><strong>{h["box_top"]:,.0f}원</strong></div>'
            f'    <div><span class="hm-lbl">{html_lib.escape(h["stop_loss_label"])}</span><strong class="sl">{h["stop_loss"]:,.0f}원 (여유 {h["dist_sl_pct"]:+.1f}%)</strong></div>'
            f'    <div><span class="hm-lbl">목표 익절(+40%)</span><strong class="tp">{h["take_profit"]:,.0f}원 (잔여 {h["dist_tp_pct"]:+.1f}%)</strong></div>'
            f'  </div>'
            f'  {chart_block}'
            f'</div>'
        )

    return (
        f'<section class="panel holdings-panel" id="holdingsSec">'
        f'  <div class="sec-head">'
        f'    <h2 class="sec-title">'
        f'      <span class="sec-pill pill-hold">보유 감시</span>'
        f'      보유 종목 실시간 익절(+40%) · 손절 감시 ({len(holdings)}종목)'
        f'    </h2>'
        f'    <span class="sl-tag">holdings.csv 연동 · 전략별 자동 손절선</span>'
        f'  </div>'
        f'  <div class="hold-list">{"".join(cards_html)}</div>'
        f'</section>'
    )


def _build_sa_spotlight_section1(df: pd.DataFrame, price_col: str) -> str:
    if df is None or df.empty:
        return ""
    sa = df[df["등급"].map(_grade_key).isin(["S", "A"])]
    if sa.empty:
        return ""
    cards = []
    for _, r in sa.head(6).iterrows():
        gk = _grade_key(r["등급"])
        px = float(r.get(price_col, r.get("현재가", 0)) or 0)
        nm = html_lib.escape(str(r.get("종목명(코드)", "")))
        sc = int(r.get("종합신뢰도", 0))
        theme = html_lib.escape(str(r.get("소속 주요테마", "-")))
        sl = float(r.get("1차 손절가", 0) or 0)
        tp = float(r.get("목표 익절가", 0) or 0)
        warn = (
            f'<span class="bad-tag">{html_lib.escape(str(r["악재경고"]))}</span> '
            if str(r.get("악재경고", "")).strip()
            else ""
        )
        cards.append(
            f'<div class="sa-card sa-{gk.lower()}">'
            f'<div class="sa-top">{_grade_pill_html(gk)} <span class="sa-score">{sc}점</span></div>'
            f'<div class="sa-name">{warn}{nm}</div>'
            f'<div class="sa-meta">현재가 {px:,.0f}원 · 손절 {sl:,.0f}원 · 목표 {tp:,.0f}원</div>'
            f'<div class="sa-sub">테마: {theme}</div>'
            f"</div>"
        )
    return (
        f'<div class="sa-box">'
        f'<div class="sa-title">★ S·A등급 핵심 우선 관심 ({len(sa)}종목)</div>'
        f'<div class="sa-grid">{"".join(cards)}</div>'
        f"</div>"
    )


def _build_sa_spotlight_pullback(df: pd.DataFrame, sl_col: str, sl_short: str) -> str:
    if df is None or df.empty:
        return ""
    sa = df[df["grade"].isin(["S", "A"])]
    if sa.empty:
        return ""
    cards = []
    for _, r in sa.head(6).iterrows():
        gk = str(r["grade"])
        nm = html_lib.escape(str(r["name"]))
        code = html_lib.escape(str(r["ticker"]))
        sc = int(r["pullback_score"])
        cur = float(r["close"])
        sl = float(r[sl_col])
        tp = float(r["target_price_40"])
        reasons = html_lib.escape(str(r.get("score_reasons", "")))
        cards.append(
            f'<div class="sa-card sa-{gk.lower()}">'
            f'<div class="sa-top">{_grade_pill_html(gk)} <span class="sa-score">{sc}점</span></div>'
            f'<div class="sa-name">{nm} ({code})</div>'
            f'<div class="sa-meta">현재가 {cur:,.0f}원 · {sl_short} {sl:,.0f}원 · 목표 {tp:,.0f}원</div>'
            f'<div class="sa-sub">{reasons}</div>'
            f"</div>"
        )
    return (
        f'<div class="sa-box">'
        f'<div class="sa-title">★ S·A등급 핵심 우선 관심 ({len(sa)}종목)</div>'
        f'<div class="sa-grid">{"".join(cards)}</div>'
        f"</div>"
    )


def _render_section1_table(
    df: pd.DataFrame,
    price_col: str,
    empty_msg: str,
    *,
    include_hold: bool = False,
    default_collapse_all: bool = False,
) -> str:
    if df is None or df.empty:
        return f'<div class="empty-box">{html_lib.escape(empty_msg)}</div>'

    extra_th = "<th>보류사유</th>" if include_hold else ""
    col_cnt = 13 if include_hold else 12
    body_html: list[str] = []

    for idx, (_, r) in enumerate(df.iterrows(), start=1):
        gk = _grade_key(r.get("등급", ""))
        is_sa = gk in ("S", "A")
        row_cls = (
            f' class="row-sa row-sa-{gk.lower()}" data-grade="{gk}"'
            if is_sa
            else f' data-grade="{gk}"'
        )
        code = str(r.get("code", "")).zfill(6)
        nm_only = str(r.get("name", ""))
        mkt = str(r.get("시장", ""))
        stock_html = (
            f'<a href="https://finance.naver.com/item/main.naver?code={code}" target="_blank" rel="noopener">'
            f"{html_lib.escape(nm_only)}</a>"
            f'<div class="sub">{code} · {html_lib.escape(mkt)}</div>'
        )

        tot = r.get("종합신뢰도", "-")
        c85 = r.get("차트점수(85)", "-")
        nt15 = html_lib.escape(str(r.get("뉴스·테마(15)", "-")))
        theme = html_lib.escape(str(r.get("소속 주요테마", "-")))
        news_cnt = html_lib.escape(str(r.get("최근14일 뉴스건수", "0건")))
        summary = html_lib.escape(str(r.get("핵심 근거 / 대표 뉴스 헤드라인", "")))
        summary = re.sub(r"(\[악재주의[^\]]*\])", r'<span class="bad-tag">\1</span>', summary)

        cur_px = float(r.get(price_col, r.get("현재가", 0)) or 0)
        bt = float(r.get("박스상단", 0) or 0)
        sl = float(r.get("1차 손절가", 0) or 0)
        tp = float(r.get("목표 익절가", 0) or 0)
        vol = int(float(r.get("당일 누적거래량", 0) or 0))
        soft = r.get("Soft Score", "-")
        ma_align = html_lib.escape(str(r.get("120/224주 배열", "-")))
        t2_mult = r.get("2봉전 거래량 배수", np.nan)
        t2_str = f"{float(t2_mult):.2f}x" if pd.notna(t2_mult) else "-"
        hold_td = (
            f'<td class="reason-cell">{html_lib.escape(str(r.get("보류사유", "")))}</td>'
            if include_hold
            else ""
        )

        body_html.append(
            f"<tr{row_cls}>"
            f'<td class="num">{idx}</td>'
            f'<td class="ctr">{_grade_pill_html(gk)}</td>'
            f'<td class="num bold">{tot}점<div class="sub">차트 {c85} · {nt15}</div></td>'
            f'<td class="stock-cell">{stock_html}</td>'
            f'<td class="reason-cell">{theme}<div class="sub">14일 뉴스 {news_cnt}</div></td>'
            f'<td class="num up">{cur_px:,.0f}원<div class="sub">Soft {soft} · 2봉 {t2_str}</div></td>'
            f'<td class="num">{bt:,.0f}원</td>'
            f'<td class="num sl">{sl:,.0f}원</td>'
            f'<td class="num tp">{tp:,.0f}원</td>'
            f'<td class="num">{vol:,}</td>'
            f'<td class="ctr"><div class="sub">{ma_align}</div></td>'
            f'<td class="reason-cell">{summary}</td>'
            f"{hold_td}"
            f"</tr>"
        )

        chart_b64 = str(r.get("_chart_b64") or "")
        if chart_b64:
            auto_open = is_sa and not default_collapse_all
            open_attr = " open" if auto_open else ""
            hint = "S·A등급 기본 펼침" if auto_open else "클릭하여 주봉 차트 펼치기"
            nm_esc = html_lib.escape(f"{nm_only} ({code})")
            body_html.append(
                f'<tr class="chart-row" data-grade="{gk}"><td colspan="{col_cnt}" class="chart-cell">'
                f'<div class="chart-sticky">'
                f'<details class="chart-details"{open_attr}>'
                f'<summary>주봉 차트 · {nm_esc} (최근 260주 · 박스상단(45,2) / MA120·EMA224 / 매수신호 · {hint})</summary>'
                f'<div class="chart-img-wrap"><img src="{chart_b64}" alt="{nm_esc} 주봉 차트" loading="lazy" /></div>'
                f"</details></div></td></tr>"
            )

    return f"""
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>순위</th><th>등급</th><th>종합신뢰도</th><th>종목명(코드)</th>
            <th>소속 주요테마</th><th>{html_lib.escape(price_col)}</th><th>박스상단</th>
            <th>1차 손절(-15%)</th><th>목표가(+40%)</th><th>당일 거래량</th>
            <th>120/224주</th><th>핵심 근거 / 대표 뉴스 헤드라인</th>{extra_th}
          </tr>
        </thead>
        <tbody>{"".join(body_html)}</tbody>
      </table>
    </div>
    """


def _render_pullback_table(
    df: pd.DataFrame,
    sl_col: str,
    sl_header: str,
    empty_msg: str,
    *,
    include_hold: bool = False,
    default_collapse_all: bool = False,
) -> str:
    if df is None or df.empty:
        return f'<div class="empty-box">{html_lib.escape(empty_msg)}</div>'

    extra_th = "<th>보류사유</th>" if include_hold else ""
    col_cnt = 14 if include_hold else 13
    rows_html: list[str] = []

    for rank, (_, r) in enumerate(df.iterrows(), start=1):
        gk = str(r["grade"])
        is_sa = gk in ("S", "A")
        row_cls = (
            f' class="row-sa row-sa-{gk.lower()}" data-grade="{gk}"'
            if is_sa
            else f' data-grade="{gk}"'
        )
        code = html_lib.escape(str(r["ticker"]))
        name = html_lib.escape(str(r["name"]))
        mkt = html_lib.escape(str(r["market"]))
        ed_str = pd.Timestamp(r["entry_date"]).strftime("%Y-%m-%d")
        ec = float(r["entry_close"])
        bt = float(r["box_top"])
        cur = float(r["close"])
        body = float(r["body_pct"]) * 100.0
        chg = float(r["chg_pct"]) * 100.0 if pd.notna(r["chg_pct"]) else body
        dist_e = float(r["dist_from_entry_pct"]) * 100.0
        dist_b = float(r["dist_from_box_top_pct"]) * 100.0
        sl = float(r[sl_col])
        sl_gap = (sl / cur - 1.0) * 100.0 if cur > 0 else 0.0
        tp = float(r["target_price_40"])
        vol = int(r["volume"])
        score = int(r["pullback_score"])
        reasons = html_lib.escape(str(r.get("score_reasons", "")))
        hold_td = (
            f'<td class="reason-cell">{html_lib.escape(str(r.get("hold_reason", "")))}</td>'
            if include_hold
            else ""
        )

        rows_html.append(
            f"<tr{row_cls}>"
            f'<td class="num">{rank}</td>'
            f'<td class="ctr">{_grade_pill_html(gk)}</td>'
            f'<td class="num bold">{score}점</td>'
            f'<td class="stock-cell">'
            f'<a href="https://finance.naver.com/item/main.naver?code={code}" target="_blank" rel="noopener">{name}</a>'
            f'<div class="sub">{code} · {mkt}</div></td>'
            f'<td class="num">{ec:,.0f}원<div class="sub">{ed_str}</div></td>'
            f'<td class="num">{bt:,.0f}원</td>'
            f'<td class="num up">{cur:,.0f}원<div class="sub">양봉 +{body:.1f}% ({chg:+.1f}%)</div></td>'
            f'<td class="num {"down" if dist_e < 0 else "up"}">{dist_e:+.2f}%</td>'
            f'<td class="num">{dist_b:+.2f}%</td>'
            f'<td class="num sl">{sl:,.0f}원<div class="sub">{sl_gap:.1f}%</div></td>'
            f'<td class="num tp">{tp:,.0f}원</td>'
            f'<td class="num">{vol:,}</td>'
            f'<td class="reason-cell">{reasons}</td>'
            f"{hold_td}"
            f"</tr>"
        )

        chart_b64 = str(r.get("_chart_b64") or "") if "_chart_b64" in r.index else ""
        if chart_b64:
            auto_open = is_sa and not default_collapse_all
            open_attr = " open" if auto_open else ""
            hint = "S·A등급 기본 펼침" if auto_open else "클릭하여 주봉 차트 펼치기"
            rows_html.append(
                f'<tr class="chart-row" data-grade="{gk}"><td colspan="{col_cnt}" class="chart-cell">'
                f'<div class="chart-sticky">'
                f'<details class="chart-details"{open_attr}>'
                f'<summary>주봉 차트 · {name} ({code}) (최근 260주 · 박스상단(45,2) / MA120·EMA224 / 매수신호 · {hint})</summary>'
                f'<div class="chart-img-wrap"><img src="{chart_b64}" alt="{name} 주봉 차트" loading="lazy" /></div>'
                f"</details></div></td></tr>"
            )

    return f"""
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>순위</th><th>등급</th><th>신뢰도</th><th>종목명(코드)</th>
            <th>1차 주봉 매수</th><th>박스상단(지지)</th><th>현재가(양봉)</th>
            <th>매수가 괴리</th><th>상단 여유</th><th>{html_lib.escape(sl_header)}</th>
            <th>목표가(+40%)</th><th>당일 거래량</th><th>핵심 근거</th>{extra_th}
          </tr>
        </thead>
        <tbody>{"".join(rows_html)}</tbody>
      </table>
    </div>
    """


def build_master_dashboard_html(
    *,
    regime: dict[str, dict],
    weekday_info: dict[str, object],
    holdings: list[dict],
    sec1_res: dict,
    pb_res: dict,
    strict: bool,
    ignore_regime: bool,
    min_soft_score: int,
    run_ts_str: str,
    elapsed_sec: float,
    watch_mode: bool = False,
    watch_interval_min: int = 10,
) -> str:
    as_of_str = pd.Timestamp(pb_res["as_of"]).strftime("%Y-%m-%d")

    s1_buy: pd.DataFrame = sec1_res["buy_df"]
    s1_watch: pd.DataFrame = sec1_res["watch_df"]
    s1_ref: pd.DataFrame = sec1_res["ref_df"]
    price_col: str = sec1_res["price_col"]

    d_main: pd.DataFrame = pb_res["daily_main"]
    d_cand: pd.DataFrame = pb_res["daily_cand"]
    d_ref: pd.DataFrame = pb_res["daily_ref"]
    w_main: pd.DataFrame = pb_res["weekly_main"]
    w_cand: pd.DataFrame = pb_res["weekly_cand"]
    w_ref: pd.DataFrame = pb_res["weekly_ref"]

    sa_1 = int(s1_buy["등급"].map(_grade_key).isin(["S", "A"]).sum()) if not s1_buy.empty else 0
    sa_2 = int(d_main["grade"].isin(["S", "A"]).sum()) if not d_main.empty else 0
    sa_3 = int(w_main["grade"].isin(["S", "A"]).sum()) if not w_main.empty else 0

    refresh_sec = max(60, int(watch_interval_min) * 60)
    meta_refresh = (
        f'<meta http-equiv="refresh" content="{refresh_sec}">'
        if watch_mode
        else ""
    )
    watch_pill = (
        f'<span class="watch-pill">● 장중 자동 갱신 ({watch_interval_min}분 간격 · {refresh_sec}초 리프레시)</span>'
        if watch_mode
        else ""
    )

    def _regime_card(mkt: str) -> str:
        info = regime[mkt]
        is_bull = bool(info.get("is_bull", info.get("bull", False)))
        cls = "badge-bull" if is_bull else "badge-bear"
        status_txt = "진입 가능 (20주선 상회)" if is_bull else "진입 금지 경고 (20주선 하회 · 신규 매수 차단)"
        ts_meta = f' · {html_lib.escape(str(info.get("traded_at", "")))}' if info.get("traded_at") else ""
        return (
            f'<div class="regime-card {cls}">'
            f'<div class="regime-mkt"><span>{mkt}</span><span class="regime-src">{html_lib.escape(str(info.get("source", "LIVE")))}{ts_meta}</span></div>'
            f'<div class="regime-val">{info["close"]:,.2f} '
            f'<span class="regime-gap">({info["gap_pct"]:+.2f}% vs 20주선 {info["sma20"]:,.2f})</span></div>'
            f'<div class="regime-status">{status_txt}</div>'
            f"</div>"
        )

    s1_watch_html = (
        f'<h3 class="sub-h3">거래량 돌파 예상 후보 ({len(s1_watch)}종목 · 55,000~69,999주)</h3>'
        + _render_section1_table(s1_watch, price_col, "")
        if not s1_watch.empty
        else ""
    )
    s1_ref_html = (
        f'<details class="ref-details"><summary>참고: 국면 보류 / 조건 미달 종목 ({len(s1_ref)}종목 · 차트 내장)</summary>'
        + _render_section1_table(
            s1_ref, price_col, "", include_hold=True, default_collapse_all=True
        )
        + "</details>"
        if not s1_ref.empty
        else ""
    )

    d_cand_html = (
        f'<h3 class="sub-h3">거래량 돌파 예상 후보 ({len(d_cand)}종목 · 55,000~69,999주)</h3>'
        + _render_pullback_table(d_cand, "stop_loss_10", "1차 손절(max 상단,-10%)", "")
        if not d_cand.empty
        else ""
    )
    d_ref_html = (
        f'<details class="ref-details"><summary>참고: 국면 보류 종목 ({len(d_ref)}종목 · 차트 내장)</summary>'
        + _render_pullback_table(
            d_ref,
            "stop_loss_10",
            "1차 손절(max 상단,-10%)",
            "",
            include_hold=True,
            default_collapse_all=True,
        )
        + "</details>"
        if not d_ref.empty
        else ""
    )

    w_cand_html = (
        f'<h3 class="sub-h3">거래량 돌파 예상 후보 ({len(w_cand)}종목 · 55,000~69,999주)</h3>'
        + _render_pullback_table(w_cand, "stop_loss_box", "1차 손절(박스상단 단독)", "")
        if not w_cand.empty
        else ""
    )
    w_ref_html = (
        f'<details class="ref-details"><summary>참고: 국면 보류 종목 ({len(w_ref)}종목 · 차트 내장)</summary>'
        + _render_pullback_table(
            w_ref,
            "stop_loss_box",
            "1차 손절(박스상단 단독)",
            "",
            include_hold=True,
            default_collapse_all=True,
        )
        + "</details>"
        if not w_ref.empty
        else ""
    )

    all_excl = list(sec1_res.get("excluded_live", [])) + list(pb_res.get("excluded_live", []))
    excl_dedup = {x["code"]: x for x in all_excl}.values()
    excl_html = ""
    if all_excl:
        excl_items = ", ".join(
            f"{html_lib.escape(x['name'])}({html_lib.escape(x['code'])}: {html_lib.escape(','.join(x['reasons']))})"
            for x in excl_dedup
        )
        excl_html = (
            f'<div class="excl-box"><strong>실시간 2차 제외종목 차단 ({len(list(excl_dedup))}건):</strong> '
            f"{excl_items}</div>"
        )

    zone_txt = "엄격 모드" if strict else "확장 모드(재돌파 포함)"
    regime_mode_txt = "국면 필터 해제(--ignore-regime)" if ignore_regime else "20주선 국면 필터 적용"

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
{meta_refresh}
<title>주봉 박스상단 3-in-1 실시간 통합 마스터 대시보드 ({as_of_str})</title>
<style>
  :root {{
    --bg: #0b1220; --panel: #131c2e; --panel2: #0f1728; --border: #24324d;
    --text: #e6edf7; --muted: #8fa3bf; --up: #ff5c72; --down: #4da3ff;
    --bull: #16a34a; --bear: #dc2626; --accent: #38bdf8;
    --gold: #facc15; --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 18px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1560px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }}
  h1 {{ margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }}
  .meta {{ color: var(--muted); font-size: 0.84rem; margin-top: 5px; }}
  .watch-pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px;
    background: rgba(22, 163, 74, 0.2); border: 1px solid #22c55e; color: #86efac;
    font-size: 0.8rem; font-weight: 700;
  }}

  .day-banner {{
    border-radius: 10px; padding: 11px 16px; margin-bottom: 14px; font-weight: 700; font-size: 0.92rem;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
  }}
  .day-banner-fri {{ background: linear-gradient(90deg, rgba(22,163,74,0.22), rgba(56,189,248,0.16)); border: 1px solid #22c55e; color: #bbf7d0; }}
  .day-banner-mon-thu {{ background: linear-gradient(90deg, rgba(245,158,11,0.18), rgba(56,189,248,0.14)); border: 1px solid #f59e0b; color: #fde68a; }}
  .day-banner-wknd {{ background: rgba(148,163,184,0.14); border: 1px solid #64748b; color: #cbd5e1; }}

  .day-badge {{ font-size: 0.76rem; padding: 3px 9px; border-radius: 999px; font-weight: 700; }}
  .day-confirm {{ background: rgba(22, 163, 74, 0.24); color: #86efac; border: 1px solid #22c55e; }}
  .day-action {{ background: rgba(14, 165, 233, 0.24); color: #7dd3fc; border: 1px solid #0ea5e9; }}
  .day-prelim {{ background: rgba(245, 158, 11, 0.20); color: #fde68a; border: 1px solid #f59e0b; }}
  .day-weekend {{ background: rgba(148, 163, 184, 0.20); color: #cbd5e1; border: 1px solid #64748b; }}

  .regime-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .regime-card {{ background: var(--panel); border: 1px solid var(--border); border-left: 5px solid var(--accent); border-radius: 10px; padding: 13px 16px; }}
  .badge-bull {{ border-left-color: var(--bull); }}
  .badge-bear {{ border-left-color: var(--bear); }}
  .regime-mkt {{ font-weight: 700; font-size: 0.96rem; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .regime-src {{ font-size: 0.72rem; padding: 2px 7px; border-radius: 5px; background: #1f2d47; color: var(--muted); font-weight: 500; }}
  .regime-val {{ font-size: 1.22rem; font-weight: 700; margin-top: 4px; }}
  .regime-gap {{ font-size: 0.82rem; font-weight: 400; color: var(--muted); }}
  .regime-status {{ font-size: 0.86rem; margin-top: 4px; font-weight: 700; }}
  .badge-bull .regime-status {{ color: #4ade80; }}
  .badge-bear .regime-status {{ color: #f87171; }}

  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 14px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; }}
  .kpi-lbl {{ font-size: 0.78rem; color: var(--muted); }}
  .kpi-val {{ font-size: 1.28rem; font-weight: 700; margin-top: 2px; }}
  .kpi-sub {{ font-size: 0.76rem; color: var(--gold); margin-top: 2px; }}

  .holdings-empty-panel {{ padding: 12px 16px; }}
  .holdings-empty {{ font-size: 0.84rem; color: var(--muted); }}
  .holdings-empty code {{ background: #1e293b; color: #93c5fd; padding: 1px 6px; border-radius: 4px; }}
  .hold-list {{ display: flex; flex-direction: column; gap: 12px; }}
  .hold-card {{ background: var(--panel2); border: 1px solid var(--border); border-left: 5px solid #64748b; border-radius: 10px; padding: 12px 14px; }}
  .hold-card.hold-tp {{ border-left-color: #22c55e; }}
  .hold-card.hold-sl {{ border-left-color: #ef4444; }}
  .hold-card.hold-warn {{ border-left-color: #f97316; }}
  .hold-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .hold-name {{ color: var(--accent); text-decoration: none; font-weight: 700; font-size: 1.02rem; }}
  .hold-name:hover {{ text-decoration: underline; }}
  .hold-code {{ color: var(--muted); font-size: 0.82rem; margin-left: 6px; }}
  .hold-strat {{ font-size: 0.75rem; color: #cbd5e1; background: #1e293b; padding: 2px 7px; border-radius: 5px; margin-left: 6px; }}
  .hold-badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
  .hold-badge.hold-tp {{ background: rgba(22, 163, 74, 0.25); color: #86efac; border: 1px solid #22c55e; }}
  .hold-badge.hold-sl {{ background: rgba(220, 38, 38, 0.28); color: #fecaca; border: 1px solid #ef4444; }}
  .hold-badge.hold-warn {{ background: rgba(234, 88, 12, 0.28); color: #fed7aa; border: 1px solid #f97316; }}
  .hold-badge.hold-ok {{ background: rgba(148, 163, 184, 0.20); color: #cbd5e1; border: 1px solid #64748b; }}
  .hold-metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 8px; margin-bottom: 8px; font-size: 0.85rem; }}
  .hm-lbl {{ display: block; font-size: 0.73rem; color: var(--muted); }}
  .hold-chart {{ margin-top: 6px; }}

  .toolbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 14px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab-btn, .filter-btn {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 8px 13px; border-radius: 8px; cursor: pointer; font-size: 0.84rem; font-weight: 600;
    transition: background 0.15s, border-color 0.15s;
  }}
  .tab-btn:hover, .filter-btn:hover {{ border-color: var(--accent); }}
  .tab-btn.active {{ background: #1d4ed8; border-color: #3b82f6; color: #fff; }}
  .filter-btn.active {{ background: rgba(234, 179, 8, 0.22); border-color: #eab308; color: #fde047; }}

  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .panel.hidden {{ display: none; }}
  .sec-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }}
  .sec-title {{ margin: 0; font-size: 1.06rem; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .sec-pill {{ font-size: 0.74rem; padding: 3px 9px; border-radius: 999px; font-weight: 700; }}
  .pill-hold {{ background: rgba(244, 114, 182, 0.2); color: #fbcfe8; border: 1px solid #ec4899; }}
  .pill-1 {{ background: rgba(167, 139, 250, 0.2); color: #c4b5fd; border: 1px solid #7c3aed; }}
  .pill-2 {{ background: rgba(56, 189, 248, 0.18); color: #7dd3fc; border: 1px solid #0284c7; }}
  .pill-3 {{ background: rgba(74, 222, 128, 0.16); color: #86efac; border: 1px solid #16a34a; }}
  .sl-tag {{ font-size: 0.78rem; color: #fbbf24; background: rgba(251, 191, 36, 0.12); border: 1px solid rgba(251, 191, 36, 0.35); padding: 3px 9px; border-radius: 6px; font-weight: 600; }}

  .sa-box {{ background: linear-gradient(135deg, rgba(234,179,8,0.10), rgba(56,189,248,0.08)); border: 1px solid rgba(250,204,21,0.35); border-radius: 10px; padding: 12px; margin-bottom: 12px; }}
  .sa-title {{ font-size: 0.86rem; font-weight: 700; color: #fde047; margin-bottom: 8px; }}
  .sa-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; }}
  .sa-card {{ background: rgba(15,23,40,0.85); border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: 8px; padding: 9px 11px; }}
  .sa-card.sa-s {{ border-left-color: #eab308; }}
  .sa-card.sa-a {{ border-left-color: #38bdf8; }}
  .sa-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
  .sa-score {{ font-weight: 700; font-size: 0.86rem; color: #fde047; }}
  .sa-name {{ font-weight: 700; font-size: 0.92rem; }}
  .sa-meta {{ font-size: 0.78rem; color: #cbd5e1; margin-top: 2px; }}
  .sa-sub {{ font-size: 0.74rem; color: var(--muted); margin-top: 2px; }}

  .table-wrap {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; min-width: 1020px; }}
  th, td {{ padding: 9px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ text-align: center; color: var(--muted); font-weight: 600; background: var(--panel2); }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.06); }}
  tr.row-sa-s td {{ background: rgba(234, 179, 8, 0.08); }}
  tr.row-sa-s td:first-child {{ border-left: 3px solid #eab308; }}
  tr.row-sa-a td {{ background: rgba(56, 189, 248, 0.06); }}
  tr.row-sa-a td:first-child {{ border-left: 3px solid #38bdf8; }}
  tr.sa-hidden {{ display: none; }}

  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .ctr {{ text-align: center; }}
  .bold {{ font-weight: 700; }}
  .stock-cell a {{ color: var(--accent); text-decoration: none; font-weight: 700; }}
  .stock-cell a:hover {{ text-decoration: underline; }}
  .sub {{ font-size: 0.74rem; color: var(--muted); margin-top: 2px; }}
  .up {{ color: var(--up); font-weight: 600; }}
  .down {{ color: var(--down); font-weight: 600; }}
  .sl {{ color: #fbbf24; font-weight: 600; }}
  .tp {{ color: #4ade80; font-weight: 600; }}
  .reason-cell {{ white-space: normal; min-width: 170px; max-width: 320px; font-size: 0.79rem; color: #cbd5e1; }}
  .empty-box {{ text-align: center; padding: 24px 12px; color: var(--muted); background: var(--panel2); border-radius: 8px; font-size: 0.86rem; }}
  .excl-box {{ margin-top: 12px; background: rgba(234, 88, 12, 0.14); border: 1px solid rgba(251, 146, 60, 0.45); color: #fed7aa; padding: 10px 14px; border-radius: 8px; font-size: 0.8rem; }}
  .sub-h3 {{ font-size: 0.92rem; margin: 16px 0 8px 0; color: #cbd5e1; }}
  .ref-details {{ margin-top: 12px; }}
  .ref-details summary {{ cursor: pointer; font-size: 0.84rem; color: #93c5fd; padding: 6px 0; font-weight: 600; }}
  .grade-pill {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; }}
  .g-s {{ background: rgba(234, 179, 8, 0.24); color: #fde047; border: 1px solid #eab308; }}
  .g-a {{ background: rgba(56, 189, 248, 0.22); color: #7dd3fc; border: 1px solid #0284c7; }}
  .g-b {{ background: rgba(74, 222, 128, 0.16); color: #4ade80; border: 1px solid #16a34a; }}
  .g-c {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid #475569; }}
  .bad-tag {{ background: #991b1b; color: #fecaca; font-weight: 700; padding: 1px 5px; border-radius: 4px; font-size: 0.75rem; }}
  tr.chart-row td.chart-cell {{ background: #0d1526; padding: 8px 10px 14px 10px; text-align: left; white-space: normal; }}
  .chart-sticky {{ position: sticky; left: 0; max-width: min(100%, calc(100vw - 44px)); }}
  .chart-details summary {{ cursor: pointer; font-size: 0.82rem; font-weight: 700; color: #93c5fd; padding: 6px 10px; border-radius: 7px; background: #162238; border: 1px solid #2a3c5e; display: inline-block; }}
  .chart-details summary:hover {{ background: #1e2f4d; }}
  .chart-img-wrap {{ margin-top: 8px; }}
  .chart-img-wrap img {{ width: 100%; max-width: 1080px; height: auto; display: block; border-radius: 9px; border: 1px solid #334155; background: #ffffff; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.76rem; margin-top: 14px; }}

  @media (max-width: 768px) {{
    body {{ padding: 10px; }}
    h1 {{ font-size: 1.15rem; }}
    .panel {{ padding: 12px; }}
    .tab-btn, .filter-btn {{ padding: 7px 10px; font-size: 0.78rem; }}
    .chart-sticky {{ max-width: calc(100vw - 26px); }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>주봉 박스상단 3-in-1 실시간 통합 마스터 대시보드</h1>
      <div class="meta">기준일 {as_of_str} · 생성시각 {run_ts_str} (KST) · 소요 {elapsed_sec:.1f}s · {regime_mode_txt} · 눌림 {zone_txt} · Soft Score ≥ {min_soft_score}</div>
    </div>
    {watch_pill}
  </header>

  <div class="day-banner {weekday_info['header_cls']}">
    <span>{html_lib.escape(str(weekday_info['header_text']))}</span>
    <span style="font-size:0.78rem;opacity:0.9;">키움 원본 수식(기간=45, R=2) · 대상변경 16개 제외 이중 필터</span>
  </div>

  <div class="regime-grid">
    {_regime_card("KOSPI")}
    {_regime_card("KOSDAQ")}
  </div>

  {_render_holdings_section(holdings)}

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">섹션 1 · 1차 주봉 돌파 (신규)</div>
      <div class="kpi-val">{len(s1_buy)}종목</div>
      <div class="kpi-sub">★ S·A등급 {sa_1}종목 · 예상후보 {len(s1_watch)} · 보류 {len(s1_ref)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">섹션 2 · 일봉 눌림 반등 (모드 A)</div>
      <div class="kpi-val">{len(d_main)}종목</div>
      <div class="kpi-sub">★ S·A등급 {sa_2}종목 · 예상후보 {len(d_cand)} · 보류 {len(d_ref)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">섹션 3 · 주봉 눌림 반등 (모드 B)</div>
      <div class="kpi-val">{len(w_main)}종목</div>
      <div class="kpi-sub">★ S·A등급 {sa_3}종목 · 예상후보 {len(w_cand)} · 보류 {len(w_ref)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">전체 핵심 우선 (S·A등급 합계)</div>
      <div class="kpi-val">{sa_1 + sa_2 + sa_3}종목</div>
      <div class="kpi-sub">1차 후보 {sec1_res["cand_count"]} · 최근8주 추적 {pb_res["candidate_count"]}종목</div>
    </div>
  </div>

  <div class="toolbar">
    <div class="tabs">
      <button class="tab-btn active" onclick="showSection('all', this)">전체 보기 (3개 섹션)</button>
      <button class="tab-btn" onclick="showSection('sec1', this)">섹션 1 · 1차 주봉 돌파 ({len(s1_buy)})</button>
      <button class="tab-btn" onclick="showSection('sec2', this)">섹션 2 · 일봉 눌림 모드 A ({len(d_main)})</button>
      <button class="tab-btn" onclick="showSection('sec3', this)">섹션 3 · 주봉 눌림 모드 B ({len(w_main)})</button>
    </div>
    <button class="filter-btn" id="saToggleBtn" onclick="toggleSAOnly()">★ S·A등급만 보기</button>
  </div>

  <section class="panel" id="sec1">
    <div class="sec-head">
      <h2 class="sec-title">
        <span class="sec-pill pill-1">섹션 1</span>
        기존 1차 주봉 돌파 (신규 진입 · 종합신뢰도 + 뉴스·테마·악재주의)
        <span class="day-badge {weekday_info['sec1_cls']}">{html_lib.escape(str(weekday_info['sec1_text']))}</span>
      </h2>
      <span class="sl-tag">손절: max(박스상단, -15%) · 익절: +40%</span>
    </div>
    {_build_sa_spotlight_section1(s1_buy, price_col)}
    {_render_section1_table(s1_buy, price_col, "현재 조건을 충족하는 1차 주봉 돌파 신규 진입 종목이 없습니다.")}
    {s1_watch_html}
    {s1_ref_html}
  </section>

  <section class="panel" id="sec2">
    <div class="sec-head">
      <h2 class="sec-title">
        <span class="sec-pill pill-2">섹션 2</span>
        일봉 눌림 반등 양봉 (모드 A · 1~40거래일)
        <span class="day-badge {weekday_info['sec2_cls']}">{html_lib.escape(str(weekday_info['sec2_text']))}</span>
      </h2>
      <span class="sl-tag">손절: max(박스상단, -10%) · 익절: +40%</span>
    </div>
    {_build_sa_spotlight_pullback(d_main, "stop_loss_10", "손절(-10%)")}
    {_render_pullback_table(d_main, "stop_loss_10", "1차 손절(max 상단,-10%)", "현재 조건을 충족하는 일봉 눌림 반등 양봉(모드 A) 종목이 없습니다.")}
    {d_cand_html}
    {d_ref_html}
  </section>

  <section class="panel" id="sec3">
    <div class="sec-head">
      <h2 class="sec-title">
        <span class="sec-pill pill-3">섹션 3</span>
        주봉 눌림 반등 양봉 (모드 B · 1~8주)
        <span class="day-badge {weekday_info['sec3_cls']}">{html_lib.escape(str(weekday_info['sec3_text']))}</span>
      </h2>
      <span class="sl-tag">손절: 박스상단 이탈 단독 · 익절: +40%</span>
    </div>
    {_build_sa_spotlight_pullback(w_main, "stop_loss_box", "손절(박스상단)")}
    {_render_pullback_table(w_main, "stop_loss_box", "1차 손절(박스상단 단독)", "현재 조건을 충족하는 주봉 눌림 반등 양봉(모드 B) 종목이 없습니다.")}
    {w_cand_html}
    {w_ref_html}
  </section>

  {excl_html}

  <footer>weekly_box_master 3-in-1 실시간 통합 대시보드 · 1차 주봉 돌파 + 일봉 눌림(모드 A) + 주봉 눌림(모드 B) + 보유 감시</footer>
</div>

<script>
  function showSection(target, btn) {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    ['sec1', 'sec2', 'sec3'].forEach(id => {{
      const el = document.getElementById(id);
      if (!el) return;
      if (target === 'all' || target === id) el.classList.remove('hidden');
      else el.classList.add('hidden');
    }});
  }}
  let saOnly = false;
  function toggleSAOnly() {{
    saOnly = !saOnly;
    const btn = document.getElementById('saToggleBtn');
    btn.classList.toggle('active', saOnly);
    document.querySelectorAll('tbody tr[data-grade]').forEach(tr => {{
      const g = tr.getAttribute('data-grade');
      if (saOnly && g !== 'S' && g !== 'A') tr.classList.add('sa-hidden');
      else tr.classList.remove('sa-hidden');
    }});
  }}
</script>
</body>
</html>
"""


# =============================================================================
# 5. CSV / Markdown 이력 리포트 저장 (reports/master_YYYYMMDD_HHMM.csv & .md)
# =============================================================================
def _save_archive_reports(
    *,
    stamp: str,
    run_ts_str: str,
    regime: dict[str, dict],
    weekday_info: dict[str, object],
    holdings: list[dict],
    sec1_res: dict,
    pb_res: dict,
    ignore_regime: bool,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"master_{stamp}.csv"
    md_path = reports_dir / f"master_{stamp}.md"

    price_col = sec1_res["price_col"]
    rows_csv: list[dict] = []

    for h in holdings:
        rows_csv.append(
            {
                "섹션": "보유종목",
                "구분": h["status_label"],
                "등급": h["strategy_label"],
                "점수": round(h["pnl_pct"], 2),
                "종목코드": h["code"],
                "종목명": h["name"],
                "시장": h["market"],
                "현재가": int(round(h["cur_price"])),
                "박스상단": int(round(h["box_top"])),
                "1차손절가": int(round(h["stop_loss"])),
                "목표익절가": int(round(h["take_profit"])),
                "당일거래량": "",
                "테마/근거": f"매수 {h['entry_date']} ({int(round(h['entry_price'])):,}원)",
                "악재경고": "",
                "보류사유": "",
            }
        )

    for bucket_lbl, df in (
        ("매수포착", sec1_res["buy_df"]),
        ("거래량예상(55k~69.9k)", sec1_res["watch_df"]),
        ("참고/보류", sec1_res["ref_df"]),
    ):
        if df.empty:
            continue
        for _, r in df.iterrows():
            rows_csv.append(
                {
                    "섹션": "섹션1_1차주봉돌파",
                    "구분": bucket_lbl,
                    "등급": r.get("등급", ""),
                    "점수": int(r.get("종합신뢰도", 0)),
                    "종목코드": str(r.get("code", "")).zfill(6),
                    "종목명": r.get("name", ""),
                    "시장": r.get("시장", ""),
                    "현재가": int(r.get(price_col, r.get("현재가", 0))),
                    "박스상단": int(r.get("박스상단", 0)),
                    "1차손절가": int(r.get("1차 손절가", 0)),
                    "목표익절가": int(r.get("목표 익절가", 0)),
                    "당일거래량": int(r.get("당일 누적거래량", 0)),
                    "테마/근거": f"{r.get('소속 주요테마', '')} | {r.get('핵심 근거 / 대표 뉴스 헤드라인', '')}",
                    "악재경고": r.get("악재경고", ""),
                    "보류사유": r.get("보류사유", ""),
                }
            )

    for sec_lbl, sl_col, buckets in (
        (
            "섹션2_일봉눌림모드A",
            "stop_loss_10",
            [
                ("매수포착", pb_res["daily_main"]),
                ("거래량예상(55k~69.9k)", pb_res["daily_cand"]),
                ("참고/보류", pb_res["daily_ref"]),
            ],
        ),
        (
            "섹션3_주봉눌림모드B",
            "stop_loss_box",
            [
                ("매수포착", pb_res["weekly_main"]),
                ("거래량예상(55k~69.9k)", pb_res["weekly_cand"]),
                ("참고/보류", pb_res["weekly_ref"]),
            ],
        ),
    ):
        for bucket_lbl, df in buckets:
            if df.empty:
                continue
            for _, r in df.iterrows():
                rows_csv.append(
                    {
                        "섹션": sec_lbl,
                        "구분": bucket_lbl,
                        "등급": f"{r['grade']}등급",
                        "점수": int(r["pullback_score"]),
                        "종목코드": str(r["ticker"]).zfill(6),
                        "종목명": r["name"],
                        "시장": r["market"],
                        "현재가": int(round(float(r["close"]))),
                        "박스상단": int(round(float(r["box_top"]))),
                        "1차손절가": int(round(float(r[sl_col]))),
                        "목표익절가": int(round(float(r["target_price_40"]))),
                        "당일거래량": int(round(float(r["volume"]))),
                        "테마/근거": str(r.get("score_reasons", "")),
                        "악재경고": "",
                        "보류사유": str(r.get("hold_reason", "")),
                    }
                )

    csv_cols = [
        "섹션", "구분", "등급", "점수", "종목코드", "종목명", "시장",
        "현재가", "박스상단", "1차손절가", "목표익절가", "당일거래량",
        "테마/근거", "악재경고", "보류사유",
    ]
    out_df = pd.DataFrame(rows_csv, columns=csv_cols) if rows_csv else pd.DataFrame(columns=csv_cols)
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    kospi = regime["KOSPI"]
    kosdaq = regime["KOSDAQ"]
    md_lines = [
        f"# 주봉 박스상단 3-in-1 실시간 통합 리포트 ({run_ts_str} KST)",
        "",
        f"- **요일 안내**: {weekday_info['header_text']}",
        f"- **국면 필터**: {'해제(--ignore-regime)' if ignore_regime else 'KOSPI/KOSDAQ 20주선 적용'}",
        f"- **KOSPI**: {kospi['close']:,.2f} (20주선 {kospi['sma20']:,.2f}, {kospi['gap_pct']:+.2f}%) → **{kospi['status_label']}**",
        f"- **KOSDAQ**: {kosdaq['close']:,.2f} (20주선 {kosdaq['sma20']:,.2f}, {kosdaq['gap_pct']:+.2f}%) → **{kosdaq['status_label']}**",
        "",
        f"## 보유 종목 감시 ({len(holdings)}건)",
        "",
    ]
    if holdings:
        h_tbl = pd.DataFrame(
            [
                {
                    "상태": h["status_label"],
                    "종목": f"{h['name']}({h['code']})",
                    "전략": h["strategy_label"],
                    "현재가": f"{h['cur_price']:,.0f}",
                    "수익률": f"{h['pnl_pct']:+.2f}%",
                    "손절가": f"{h['stop_loss']:,.0f}",
                    "목표가(+40%)": f"{h['take_profit']:,.0f}",
                }
                for h in holdings
            ]
        )
        md_lines.append(h_tbl.to_markdown(index=False))
    else:
        md_lines.append("> 등록된 보유 종목이 없습니다 (`holdings.csv`).")

    md_lines.extend(
        [
            "",
            f"## 섹션 1: 1차 주봉 돌파 {weekday_info['sec1_text']} (포착 {len(sec1_res['buy_df'])} / 예상 {len(sec1_res['watch_df'])} / 보류 {len(sec1_res['ref_df'])})",
            "",
        ]
    )
    if not sec1_res["buy_df"].empty:
        s1_cols = [c for c in ["순위", "등급", "종합신뢰도", "종목명(코드)", "소속 주요테마", price_col, "박스상단", "1차 손절가", "목표 익절가", "당일 누적거래량", "핵심 근거 / 대표 뉴스 헤드라인"] if c in sec1_res["buy_df"].columns]
        md_lines.append(sec1_res["buy_df"][s1_cols].to_markdown(index=False))
    else:
        md_lines.append("> 현재 매수 포착 종목 없음.")

    md_lines.extend(
        [
            "",
            f"## 섹션 2: 일봉 눌림 반등 모드 A {weekday_info['sec2_text']} (포착 {len(pb_res['daily_main'])} / 예상 {len(pb_res['daily_cand'])} / 보류 {len(pb_res['daily_ref'])})",
            "",
        ]
    )
    if not pb_res["daily_main"].empty:
        d_cols = ["grade", "pullback_score", "name", "ticker", "close", "box_top", "stop_loss_10", "target_price_40", "volume", "score_reasons"]
        md_lines.append(pb_res["daily_main"][d_cols].to_markdown(index=False))
    else:
        md_lines.append("> 현재 매수 포착 종목 없음.")

    md_lines.extend(
        [
            "",
            f"## 섹션 3: 주봉 눌림 반등 모드 B {weekday_info['sec3_text']} (포착 {len(pb_res['weekly_main'])} / 예상 {len(pb_res['weekly_cand'])} / 보류 {len(pb_res['weekly_ref'])})",
            "",
        ]
    )
    if not pb_res["weekly_main"].empty:
        w_cols = ["grade", "pullback_score", "name", "ticker", "close", "box_top", "stop_loss_box", "target_price_40", "volume", "score_reasons"]
        md_lines.append(pb_res["weekly_main"][w_cols].to_markdown(index=False))
    else:
        md_lines.append("> 현재 매수 포착 종목 없음.")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, md_path


# =============================================================================
# 6. 통합 실행 오케스트레이터 & --watch 루프
# =============================================================================
def run_master_dashboard_once(
    *,
    ignore_regime: bool = False,
    dry_run: bool = False,
    strict: bool = False,
    min_soft_score: int = 60,
    as_of: str | None = None,
    offline: bool = False,
    open_browser: bool = False,
    watch_mode: bool = False,
    watch_interval_min: int = 10,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
    holdings_path: Path = HOLDINGS_CSV_PATH,
    config: MasterConfig = DEFAULT_CONFIG,
) -> dict:
    t0 = time.time()
    io_workers = min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers)))
    now_kst = get_kst_now()
    now_ts = pd.Timestamp(now_kst.replace(tzinfo=None))
    today_date = now_ts.normalize()
    this_week_monday = today_date - timedelta(days=today_date.weekday())
    this_week_friday = this_week_monday + timedelta(days=4)
    last_completed_friday = this_week_friday - timedelta(days=7)

    run_ts_str = now_kst.strftime("%Y-%m-%d %H:%M:%S")
    stamp = now_kst.strftime("%Y%m%d_%H%M")
    weekday_info = get_weekday_badges(now_kst)

    print("=" * 96, flush=True)
    print(f" [weekly_box_master 3-in-1 실시간 통합 대시보드] {run_ts_str} (KST)", flush=True)
    print(f"  {weekday_info['header_text']}", flush=True)
    print("=" * 96, flush=True)

    # 1) 시장 국면 + 유니버스(당일 관리종목/유니버스 캐시) + 당일 주도테마 캐시 + 보유목록 경량 병렬 로드 (워커<=4)
    def _load_local_meta():
        return load_index_regime_cache(config=config, cache_dir=DATA_CACHE_DIR), load_holdings_csv(holdings_path)

    with ThreadPoolExecutor(max_workers=4) as init_pool:
        fut_regime = init_pool.submit(
            evaluate_live_market_regime, config=config, now_dt=now_ts, offline=offline
        )
        fut_univ = init_pool.submit(
            load_live_filtered_universe, config=config, cache_dir=DATA_CACHE_DIR, offline=offline
        )
        fut_themes = (
            init_pool.submit(fetch_naver_theme_list, cache_dir=DATA_CACHE_DIR, use_cache=True)
            if not offline
            else None
        )
        fut_local = init_pool.submit(_load_local_meta)

        regime = fut_regime.result()
        universe_df = fut_univ.result()
        regime_df, holdings_df = fut_local.result()
        if fut_themes is not None:
            fut_themes.result()

    for mkt in ("KOSPI", "KOSDAQ"):
        info = regime[mkt]
        print(
            f"  - {mkt:6s}: {info['close']:,.2f} | 20주선 {info['sma20']:,.2f} "
            f"({info['gap_pct']:+.2f}%) => [{info['status_label']}] ({info['source']})",
            flush=True,
        )

    valid_codes = set(universe_df["code"].astype(str).str.zfill(6).tolist())
    holdings_codes = (
        set(holdings_df["code"].astype(str).str.zfill(6).tolist())
        if not holdings_df.empty
        else set()
    )

    # 2) 주봉 Parquet 메타 검사 -> stale 시에만 전체 갱신, 정상 시 필수 컬럼 + 최근 520주만 저메모리 병렬 로드
    weekly_cache_path = find_latest_weekly_cache(cache_dir=DATA_CACHE_DIR)
    if weekly_cache_path is None:
        raise FileNotFoundError(f"전 종목 주봉 캐시가 없습니다: {DATA_CACHE_DIR}")
    cache_meta = get_weekly_cache_metadata(weekly_cache_path)
    max_cached_dt = cache_meta.get("max_date")

    if (
        not offline
        and max_cached_dt is not None
        and (last_completed_friday - pd.Timestamp(max_cached_dt)).days >= 7
    ):
        weekly_full, weekly_cache_path = load_weekly_universe_cache(
            config=config,
            cache_dir=DATA_CACHE_DIR,
            columns=None,
            keep_recent_weeks=None,
            max_workers=io_workers,
        )
        weekly_full = update_weekly_cache_if_stale(
            weekly_all=weekly_full,
            universe_codes=universe_df["code"].tolist(),
            last_completed_friday=last_completed_friday,
            cache_path=weekly_cache_path,
            max_workers=io_workers,
        )
        del weekly_full
        cache_meta = get_weekly_cache_metadata(weekly_cache_path)
        max_cached_dt = cache_meta.get("max_date")

    # 당주 사전후보 캐시가 모두 유효하면 후보+보유 종목만 선택 로딩 (RAM 95%+ 절감)
    s1_eval_fri = (
        (pd.Timestamp(max_cached_dt) - timedelta(days=7))
        if (offline and max_cached_dt is not None)
        else last_completed_friday
    )
    pb_eval_fri = (
        (
            pd.Timestamp(max_cached_dt).normalize()
            - timedelta(days=pd.Timestamp(max_cached_dt).normalize().weekday())
            + timedelta(days=4)
            - timedelta(days=7)
        )
        if (offline and max_cached_dt is not None)
        else last_completed_friday
    )
    cached_s1_codes = (
        load_cached_prescreen_s1_codes(s1_eval_fri, cache_meta, config=config, cache_dir=DATA_CACHE_DIR)
        if as_of is None
        else None
    )
    pb_as_of_ts = (
        pd.Timestamp(max_cached_dt).normalize()
        if (offline and max_cached_dt is not None)
        else today_date
    )
    cached_pb_codes = (
        load_cached_prescreen_pb_codes(
            pb_eval_fri,
            cache_meta,
            as_of_ts=pb_as_of_ts,
            max_lookback_weeks=config.max_lookback_weeks,
            min_soft_score=min_soft_score,
            ignore_regime=ignore_regime,
            config=config,
            cache_dir=DATA_CACHE_DIR,
        )
        if as_of is None
        else None
    )

    if cached_s1_codes is not None and cached_pb_codes is not None:
        target_codes = ((cached_s1_codes | cached_pb_codes) & valid_codes) | holdings_codes
        full_universe_loaded = False
    else:
        target_codes = valid_codes | holdings_codes
        full_universe_loaded = True

    weekly_all, weekly_cache_path = load_weekly_universe_cache(
        config=config,
        cache_dir=DATA_CACHE_DIR,
        codes=target_codes if target_codes else None,
        keep_recent_weeks=WEEKLY_RECENT_WEEKS if as_of is None else None,
        columns=WEEKLY_REQUIRED_COLS,
        max_workers=io_workers,
    )
    weekly_map = split_weekly_universe_to_map(weekly_all)
    del weekly_all

    market_map = dict(zip(universe_df["code"].astype(str).str.zfill(6), universe_df["market"]))

    # 3) 보유 종목 + 섹션 1 + 섹션 2/3 병렬 스캔
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_holdings = pool.submit(
            evaluate_holdings,
            holdings_path=holdings_path,
            weekly_map=weekly_map,
            market_map=market_map,
            now_dt=now_ts,
            offline=offline,
            config=config,
        )
        fut_sec1 = pool.submit(
            run_section1_scan,
            weekly_all=None,
            weekly_map=weekly_map,
            universe_df=universe_df,
            regime=regime,
            now_dt=now_ts,
            ignore_regime=ignore_regime,
            dry_run=dry_run,
            offline=offline,
            min_soft_score=min_soft_score,
            max_workers=io_workers,
            config=config,
            cache_dir=DATA_CACHE_DIR,
            cache_meta=cache_meta,
            weekly_cache_path=weekly_cache_path,
            full_universe_loaded=False,
        )
        fut_pb = pool.submit(
            run_pullback_scan,
            weekly_all=None,
            weekly_map=weekly_map,
            universe_df=universe_df,
            regime_df=regime_df,
            regime=regime,
            now_dt=now_ts,
            strict=strict,
            ignore_regime=ignore_regime,
            min_soft_score=min_soft_score,
            max_lookback_days=config.max_lookback_days,
            max_lookback_weeks=config.max_lookback_weeks,
            min_body_pct=config.min_body_pct,
            as_of=as_of,
            offline=offline,
            max_workers=io_workers,
            config=config,
            cache_meta=cache_meta,
            cache_dir=DATA_CACHE_DIR,
        )
        holdings = fut_holdings.result()
        sec1_res = fut_sec1.result()
        pb_res = fut_pb.result()

    elapsed = time.time() - t0

    html_doc = build_master_dashboard_html(
        regime=regime,
        weekday_info=weekday_info,
        holdings=holdings,
        sec1_res=sec1_res,
        pb_res=pb_res,
        strict=strict,
        ignore_regime=ignore_regime,
        min_soft_score=min_soft_score,
        run_ts_str=run_ts_str,
        elapsed_sec=elapsed,
        watch_mode=watch_mode,
        watch_interval_min=watch_interval_min,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    latest_html = REPORTS_DIR / "latest_master_dashboard.html"
    stamp_html = REPORTS_DIR / f"master_{stamp}.html"
    latest_html.write_text(html_doc, encoding="utf-8")
    stamp_html.write_text(html_doc, encoding="utf-8")

    csv_path, md_path = _save_archive_reports(
        stamp=stamp,
        run_ts_str=run_ts_str,
        regime=regime,
        weekday_info=weekday_info,
        holdings=holdings,
        sec1_res=sec1_res,
        pb_res=pb_res,
        ignore_regime=ignore_regime,
        reports_dir=REPORTS_DIR,
    )

    summary_line = (
        f"[마스터 대시보드 완료] 보유 {len(holdings)} | "
        f"섹션1(1차돌파) {len(sec1_res['buy_df'])}(예상 {len(sec1_res['watch_df'])}, 보류 {len(sec1_res['ref_df'])}) | "
        f"섹션2(일봉눌림) {len(pb_res['daily_main'])}(예상 {len(pb_res['daily_cand'])}, 보류 {len(pb_res['daily_ref'])}) | "
        f"섹션3(주봉눌림) {len(pb_res['weekly_main'])}(예상 {len(pb_res['weekly_cand'])}, 보류 {len(pb_res['weekly_ref'])}) | "
        f"소요 {elapsed:.1f}s"
    )
    print(summary_line, flush=True)
    print(f"  - HTML: {latest_html}", flush=True)
    print(f"  - CSV : {csv_path}", flush=True)
    print(f"  - MD  : {md_path}", flush=True)

    send_optional_notifications(f"{weekday_info['header_text']}\n{summary_line}")

    if open_browser and latest_html.exists():
        webbrowser.open(latest_html.resolve().as_uri())

    return {
        "html_path": latest_html,
        "csv_path": csv_path,
        "md_path": md_path,
        "regime": regime,
        "weekday_info": weekday_info,
        "holdings": holdings,
        "sec1_res": sec1_res,
        "pb_res": pb_res,
        "elapsed": elapsed,
    }


def _sleep_interruptible(seconds: int) -> None:
    end_t = time.time() + max(1, seconds)
    while time.time() < end_t:
        time.sleep(min(1.0, max(0.1, end_t - time.time())))


def run_watch_loop(args: argparse.Namespace) -> None:
    interval_min = max(1, int(args.interval))
    cycle = 0
    print(
        f"[장중 자동 갱신 모드 시작] 주기: {interval_min}분 | 대상 시간: 평일 09:00~15:30 KST "
        f"(종료: Ctrl+C)",
        flush=True,
    )
    try:
        while True:
            cycle += 1
            now_kst = get_kst_now()
            in_session = is_krx_market_hours(now_kst)
            if cycle == 1 or in_session or args.force_watch:
                try:
                    run_master_dashboard_once(
                        ignore_regime=args.ignore_regime,
                        dry_run=args.dry_run,
                        strict=args.strict,
                        min_soft_score=args.min_soft_score,
                        as_of=args.as_of,
                        offline=args.offline,
                        open_browser=(args.open_browser and cycle == 1),
                        watch_mode=True,
                        watch_interval_min=interval_min,
                        max_workers=args.workers,
                    )
                except Exception as exc:
                    err_path = _write_error_log(exc)
                    print(
                        f"[경고] {cycle}회차 스캔 중 일시 오류 발생 ({type(exc).__name__}: {exc}) — "
                        f"로그 기록({err_path.name}) 후 다음 주기에 재시도합니다.",
                        flush=True,
                    )
            else:
                print(
                    f"[{now_kst.strftime('%H:%M:%S')} KST] 정규장 외 시간(09:00~15:30) — "
                    f"{interval_min}분 후 재확인합니다.",
                    flush=True,
                )

            if args.max_cycles and cycle >= args.max_cycles:
                break

            next_run = datetime.fromtimestamp(time.time() + interval_min * 60, tz=KST)
            print(
                f"[대기 중] 다음 자동 갱신 예정 시각: {next_run.strftime('%Y-%m-%d %H:%M:%S')} KST",
                flush=True,
            )
            _sleep_interruptible(interval_min * 60)
    except KeyboardInterrupt:
        print("\n[장중 자동 갱신 모드 종료] 사용자 요청(Ctrl+C)으로 안전 종료했습니다.", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="주봉 박스상단 3-in-1 실시간 통합 마스터 대시보드"
    )
    parser.add_argument(
        "--ignore-regime",
        action="store_true",
        help="KOSPI/KOSDAQ 20주선 시장 국면 필터 해제",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="섹션 1 Hard Filter/점수 미달 raw_signal 종목까지 참고 섹션에 표시",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="눌림 엄격 모드 (종가<=매수가 또는 시가<매수가)",
    )
    parser.add_argument(
        "--min-soft-score",
        type=int,
        default=60,
        help="1차 주봉 돌파 최소 Soft Score (기본: 60)",
    )
    parser.add_argument(
        "--as-of",
        type=str,
        default=None,
        help="기준일 지정 (YYYY-MM-DD, 과거 검증용)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="로컬 캐시 전용 오프라인 실행",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="완료 후 기본 브라우저로 reports/latest_master_dashboard.html 자동 오픈",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="장중 주기적 자동 갱신 모드 활성화 (HTML meta refresh 자동 삽입)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="--watch 모드 갱신 간격(분, 기본: 10)",
    )
    parser.add_argument(
        "--force-watch",
        action="store_true",
        help="장외 시간에도 --watch 재스캔 강제 수행",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=0,
        help="--watch 최대 반복 횟수 (0=무제한)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=PARQUET_LOAD_MAX_WORKERS,
        help=f"저메모리 병렬 로딩/시세 수집 워커 수 (기본/최대: {PARQUET_LOAD_MAX_WORKERS})",
    )
    return parser


def main() -> None:
    _configure_windowless_streams()
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        if args.watch:
            run_watch_loop(args)
        else:
            run_master_dashboard_once(
                ignore_regime=args.ignore_regime,
                dry_run=args.dry_run,
                strict=args.strict,
                min_soft_score=args.min_soft_score,
                as_of=args.as_of,
                offline=args.offline,
                open_browser=args.open_browser,
                watch_mode=False,
                watch_interval_min=args.interval,
                max_workers=args.workers,
            )
    except Exception as exc:
        _write_error_log(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
