"""키움 스타일 주봉 캔들 + 45주 박스상단선(UP 가로라인) + MA120/EMA224 + 매수신호 + 거래량 차트(Base64 PNG) 렌더러."""

from __future__ import annotations

import base64
from datetime import timedelta
from io import BytesIO

import numpy as np
import pandas as pd

DEFAULT_LOOKBACK_WEEKS = 260  # 기존 130주의 정확히 2배 (약 5년)
BOX_PERIOD = 45
BOX_R = 2
KOREAN_FONT: str | None = None
_MPL_CACHE: tuple | None = None


def _ensure_matplotlib():
    """최종 통과 종목·보유 종목 차트 렌더링 시점에만 matplotlib 및 한글 폰트를 지연 초기화."""
    global KOREAN_FONT, _MPL_CACHE
    if _MPL_CACHE is not None:
        return _MPL_CACHE

    import matplotlib
    matplotlib.use("Agg")

    from matplotlib import font_manager, ticker as mticker
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    candidates = [
        "Malgun Gothic",
        "NanumGothic",
        "AppleGothic",
        "Gulim",
        "Dotum",
        "Batang",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    picked = "DejaVu Sans"
    for name in candidates:
        if name in available:
            picked = name
            break
    KOREAN_FONT = picked
    matplotlib.rcParams["font.family"] = picked
    matplotlib.rcParams["axes.unicode_minus"] = False

    _MPL_CACHE = (Figure, FigureCanvasAgg, Line2D, mticker)
    return _MPL_CACHE


def _fmt_price(val: float, _pos=None) -> str:
    if np.isnan(val):
        return ""
    return f"{int(round(val)):,}"


def _fmt_vol(val: float, _pos=None) -> str:
    if np.isnan(val):
        return ""
    if val >= 1_000_000:
        return f"{val / 1_000_000:.1f}M"
    if val >= 10_000:
        return f"{val / 10_000:.0f}만"
    return f"{int(round(val)):,}"


def _compute_box_top_fallback(
    df: pd.DataFrame,
    period: int = BOX_PERIOD,
    r: int = BOX_R,
) -> np.ndarray:
    """box_top 컬럼이 없을 때 키움 원본 수식(기간=45, R=2)으로 자동 산출.

    TOP = HIGHEST(H, 45);
    DOUBLE = VALUEWHEN(1, H > TOP(1), H);
    UP = VALUEWHEN(1, BARSSINCE(H > TOP(1)) == (45 - 2), DOUBLE)
    """
    highs = df["high"].to_numpy(dtype=float)
    n = len(highs)
    box_top = np.full(n, np.nan, dtype=float)
    top_prev = (
        df["high"]
        .rolling(window=period, min_periods=period)
        .max()
        .shift(1)
        .to_numpy(dtype=float)
    )
    last_double = np.nan
    bars_since = -1
    current_box_top = np.nan
    target_bars = period - r
    for i in range(n):
        if not np.isnan(top_prev[i]) and highs[i] > top_prev[i]:
            last_double = highs[i]
            bars_since = 0
        elif bars_since >= 0:
            bars_since += 1
        if bars_since == target_bars and not np.isnan(last_double):
            current_box_top = last_double
        box_top[i] = current_box_top
    return box_top


def _build_horizontal_segments(
    values: np.ndarray,
    half_bar: float = 0.42,
) -> tuple[np.ndarray, np.ndarray]:
    """박스상단(UP) 값이 바뀌는 지점에 세로 연결선이 생기지 않도록
    동일 값 구간별 수평 가로라인과 NaN 구분자로 분리한다.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    xs: list[float] = []
    ys: list[float] = []

    i = 0
    while i < n:
        val = arr[i]
        if not np.isfinite(val):
            i += 1
            continue
        start = i
        end = i
        j = i + 1
        while j < n and np.isfinite(arr[j]) and np.isclose(arr[j], val, rtol=1e-9, atol=1e-9):
            end = j
            j += 1
        xs.extend([start - half_bar, end + half_bar, np.nan])
        ys.extend([val, val, np.nan])
        i = j

    if xs and np.isnan(xs[-1]):
        xs.pop()
        ys.pop()
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _find_bar_index(dates: pd.DatetimeIndex, target_dt: pd.Timestamp | None) -> int | None:
    if target_dt is None or len(dates) == 0:
        return None
    try:
        ts = pd.Timestamp(target_dt).normalize()
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts in dates:
        loc = dates.get_loc(ts)
        return int(loc) if isinstance(loc, (int, np.integer)) else int(np.flatnonzero(loc)[-1])
    week_fri = ts + timedelta(days=(4 - ts.weekday()))
    if week_fri in dates:
        loc = dates.get_loc(week_fri)
        return int(loc) if isinstance(loc, (int, np.integer)) else int(np.flatnonzero(loc)[-1])
    pos = int(dates.searchsorted(ts, side="left"))
    if pos < len(dates) and abs((dates[pos] - ts).days) <= 6:
        return pos
    if pos > 0 and abs((ts - dates[pos - 1]).days) <= 6:
        return pos - 1
    return None


def build_weekly_box_chart_figure(
    weekly_df: pd.DataFrame,
    *,
    ticker: str,
    name: str,
    market: str = "",
    grade: str = "",
    score: int | None = None,
    strategy_label: str = "",
    entry_date: pd.Timestamp | None = None,
    entry_label: str = "1차매수",
    entry_price: float | None = None,
    pullback_date: pd.Timestamp | None = None,
    pullback_price: float | None = None,
    signal_date: pd.Timestamp | None = None,
    box_top_override: float | None = None,
    stop_loss_price: float | None = None,
    stop_loss_label: str = "1차 손절",
    take_profit_price: float | None = None,
    lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS,
    dpi: int = 135,
) -> Figure | None:
    """
    최근 lookback_weeks(기본 260주) 주봉 2단 차트(상단: 주봉 캔들 + MA120 + EMA224 +
    박스상단(45,2) 수평라인 + 매수신호 마커 / 하단: 주봉 거래량) Figure를 생성해 반환.
    """
    # 하위 호환성 유지용 미사용 인자 (상단 차트 단순화 규칙에 따라 불필요한 보조선 미표시)
    _ = (entry_label, entry_price, stop_loss_price, stop_loss_label, take_profit_price)

    if weekly_df is None or weekly_df.empty:
        return None

    df = weekly_df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    if "box_top" not in df.columns or (
        len(df) >= BOX_PERIOD and pd.isna(df["box_top"].iloc[-1]) and df["box_top"].notna().any()
    ):
        df["box_top"] = _compute_box_top_fallback(df, period=BOX_PERIOD, r=BOX_R)
    if "sma120" not in df.columns or (
        len(df) >= 120 and pd.isna(df["sma120"].iloc[-1]) and pd.notna(df["close"].iloc[-1])
    ):
        df["sma120"] = df["close"].rolling(window=120, min_periods=120).mean()
    if "ema224" not in df.columns or (
        len(df) >= 224 and pd.isna(df["ema224"].iloc[-1]) and pd.notna(df["close"].iloc[-1])
    ):
        df["ema224"] = df["close"].ewm(span=224, adjust=False, min_periods=224).mean()

    sub = df.tail(lookback_weeks).copy()
    n = len(sub)
    if n == 0:
        return None

    x = np.arange(n, dtype=float)
    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)
    vols = sub["volume"].fillna(0.0).to_numpy(dtype=float)
    box_tops = sub["box_top"].to_numpy(dtype=float)
    sma120 = sub["sma120"].to_numpy(dtype=float)
    ema224 = sub["ema224"].to_numpy(dtype=float)

    up_mask = closes >= opens
    down_mask = ~up_mask

    col_up = "#DC2626"      # 한국식 양봉 빨강
    col_down = "#2563EB"    # 한국식 음봉 파랑
    col_box = "#EA580C"     # 박스상단(45,2) 수평 가로라인
    col_sma120 = "#DB2777"  # 단순 120주 이동평균선 (MA120)
    col_ema224 = "#15803D"  # 지수 224주 이동평균선 (EMA224)
    col_sig_fill = "#D97706"
    col_sig_edge = "#1E293B"

    Figure, FigureCanvasAgg, Line2D, mticker = _ensure_matplotlib()
    fig = Figure(figsize=(12.0, 5.5), dpi=dpi, facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.4, 1.15], hspace=0.07)
    ax_p = fig.add_subplot(gs[0])
    ax_v = fig.add_subplot(gs[1], sharex=ax_p)

    for ax in (ax_p, ax_v):
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, which="major", linestyle=":", linewidth=0.65, color="#E2E8F0", alpha=0.95)
        ax.spines["top"].set_color("#CBD5E1")
        ax.spines["right"].set_color("#CBD5E1")
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")

    # 1) 주봉 캔들 (꼬리 + 몸통)
    price_span = max(float(np.nanmax(highs) - np.nanmin(lows)), 1.0)
    min_body = price_span * 0.003
    wick_lw = 0.85 if n > 160 else 0.95
    bar_width = 0.62

    if up_mask.any():
        ax_p.vlines(x[up_mask], lows[up_mask], highs[up_mask], color=col_up, linewidth=wick_lw, zorder=2)
        h_up = np.maximum(closes[up_mask] - opens[up_mask], min_body)
        ax_p.bar(
            x[up_mask],
            h_up,
            bottom=opens[up_mask],
            width=bar_width,
            color=col_up,
            edgecolor=col_up,
            linewidth=0.35,
            zorder=3,
        )
    if down_mask.any():
        ax_p.vlines(x[down_mask], lows[down_mask], highs[down_mask], color=col_down, linewidth=wick_lw, zorder=2)
        h_dn = np.maximum(opens[down_mask] - closes[down_mask], min_body)
        ax_p.bar(
            x[down_mask],
            h_dn,
            bottom=closes[down_mask],
            width=bar_width,
            color=col_down,
            edgecolor=col_down,
            linewidth=0.35,
            zorder=3,
        )

    # 2) 장기 이동평균선 (단순 120주선, 지수 224주선)
    if np.isfinite(sma120).any():
        ax_p.plot(x, sma120, color=col_sma120, linewidth=1.55, label="MA120(단순)", zorder=4)
    if np.isfinite(ema224).any():
        ax_p.plot(x, ema224, color=col_ema224, linewidth=1.55, label="EMA224(지수)", zorder=4)

    # 3) 키움 수식 박스상단라인(UP, 기간=45, R=2) — 세로 연결선 없이 수평 가로라인만 표시
    box_seg_x, box_seg_y = _build_horizontal_segments(box_tops, half_bar=0.42)
    if len(box_seg_x) > 0:
        ax_p.plot(
            box_seg_x,
            box_seg_y,
            color=col_box,
            linewidth=2.15,
            linestyle="--",
            label="박스상단(45,2)",
            zorder=5,
        )

    latest_box = (
        float(box_top_override)
        if (box_top_override is not None and np.isfinite(box_top_override) and box_top_override > 0)
        else (float(box_tops[-1]) if np.isfinite(box_tops[-1]) else np.nan)
    )

    # 4) 기본 Y축 범위 산출 (캔들 + MA120 + EMA224 + 박스상단)
    y_vals = [float(np.nanmin(lows)), float(np.nanmax(highs))]
    for arr in (box_tops, sma120, ema224):
        fin = arr[np.isfinite(arr)]
        if len(fin):
            y_vals.extend([float(np.min(fin)), float(np.max(fin))])
    if np.isfinite(latest_box) and latest_box > 0:
        y_vals.append(latest_box)
    y_min_raw = min(y_vals)
    y_max_raw = max(y_vals)
    y_span = max(y_max_raw - y_min_raw, y_max_raw * 0.05, 1.0)

    # 5) 검색(포착)된 기준 주봉 캔들 저가 아래 매수신호 마커 (▲)
    sig_idx = _find_bar_index(sub.index, signal_date)
    pb_idx = _find_bar_index(sub.index, pullback_date)
    entry_idx = _find_bar_index(sub.index, entry_date)
    buy_signal_idx = sig_idx if sig_idx is not None else (pb_idx if pb_idx is not None else entry_idx)

    marker_y: float | None = None
    if buy_signal_idx is not None and np.isfinite(lows[buy_signal_idx]):
        candle_low = float(lows[buy_signal_idx])
        marker_y = candle_low - y_span * 0.062
        # 매수신호 마커가 인근 MA120/EMA224/박스상단 선과 겹치지 않도록 여백 자동 보정
        line_vals_at_sig = sorted(
            [
                float(v)
                for v in (sma120[buy_signal_idx], ema224[buy_signal_idx], box_tops[buy_signal_idx])
                if np.isfinite(v) and float(v) < candle_low
            ],
            reverse=True,
        )
        for _ in range(3):
            shifted = False
            for lv in line_vals_at_sig:
                if abs(marker_y - lv) < y_span * 0.032:
                    marker_y = min(marker_y, lv - y_span * 0.042)
                    shifted = True
            if not shifted:
                break

        ax_p.scatter(
            [buy_signal_idx],
            [marker_y],
            marker="^",
            s=135,
            facecolor=col_sig_fill,
            edgecolor=col_sig_edge,
            linewidth=1.3,
            zorder=8,
            label="매수신호",
        )

    y_min = min(y_min_raw, marker_y - y_span * 0.05) if marker_y is not None else y_min_raw
    y_max = y_max_raw
    y_pad = max((y_max - y_min) * 0.075, y_max * 0.015)
    y_lo = y_min - y_pad
    if y_min_raw > 0 and (marker_y is None or marker_y > y_span * 0.05):
        y_lo = max(0.0, y_lo)
    if marker_y is not None and y_lo >= marker_y - y_span * 0.035:
        y_lo = marker_y - y_span * 0.055
    # 상단 범례 영역이 최고 박스상단선/캔들과 겹치지 않도록 상단 여백 확보
    y_hi = y_max + max((y_max - y_min) * 0.145, y_max * 0.025)
    ax_p.set_ylim(y_lo, y_hi)

    right_pad = max(12.0, n * 0.13)
    x_right = (n - 1) + right_pad
    ax_p.set_xlim(-1.2, x_right)

    # 우측 여백 최신 가격/박스상단 라벨 (보조선 없이 값만 깔끔하게 표기)
    label_specs: list[tuple[float, str, str, str]] = []
    if np.isfinite(latest_box) and latest_box > 0:
        label_specs.append((latest_box, f"박스상단 {latest_box:,.0f}", col_box, "#FFFFFF"))
    cur_px = (
        float(pullback_price)
        if (pullback_price is not None and np.isfinite(pullback_price))
        else float(closes[-1])
    )
    if np.isfinite(cur_px) and cur_px > 0:
        label_specs.append((cur_px, f"현재 {cur_px:,.0f}", "#1E293B", "#FFFFFF"))

    label_specs.sort(key=lambda item: item[0])
    min_gap = (y_hi - y_lo) * 0.068
    placed_y: list[float] = []
    for y_raw, _text, _bg, _fg in label_specs:
        y_pos = y_raw
        if placed_y and (y_pos - placed_y[-1]) < min_gap:
            y_pos = placed_y[-1] + min_gap
        placed_y.append(y_pos)
    if placed_y and placed_y[-1] > y_hi - min_gap * 0.4:
        shift = placed_y[-1] - (y_hi - min_gap * 0.4)
        placed_y = [max(y_lo + min_gap * 0.3, yp - shift) for yp in placed_y]

    x_lbl = (n - 1) + max(2.2, n * 0.012)
    for (_y_raw, text, bg, fg), y_pos in zip(label_specs, placed_y):
        ax_p.text(
            x_lbl,
            y_pos,
            text,
            color=fg,
            fontsize=7.8,
            fontweight="bold",
            va="center",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor="none", alpha=0.94),
            zorder=10,
        )

    # 6) 하단 주봉 거래량 패널 (거래량 막대만 표시)
    if up_mask.any():
        ax_v.bar(x[up_mask], vols[up_mask], width=0.64, color=col_up, alpha=0.82, zorder=2)
    if down_mask.any():
        ax_v.bar(x[down_mask], vols[down_mask], width=0.64, color=col_down, alpha=0.82, zorder=2)

    ax_p.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_price))
    ax_v.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_vol))
    ax_p.tick_params(axis="x", labelbottom=False)
    ax_p.tick_params(axis="y", labelsize=8.5, colors="#1E293B")
    ax_v.tick_params(axis="both", labelsize=8.3, colors="#1E293B")
    ax_v.set_ylabel("거래량", fontsize=8.5, color="#1E293B")

    tick_count = min(11, n)
    tick_idx = np.unique(np.linspace(0, n - 1, tick_count, dtype=int))
    ax_v.set_xticks(tick_idx)
    ax_v.set_xticklabels([sub.index[i].strftime("%Y-%m") for i in tick_idx], fontsize=8.2)

    legend_handles = [
        Line2D([0], [0], color=col_box, lw=2.15, ls="--", label="박스상단(45,2)"),
        Line2D([0], [0], color=col_sma120, lw=1.6, label="MA120(단순)"),
        Line2D([0], [0], color=col_ema224, lw=1.6, label="EMA224(지수)"),
    ]
    if buy_signal_idx is not None and marker_y is not None:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="None",
                color="none",
                markerfacecolor=col_sig_fill,
                markeredgecolor=col_sig_edge,
                markeredgewidth=1.2,
                markersize=8.5,
                label="매수신호",
            )
        )
    ax_p.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.88,
        edgecolor="#E5E7EB",
        fontsize=8.0,
        ncol=len(legend_handles),
    )

    grade_part = f" · {grade}" if grade else ""
    score_part = f"({score}점)" if score is not None else ""
    strat_part = f" | {strategy_label}" if strategy_label else ""
    mkt_part = f" · {market}" if market else ""
    title_str = f"{name} ({ticker}){mkt_part}{strat_part}{grade_part}{score_part}"
    ax_p.set_title(title_str, fontsize=11.0, fontweight="bold", color="#1E293B", pad=8, loc="left")

    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08)
    return fig


def render_weekly_box_chart_b64(
    weekly_df: pd.DataFrame,
    *,
    ticker: str,
    name: str,
    market: str = "",
    grade: str = "",
    score: int | None = None,
    strategy_label: str = "",
    entry_date: pd.Timestamp | None = None,
    entry_label: str = "1차매수",
    entry_price: float | None = None,
    pullback_date: pd.Timestamp | None = None,
    pullback_price: float | None = None,
    signal_date: pd.Timestamp | None = None,
    box_top_override: float | None = None,
    stop_loss_price: float | None = None,
    stop_loss_label: str = "1차 손절",
    take_profit_price: float | None = None,
    lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS,
    dpi: int = 135,
) -> str:
    """주봉 2단 차트(가격 + 거래량)를 PNG로 렌더링해 Base64 data URI 문자열로 반환."""
    fig = build_weekly_box_chart_figure(
        weekly_df,
        ticker=ticker,
        name=name,
        market=market,
        grade=grade,
        score=score,
        strategy_label=strategy_label,
        entry_date=entry_date,
        entry_label=entry_label,
        entry_price=entry_price,
        pullback_date=pullback_date,
        pullback_price=pullback_price,
        signal_date=signal_date,
        box_top_override=box_top_override,
        stop_loss_price=stop_loss_price,
        stop_loss_label=stop_loss_label,
        take_profit_price=take_profit_price,
        lookback_weeks=lookback_weeks,
        dpi=dpi,
    )
    if fig is None:
        return ""

    buf = BytesIO()
    try:
        fig.canvas.print_png(buf)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        buf.close()
        fig.clear()
    return f"data:image/png;base64,{b64}"
