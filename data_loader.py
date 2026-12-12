"""기존 캐시 재활용 + 직전 주 자동 보정 + 당일 실시간 시세 및 잠정 주봉 합성 모듈."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import requests

from config import (
    DATA_CACHE_DIR,
    DEFAULT_CONFIG,
    LEGACY_BREAKOUT_CACHE_DIR,
    LEGACY_PULLBACK_CACHE_DIR,
    MasterConfig,
)


HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

CORE_BREAKOUT_FILES: tuple[str, ...] = (
    "krx_weekly_universe_2014-01-01_2026-12-08.parquet",
    "krx_index_regime_2014-01-01_2026-12-08_sma20.parquet",
    "krx_universe_filtered.parquet",
    "krx_listing_raw.parquet",
    "naver_theme_members.parquet",
    "signaled_active_300k_2014-01-01_2026-12-08.parquet",
)

CORE_PULLBACK_FILES: tuple[str, ...] = (
    "daily_signaled_2014-01-01_2026-12-08.parquet",
)

# 저메모리 병렬 Parquet 로딩 상수 (RAM 폭주 방지: 워커 4개 이내, 필수 컬럼 + 최근 구간)
PARQUET_LOAD_MAX_WORKERS = 4
WEEKLY_REQUIRED_COLS: tuple[str, ...] = (
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "fri_volume",
    "trading_days",
    "week_end",
    "trade_value",
)
DAILY_REQUIRED_COLS: tuple[str, ...] = (
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_value",
)
# 260주 차트 + EMA224/박스상단(45,2) 100% 정밀 수렴 워밍업 260주 = 최근 520주(약 10년)
WEEKLY_RECENT_WEEKS = 520


def parse_num(val) -> float:
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(",", "").strip()
    if not s or s.upper() == "N/A":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def sync_legacy_caches(cache_dir: Path = DATA_CACHE_DIR) -> list[str]:
    """기존 breakout/pullback 프로젝트의 data_cache에서 누락된 Parquet만 읽기 전용 복사."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for legacy_dir, files in (
        (LEGACY_BREAKOUT_CACHE_DIR, CORE_BREAKOUT_FILES),
        (LEGACY_PULLBACK_CACHE_DIR, CORE_PULLBACK_FILES),
    ):
        if not legacy_dir.exists():
            continue
        for fname in files:
            src = legacy_dir / fname
            dst = cache_dir / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
                copied.append(fname)

    return copied


def _resolve_cache_file(fname: str, cache_dir: Path = DATA_CACHE_DIR) -> Path | None:
    local = cache_dir / fname
    if local.exists():
        return local
    for legacy_dir in (LEGACY_BREAKOUT_CACHE_DIR, LEGACY_PULLBACK_CACHE_DIR):
        src = legacy_dir / fname
        if src.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, local)
            return local
    return None


def _normalize_daily_df(df: pd.DataFrame) -> pd.DataFrame:
    """소스별 일봉 컬럼명을 표준 소문자 스키마(open, high, low, close, volume, trade_value)로 정규화."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "trade_value"])

    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
        "Amount": "trade_value",
        "시가": "open",
        "고가": "high",
        "저가": "low",
        "종가": "close",
        "거래량": "volume",
        "거래대금": "trade_value",
    }
    out = df.rename(columns=rename_map).copy()
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            raise ValueError(f"필수 컬럼 누락: {col} (현재: {out.columns.tolist()})")
        out[col] = pd.to_numeric(out[col], errors="coerce")

    zero_ohl = (out["open"] == 0) & (out["high"] == 0) & (out["low"] == 0) & (out["close"] > 0)
    if zero_ohl.any():
        for c in ("open", "high", "low"):
            out.loc[zero_ohl, c] = out.loc[zero_ohl, "close"]

    if "trade_value" not in out.columns or out["trade_value"].isna().all():
        out["trade_value"] = out["close"] * out["volume"]
    else:
        out["trade_value"] = pd.to_numeric(out["trade_value"], errors="coerce")
        missing_tv = out["trade_value"].isna()
        if missing_tv.any():
            out.loc[missing_tv, "trade_value"] = (
                out.loc[missing_tv, "close"] * out.loc[missing_tv, "volume"]
            )

    return out[["open", "high", "low", "close", "volume", "trade_value"]].dropna(subset=["close"])


def fetch_daily_fdr(ticker: str, start: str, end: str) -> pd.DataFrame:
    """FinanceDataReader 수정주가 일봉 OHLCV 수집."""
    import FinanceDataReader as fdr

    raw = fdr.DataReader(str(ticker).zfill(6), start, end)
    return _normalize_daily_df(raw)


def resample_to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """일봉 OHLCV -> 주봉(W-FRI) 변환 + 금요일 거래량·거래일수·주 시작/종료일 보존."""
    if daily_df is None or daily_df.empty:
        return pd.DataFrame(
            columns=[
                "open",
                "high",
                "low",
                "close",
                "volume",
                "fri_volume",
                "trade_value",
                "trading_days",
                "week_start",
                "week_end",
            ]
        )

    df = daily_df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df["_trade_date"] = df.index

    agg_dict: dict[str, tuple[str, str]] = {
        "open": ("open", "first"),
        "high": ("high", "max"),
        "low": ("low", "min"),
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
        "fri_volume": ("volume", "last"),
        "trading_days": ("close", "count"),
        "week_start": ("_trade_date", "first"),
        "week_end": ("_trade_date", "last"),
    }
    if "trade_value" in df.columns:
        agg_dict["trade_value"] = ("trade_value", "sum")
    else:
        df["_tv"] = df["close"] * df["volume"]
        agg_dict["trade_value"] = ("_tv", "sum")

    weekly = df.resample("W-FRI").agg(**agg_dict).dropna(subset=["close"])
    weekly["trading_days"] = weekly["trading_days"].astype(int)
    return weekly


def find_latest_weekly_cache(cache_dir: Path = DATA_CACHE_DIR) -> Path | None:
    """data_cache/에서 가장 최신 통합 주봉 Parquet 캐시 경로 반환."""
    sync_legacy_caches(cache_dir=cache_dir)
    candidates = sorted(
        cache_dir.glob("krx_weekly_universe_*.parquet"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def get_weekly_cache_metadata(cache_path: Path) -> dict:
    """Parquet 푸터 메타데이터만으로 행 수·파일 크기·최신 주봉 일자를 초저메모리로 조회."""
    st = cache_path.stat()
    meta: dict = {
        "file_size": int(st.st_size),
        "num_rows": 0,
        "max_date": None,
        "max_date_str": "",
    }
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(cache_path)
        meta["num_rows"] = int(pf.metadata.num_rows)
        date_col_idx = pf.schema_arrow.get_field_index("date")
        max_dt = None
        if date_col_idx >= 0:
            for rg_i in range(pf.num_row_groups):
                col_meta = pf.metadata.row_group(rg_i).column(date_col_idx)
                if col_meta.is_stats_set and col_meta.statistics.has_min_max:
                    rg_max = pd.Timestamp(col_meta.statistics.max)
                    if max_dt is None or rg_max > max_dt:
                        max_dt = rg_max
        if max_dt is None and date_col_idx >= 0:
            date_tbl = pf.read(columns=["date"], use_threads=False)
            max_val = pc.max(date_tbl["date"]).as_py()
            if max_val is not None:
                max_dt = pd.Timestamp(max_val)
        if max_dt is not None:
            meta["max_date"] = max_dt
            meta["max_date_str"] = max_dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return meta


def _read_parquet_filtered_parallel(
    path: Path,
    *,
    columns: tuple[str, ...] | list[str] | None = None,
    codes: set[str] | list[str] | None = None,
    min_date: pd.Timestamp | None = None,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
) -> pd.DataFrame:
    """
    PyArrow Row Group 단위 저메모리 병렬 로딩 (ThreadPoolExecutor max_workers<=4):
      - 필요한 컬럼만 프로젝션
      - 코드/최근 날짜 필터를 Arrow 메모리 단계에서 선적용해 불필요한 pandas RAM 할당 차단
    """
    workers = min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers)))
    code_candidates: list[str] | None = None
    if codes is not None:
        norm = {str(c).zfill(6) for c in codes if str(c).strip()}
        if not norm:
            return pd.DataFrame(columns=list(columns) if columns else [])
        stripped = {c.lstrip("0") or "0" for c in norm}
        code_candidates = sorted(norm | stripped)

    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        avail_cols = list(pf.schema_arrow.names)
        use_cols = (
            [c for c in columns if c in avail_cols]
            if columns is not None
            else avail_cols
        )
        if not use_cols:
            use_cols = avail_cols

        has_code_col = "code" in use_cols
        has_date_col = "date" in use_cols
        code_val_set = pa.array(code_candidates, type=pa.string()) if (code_candidates is not None and has_code_col) else None
        date_field_type = pf.schema_arrow.field("date").type if has_date_col else None
        min_dt_scalar = (
            pa.scalar(pd.Timestamp(min_date).to_pydatetime(), type=date_field_type)
            if (min_date is not None and has_date_col and date_field_type is not None)
            else None
        )

        def _read_rg(rg_idx: int):
            tbl = pf.read_row_group(rg_idx, columns=use_cols, use_threads=False)
            mask = None
            if code_val_set is not None:
                code_col = tbl["code"]
                if not pa.types.is_string(code_col.type) and not pa.types.is_large_string(code_col.type):
                    code_col = pc.cast(code_col, pa.string())
                mask = pc.is_in(code_col, value_set=code_val_set)
            if min_dt_scalar is not None:
                d_mask = pc.greater_equal(tbl["date"], min_dt_scalar)
                mask = d_mask if mask is None else pc.and_(mask, d_mask)
            if mask is not None:
                tbl = tbl.filter(mask)
            return tbl

        n_rg = pf.num_row_groups
        if n_rg == 0:
            return pd.DataFrame(columns=use_cols)
        if n_rg == 1 or workers == 1:
            tables = [_read_rg(i) for i in range(n_rg)]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, n_rg)) as pool:
                tables = list(pool.map(_read_rg, range(n_rg)))

        non_empty = [t for t in tables if t.num_rows > 0]
        if not non_empty:
            return pd.DataFrame(columns=use_cols)
        merged_tbl = non_empty[0] if len(non_empty) == 1 else pa.concat_tables(non_empty)
        df = merged_tbl.to_pandas(self_destruct=True)
        del non_empty, tables, merged_tbl
    except Exception:
        df = pd.read_parquet(path, columns=list(columns) if columns is not None else None)
        if code_candidates is not None and "code" in df.columns:
            norm_set = {str(c).zfill(6) for c in codes or ()}
            df = df[df["code"].astype(str).str.zfill(6).isin(norm_set)]
        if min_date is not None and "date" in df.columns:
            df = df[pd.to_datetime(df["date"]) >= pd.Timestamp(min_date)]

    if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])
    if "code" in df.columns and len(df) > 0:
        code_s = df["code"]
        if not (code_s.dtype == object and code_s.str.len().eq(6).all()):
            df["code"] = code_s.astype(str).str.zfill(6)
    if "week_end" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["week_end"]):
        df["week_end"] = pd.to_datetime(df["week_end"])
    if "week_start" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["week_start"]):
        df["week_start"] = pd.to_datetime(df["week_start"])
    return df


def load_weekly_universe_cache(
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    *,
    codes: set[str] | list[str] | None = None,
    keep_recent_weeks: int | None = None,
    columns: tuple[str, ...] | list[str] | None = WEEKLY_REQUIRED_COLS,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
) -> tuple[pd.DataFrame, Path]:
    """로컬 통합 주봉(W-FRI) Parquet 캐시 경량 병렬 로드 (max_workers<=4, 필수 컬럼·최근 구간)."""
    wpath = find_latest_weekly_cache(cache_dir=cache_dir)
    if wpath is None:
        raise FileNotFoundError(
            f"전 종목 주봉 캐시가 없습니다: {cache_dir} "
            f"(원본 경로 확인: {LEGACY_BREAKOUT_CACHE_DIR})"
        )
    min_date: pd.Timestamp | None = None
    if keep_recent_weeks is not None and keep_recent_weeks > 0:
        meta = get_weekly_cache_metadata(wpath)
        if meta.get("max_date") is not None:
            min_date = pd.Timestamp(meta["max_date"]) - timedelta(weeks=int(keep_recent_weeks))

    weekly_all = _read_parquet_filtered_parallel(
        wpath,
        columns=columns,
        codes=codes,
        min_date=min_date,
        max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers))),
    )
    return weekly_all, wpath


def load_weekly_recent_returns(
    cache_path: Path,
    *,
    cache_dir: Path = DATA_CACHE_DIR,
    weekly_map: dict[str, pd.DataFrame] | None = None,
    full_universe_loaded: bool = False,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    주도 테마 모멘텀 계산용 전 종목 1주/4주 수익률 경량 로드 (주봉 캐시 메타 기준 디스크 JSON 캐싱).
    warm 실행 시 전 종목 주봉을 RAM에 올리지 않고도 100% 동일한 테마 순위 산출 보장.
    """
    meta = get_weekly_cache_metadata(cache_path)
    max_dt_str = str(meta.get("max_date_str") or "latest")
    meta_dir = cache_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ret_cache_path = meta_dir / f"weekly_ret1w4w_{max_dt_str}.json"

    if ret_cache_path.exists():
        try:
            raw = json.loads(ret_cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(raw, dict)
                and int(raw.get("num_rows", -1)) == int(meta.get("num_rows", -2))
                and int(raw.get("file_size", -1)) == int(meta.get("file_size", -2))
                and isinstance(raw.get("ret_1w"), dict)
                and isinstance(raw.get("ret_4w"), dict)
            ):
                return raw["ret_1w"], raw["ret_4w"]
        except Exception:
            pass

    ret_1w_map: dict[str, float] = {}
    ret_4w_map: dict[str, float] = {}

    if full_universe_loaded and weekly_map:
        for code, grp in weekly_map.items():
            c = grp["close"].to_numpy(dtype=float)
            if len(c) >= 2 and c[-2] > 0:
                ret_1w_map[str(code)] = float((c[-1] / c[-2] - 1.0) * 100.0)
            if len(c) >= 5 and c[-5] > 0:
                ret_4w_map[str(code)] = float((c[-1] / c[-5] - 1.0) * 100.0)
    else:
        slim = _read_parquet_filtered_parallel(
            cache_path,
            columns=("code", "date", "close"),
            codes=None,
            min_date=None,
            max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers))),
        )
        if not slim.empty:
            slim_map = split_weekly_universe_to_map(slim)
            del slim
            for code, grp in slim_map.items():
                c = grp["close"].to_numpy(dtype=float)
                if len(c) >= 2 and c[-2] > 0:
                    ret_1w_map[str(code)] = float((c[-1] / c[-2] - 1.0) * 100.0)
                if len(c) >= 5 and c[-5] > 0:
                    ret_4w_map[str(code)] = float((c[-1] / c[-5] - 1.0) * 100.0)
            del slim_map

    if ret_1w_map:
        try:
            ret_cache_path.write_text(
                json.dumps(
                    {
                        "max_date": max_dt_str,
                        "num_rows": int(meta.get("num_rows", 0)),
                        "file_size": int(meta.get("file_size", 0)),
                        "ret_1w": ret_1w_map,
                        "ret_4w": ret_4w_map,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
    return ret_1w_map, ret_4w_map


def split_weekly_universe_to_map(weekly_all: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """통합 주봉 DataFrame을 {code: weekly_df(DatetimeIndex)} 딕셔너리로 저메모리 고속 분할."""
    if weekly_all.empty:
        return {}
    codes_raw = weekly_all["code"].to_numpy()
    dates_raw = pd.DatetimeIndex(weekly_all["date"])

    # 이미 (code, date) 오름차순 정렬된 Parquet이면 175MB 전체 복사(sort_values) 생략
    n = len(codes_raw)
    already_sorted = True
    if n > 1:
        code_eq = codes_raw[1:] == codes_raw[:-1]
        code_gt = codes_raw[1:] > codes_raw[:-1]
        date_ge = dates_raw.asi8[1:] >= dates_raw.asi8[:-1]
        already_sorted = bool(np.all(code_gt | (code_eq & date_ge)))

    if already_sorted:
        df_sorted = weekly_all
        codes_arr = codes_raw
        dates_idx = dates_raw
    else:
        df_sorted = weekly_all.sort_values(["code", "date"], kind="mergesort")
        codes_arr = df_sorted["code"].to_numpy()
        dates_idx = pd.DatetimeIndex(df_sorted["date"])

    val_cols = [c for c in df_sorted.columns if c not in ("code", "date")]
    df_vals = df_sorted[val_cols]
    df_vals.index = dates_idx

    change_pos = np.flatnonzero(codes_arr[1:] != codes_arr[:-1]) + 1
    starts = np.concatenate(([0], change_pos))
    ends = np.concatenate((change_pos, [n]))

    data_map: dict[str, pd.DataFrame] = {}
    for s, e in zip(starts, ends):
        c_key = str(codes_arr[s])
        if len(c_key) != 6:
            c_key = c_key.zfill(6)
        data_map[c_key] = df_vals.iloc[s:e]
    return data_map


def update_weekly_cache_if_stale(
    weekly_all: pd.DataFrame,
    universe_codes: list[str],
    last_completed_friday: pd.Timestamp,
    cache_path: Path,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
) -> pd.DataFrame:
    """
    로컬 주봉 캐시의 마지막 확정 주봉이 직전 금요일보다 오래되었으면,
    누락된 최근 구간 일봉만 병렬 수집해 확정 주봉을 자동 갱신·저장한다.
    """
    weekly_all["date"] = pd.to_datetime(weekly_all["date"])
    completed_only = weekly_all[weekly_all["date"] <= last_completed_friday]
    max_cached_dt = (
        completed_only["date"].max() if not completed_only.empty else pd.Timestamp("2014-01-01")
    )

    if (last_completed_friday - max_cached_dt).days < 7:
        return weekly_all

    fetch_start = (max_cached_dt - timedelta(days=7)).strftime("%Y-%m-%d")
    fetch_end = last_completed_friday.strftime("%Y-%m-%d")
    print(
        f"[캐시 자동 갱신] 직전 확정주({last_completed_friday.strftime('%Y-%m-%d')})까지 "
        f"누락 구간({fetch_start}~{fetch_end}) 병렬 업데이트 중...",
        flush=True,
    )

    def _fetch_delta(code: str) -> tuple[str, pd.DataFrame | None]:
        try:
            daily = fetch_daily_fdr(code, fetch_start, fetch_end)
            if daily.empty:
                return code, None
            w = resample_to_weekly(daily)
            w = w[w.index <= last_completed_friday]
            if w.empty:
                return code, None
            w = w.reset_index().rename(columns={"Date": "date", "index": "date"})
            if "date" not in w.columns:
                w = w.rename(columns={w.columns[0]: "date"})
            w["code"] = str(code).zfill(6)
            return code, w
        except Exception:
            return code, None

    delta_frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_delta, c) for c in universe_codes]
        for fut in as_completed(futs):
            _, wdf = fut.result()
            if wdf is not None and not wdf.empty:
                delta_frames.append(wdf)

    if not delta_frames:
        return weekly_all

    delta_all = pd.concat(delta_frames, ignore_index=True)
    delta_all["date"] = pd.to_datetime(delta_all["date"])
    merged = pd.concat([weekly_all, delta_all], ignore_index=True)
    merged = merged.drop_duplicates(subset=["code", "date"], keep="last")
    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)
    merged.to_parquet(cache_path, index=False)
    print(f"[캐시 갱신 완료] {len(delta_frames)}종목 반영 -> {cache_path.name}", flush=True)
    return merged


def load_index_regime_cache(
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
) -> pd.DataFrame:
    """KOSPI/KOSDAQ 20주선 국면 캐시 로드."""
    fname = (
        f"krx_index_regime_{config.cache_start}_{config.cache_end}"
        f"_sma{config.market_regime_sma_weeks}.parquet"
    )
    p = _resolve_cache_file(fname, cache_dir=cache_dir)
    if p is not None:
        df = pd.read_parquet(p)
        df.index = pd.to_datetime(df.index)
        return df

    import FinanceDataReader as fdr

    parts: dict[str, pd.DataFrame] = {}
    sma_w = config.market_regime_sma_weeks
    for mkt_key, sym in (("kospi", "KS11"), ("kosdaq", "KQ11")):
        daily = fdr.DataReader(sym, config.cache_start, config.cache_end)
        daily.index = pd.to_datetime(daily.index)
        wc = pd.to_numeric(daily["Close"], errors="coerce").resample("W-FRI").last().dropna()
        sma = wc.rolling(window=sma_w, min_periods=sma_w).mean()
        parts[mkt_key] = pd.DataFrame(
            {
                f"{mkt_key}_close": wc,
                f"{mkt_key}_sma{sma_w}": sma,
                f"{mkt_key}_bull": (wc > sma).fillna(False),
            }
        )
    regime_df = pd.concat([parts["kospi"], parts["kosdaq"]], axis=1).sort_index()
    cache_dir.mkdir(parents=True, exist_ok=True)
    regime_df.to_parquet(cache_dir / fname)
    return regime_df


def load_daily_signaled_cache(
    codes: list[str],
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    *,
    min_date: pd.Timestamp | None = None,
    max_workers: int = PARQUET_LOAD_MAX_WORKERS,
) -> dict[str, pd.DataFrame]:
    """오프라인 실행용 일봉 캐시 경량 병렬 로드 (필요 컬럼·대상 종목·최근 구간만, max_workers<=4)."""
    norm_codes = sorted({str(c).zfill(6) for c in codes if str(c).strip()})
    if not norm_codes:
        return {}
    fname = f"daily_signaled_{config.cache_start}_{config.cache_end}.parquet"
    p = _resolve_cache_file(fname, cache_dir=cache_dir)
    if p is None:
        return {}
    sub = _read_parquet_filtered_parallel(
        p,
        columns=DAILY_REQUIRED_COLS,
        codes=norm_codes,
        min_date=min_date,
        max_workers=min(PARQUET_LOAD_MAX_WORKERS, max(1, int(max_workers))),
    )
    if sub.empty:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for code, grp in sub.groupby("code", sort=False):
        out[str(code).zfill(6)] = grp.drop(columns=["code"]).set_index("date").sort_index()
    return out


def _parse_signed_ratio(item: dict) -> float:
    """네이버 Polling API 등락률 파싱 시 하락(FALLING/LOWER_LIMIT, code 4/5) 음수(-) 부호 보장."""
    ratio = parse_num(item.get("fluctuationsRatioRaw") or item.get("fluctuationsRatio"))
    if np.isnan(ratio):
        return np.nan
    cmp_info = item.get("compareToPreviousPrice")
    is_falling = False
    if isinstance(cmp_info, dict):
        cmp_code = str(cmp_info.get("code", "")).strip()
        cmp_name = str(cmp_info.get("name", "")).strip().upper()
        cmp_text = str(cmp_info.get("text", "")).strip()
        is_falling = (
            cmp_code in ("4", "5")
            or cmp_name in ("FALLING", "LOWER_LIMIT")
            or any(k in cmp_text for k in ("하락", "하한"))
        )
    if is_falling and ratio > 0:
        return -abs(ratio)
    return ratio


def _parse_quote_date(traded_at: str) -> pd.Timestamp | None:
    s = str(traded_at or "").strip()
    if len(s) >= 10:
        try:
            return pd.Timestamp(s[:10]).normalize()
        except Exception:
            return None
    return None


def fetch_realtime_index_quotes() -> dict[str, dict]:
    """네이버 실시간 Polling API로 KOSPI / KOSDAQ 현재가·등락률(음수 부호 포함)·장 상태 조회."""
    url = "https://polling.finance.naver.com/api/realtime/domestic/index/KOSPI,KOSDAQ"
    resp = requests.get(url, headers=HEADERS, timeout=8)
    resp.raise_for_status()
    out: dict[str, dict] = {}
    for item in resp.json().get("datas", []):
        code = item.get("itemCode", "")
        if code in ("KOSPI", "KOSDAQ"):
            out[code] = {
                "close": parse_num(item.get("closePriceRaw") or item.get("closePrice")),
                "market_status": str(item.get("marketStatus", "UNKNOWN")),
                "traded_at": str(item.get("localTradedAt", "")),
                "chg_ratio": _parse_signed_ratio(item),
            }
    return out


def evaluate_live_market_regime(
    config: MasterConfig = DEFAULT_CONFIG,
    now_dt: pd.Timestamp | None = None,
    offline: bool = False,
    cache_dir: Path = DATA_CACHE_DIR,
) -> dict[str, dict]:
    """
    KOSPI / KOSDAQ 최근 1년 일봉 + 당일 실시간 지수를 합성해
    잠정 이번 주 주봉 종가와 20주선 상회 여부를 판정한다 (실패/오프라인 시 캐시 폴백).
    장전(PREOPEN)·주말·공휴일에는 직전 거래일 종가를 새 주봉으로 중복 삽입하지 않는다.
    1년 과거 지수 주봉 베이스는 당일(YYYY-MM-DD) 1회 data_cache/meta/에 JSON 캐싱해 재사용한다.
    """
    sma_w = config.market_regime_sma_weeks
    if not offline:
        try:
            now_ts = now_dt or pd.Timestamp.now()
            today_date = now_ts.normalize()
            today_iso = today_date.strftime("%Y-%m-%d")
            is_system_today = today_date == pd.Timestamp.now().normalize()

            meta_dir = cache_dir / "meta"
            meta_dir.mkdir(parents=True, exist_ok=True)
            idx_base_path = meta_dir / f"index_weekly_base_{today_iso}.json"

            weekly_base_by_mkt: dict[str, pd.Series] | None = None
            if is_system_today and idx_base_path.exists():
                try:
                    raw_idx = json.loads(idx_base_path.read_text(encoding="utf-8"))
                    if isinstance(raw_idx, dict) and "KOSPI" in raw_idx and "KOSDAQ" in raw_idx:
                        parsed_base: dict[str, pd.Series] = {}
                        for mkt in ("KOSPI", "KOSDAQ"):
                            items = raw_idx[mkt]
                            if isinstance(items, dict) and len(items) >= sma_w:
                                s = pd.Series(
                                    {pd.Timestamp(k): float(v) for k, v in items.items()},
                                    dtype=float,
                                ).sort_index()
                                parsed_base[mkt] = s
                        if len(parsed_base) == 2:
                            weekly_base_by_mkt = parsed_base
                except Exception:
                    weekly_base_by_mkt = None

            if weekly_base_by_mkt is not None:
                live_idx = fetch_realtime_index_quotes()
            else:
                import FinanceDataReader as fdr

                start_str = (today_date - timedelta(days=365)).strftime("%Y-%m-%d")
                end_str = today_date.strftime("%Y-%m-%d")

                with ThreadPoolExecutor(max_workers=3) as pool:
                    fut_live = pool.submit(fetch_realtime_index_quotes)
                    fut_ks = pool.submit(fdr.DataReader, "KS11", start_str, end_str)
                    fut_kq = pool.submit(fdr.DataReader, "KQ11", start_str, end_str)
                    live_idx = fut_live.result()
                    daily_by_mkt = {
                        "KOSPI": fut_ks.result(),
                        "KOSDAQ": fut_kq.result(),
                    }

                weekly_base_by_mkt = {}
                for mkt in ("KOSPI", "KOSDAQ"):
                    daily = daily_by_mkt[mkt]
                    daily.index = pd.to_datetime(daily.index)
                    weekly_base_by_mkt[mkt] = (
                        pd.to_numeric(daily["Close"], errors="coerce")
                        .resample("W-FRI")
                        .last()
                        .dropna()
                    )

                if is_system_today and all(len(s) >= sma_w for s in weekly_base_by_mkt.values()):
                    try:
                        payload = {
                            mkt: {
                                pd.Timestamp(k).strftime("%Y-%m-%d"): float(v)
                                for k, v in s.items()
                            }
                            for mkt, s in weekly_base_by_mkt.items()
                        }
                        idx_base_path.write_text(
                            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                        )
                    except Exception:
                        pass

            result: dict[str, dict] = {}
            for mkt in ("KOSPI", "KOSDAQ"):
                weekly_close = weekly_base_by_mkt[mkt].copy()

                live_info = live_idx.get(mkt, {})
                live_price = live_info.get("close", np.nan)
                market_status = str(live_info.get("market_status", "UNKNOWN"))
                traded_at = str(live_info.get("traded_at", ""))
                chg_ratio = live_info.get("chg_ratio", np.nan)

                # 장전(PREOPEN) 방어 및 주말/공휴일 중복봉 방지: 실제 체결일(traded_at) 기준 주봉에만 반영
                q_dt = _parse_quote_date(traded_at)
                if (
                    not np.isnan(live_price)
                    and live_price > 0
                    and market_status.upper() != "PREOPEN"
                ):
                    ref_dt = q_dt if q_dt is not None else (today_date if today_date.weekday() < 5 else None)
                    if ref_dt is not None and ref_dt.weekday() < 5:
                        target_fri = ref_dt + timedelta(days=(4 - ref_dt.weekday()))
                        weekly_close.loc[target_fri] = live_price
                        weekly_close = weekly_close.sort_index()

                sma20 = weekly_close.rolling(window=sma_w, min_periods=sma_w).mean()
                cur_close = float(weekly_close.iloc[-1])
                cur_sma20 = float(sma20.iloc[-1])
                is_bull = bool(cur_close > cur_sma20)
                gap_pct = ((cur_close - cur_sma20) / cur_sma20) * 100.0 if cur_sma20 > 0 else 0.0

                result[mkt] = {
                    "close": cur_close,
                    "sma20": cur_sma20,
                    "gap_pct": gap_pct,
                    "chg_ratio": float(chg_ratio) if not np.isnan(chg_ratio) else np.nan,
                    "is_bull": is_bull,
                    "bull": is_bull,
                    "status_label": "진입 가능" if is_bull else "진입 금지 경고",
                    "market_status": market_status,
                    "traded_at": traded_at[:19],
                    "source": "LIVE",
                }
            return result
        except Exception:
            pass

    reg_df = load_index_regime_cache(config=config, cache_dir=cache_dir)
    last = reg_df.iloc[-1]
    last_dt = pd.Timestamp(reg_df.index[-1]).strftime("%Y-%m-%d")
    fallback: dict[str, dict] = {}
    for mkt, key in (("KOSPI", "kospi"), ("KOSDAQ", "kosdaq")):
        curr = float(last[f"{key}_close"])
        sma20 = float(last[f"{key}_sma{sma_w}"])
        is_bull = bool(last[f"{key}_bull"])
        fallback[mkt] = {
            "close": curr,
            "sma20": sma20,
            "gap_pct": (curr / sma20 - 1.0) * 100.0 if sma20 > 0 else 0.0,
            "is_bull": is_bull,
            "bull": is_bull,
            "status_label": "진입 가능" if is_bull else "진입 금지 경고",
            "market_status": "CACHE",
            "traded_at": last_dt,
            "source": "CACHE",
        }
    return fallback


def fetch_realtime_stock_quotes_batch(codes: list[str], batch_size: int = 40) -> dict[str, dict]:
    """네이버 실시간 Polling API로 다수 종목의 당일 장중 OHLCV·거래정지 여부 일괄 조회."""
    norm_codes = list(dict.fromkeys(str(c).zfill(6) for c in codes if str(c).strip()))
    quotes: dict[str, dict] = {}
    for idx in range(0, len(norm_codes), batch_size):
        chunk = norm_codes[idx : idx + batch_size]
        url = f"https://polling.finance.naver.com/api/realtime/domestic/stock/{','.join(chunk)}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            for d in resp.json().get("datas", []):
                code = str(d.get("itemCode", "")).zfill(6)
                stop_info = d.get("tradeStopType") or {}
                if isinstance(stop_info, dict):
                    stop_name = str(stop_info.get("name", "")).upper()
                    stop_code = str(stop_info.get("code", "")).strip()
                else:
                    stop_name = str(stop_info).upper()
                    stop_code = ""
                tradable = str(d.get("tradableStatus", "")).lower()
                is_halted = (stop_name == "HALTED") or (stop_code == "2") or (tradable == "halt")

                close_px = parse_num(d.get("closePriceRaw") or d.get("closePrice"))
                raw_open = parse_num(d.get("openPriceRaw") or d.get("openPrice"))
                raw_high = parse_num(d.get("highPriceRaw") or d.get("highPrice"))
                raw_low = parse_num(d.get("lowPriceRaw") or d.get("lowPrice"))
                vol = parse_num(
                    d.get("accumulatedTradingVolumeRaw") or d.get("accumulatedTradingVolume")
                )
                vol_val = 0.0 if (np.isnan(vol) or vol < 0) else float(vol)
                tv_raw = parse_num(d.get("accumulatedTradingValueRaw"))
                if np.isnan(tv_raw):
                    tv_m = parse_num(d.get("accumulatedTradingValue"))
                    tv = tv_m * 1_000_000.0 if not np.isnan(tv_m) else np.nan
                else:
                    tv = tv_raw
                if np.isnan(tv) and not np.isnan(close_px) and vol_val > 0:
                    tv = close_px * vol_val

                ohl_valid = (
                    not np.isnan(raw_open)
                    and raw_open > 0
                    and not np.isnan(raw_high)
                    and raw_high > 0
                    and not np.isnan(raw_low)
                    and raw_low > 0
                    and not np.isnan(close_px)
                    and close_px > 0
                )

                # 거래량 0 또는 거래정지 시 가짜 O=H=L=C 캔들을 생성하지 않고 NaN으로 유지
                if vol_val > 0 and not is_halted and not np.isnan(close_px) and close_px > 0:
                    open_px = raw_open if (not np.isnan(raw_open) and raw_open > 0) else close_px
                    high_px = max(
                        raw_high if (not np.isnan(raw_high) and raw_high > 0) else close_px,
                        open_px,
                        close_px,
                    )
                    low_px = min(
                        raw_low if (not np.isnan(raw_low) and raw_low > 0) else close_px,
                        open_px,
                        close_px,
                    )
                else:
                    open_px = raw_open if (not np.isnan(raw_open) and raw_open > 0) else np.nan
                    high_px = raw_high if (not np.isnan(raw_high) and raw_high > 0) else np.nan
                    low_px = raw_low if (not np.isnan(raw_low) and raw_low > 0) else np.nan

                mkt_status = str(d.get("marketStatus", "UNKNOWN"))
                session_type = str(d.get("marketSessionType", ""))
                if session_type.lower() == "premarket" and vol_val <= 0:
                    mkt_status = "PREOPEN"

                quotes[code] = {
                    "code": code,
                    "name": d.get("stockName", ""),
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "volume": vol_val,
                    "trade_value": 0.0 if np.isnan(tv) else tv,
                    "chg_ratio": _parse_signed_ratio(d),
                    "market_status": mkt_status,
                    "market_session_type": session_type,
                    "traded_at": str(d.get("localTradedAt", "")),
                    "is_halted": is_halted,
                    "ohl_valid": ohl_valid,
                }
        except Exception:
            continue
    return quotes


def merge_intraday_into_daily(
    daily_df: pd.DataFrame,
    quote: dict | None,
    today: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """일봉 DataFrame 마지막에 당일 실시간 장중 시세를 합성(장전 PREOPEN·거래정지·거래량 0·주말 중복봉 차단)."""
    if quote is None:
        return daily_df
    if quote.get("is_halted", False):
        return daily_df
    mkt_status = str(quote.get("market_status", "")).upper()
    c = quote.get("close", np.nan)
    o = quote.get("open", np.nan)
    h = quote.get("high", np.nan)
    l = quote.get("low", np.nan)
    v = quote.get("volume", np.nan)
    if np.isnan(c) or c <= 0 or np.isnan(o) or o <= 0:
        return daily_df
    if mkt_status == "PREOPEN" or np.isnan(v) or v <= 0:
        return daily_df

    ref_today = (today or pd.Timestamp.now()).normalize()
    q_dt = _parse_quote_date(str(quote.get("traded_at", "")))
    if q_dt is not None:
        if abs((q_dt - ref_today).days) > 7:
            return daily_df
        dt = q_dt
    else:
        dt = ref_today

    # 주말(토/일)에는 신규 중복 일봉을 생성하지 않음
    if dt.weekday() >= 5:
        return daily_df

    df = daily_df.copy()
    h_val = max(h, o, c) if not np.isnan(h) and h > 0 else max(o, c)
    l_val = min(l, o, c) if not np.isnan(l) and l > 0 else min(o, c)
    tv = quote.get("trade_value", np.nan)
    if np.isnan(tv) or tv <= 0:
        tv = c * v
    df.loc[dt, ["open", "high", "low", "close", "volume", "trade_value"]] = [
        float(o),
        float(h_val),
        float(l_val),
        float(c),
        float(v),
        float(tv),
    ]
    return df.sort_index()


def synthesize_provisional_weekly_bar(
    code: str,
    this_week_monday: pd.Timestamp,
    this_week_friday: pd.Timestamp,
    today_date: pd.Timestamp,
    live_quote: dict | None,
) -> pd.DataFrame | None:
    """
    이번 주 월요일~전일 확정 일봉 + 당일 장중 실시간 시세(또는 장 마감 확정 종가)를 결합해
    이번 주 잠정 주봉(1행, W-FRI 인덱스)을 합성한다.
    - 시가 = 주 첫 거래일 시가, 고가 = max, 저가 = min, 종가 = 최신가, 거래량 = 누적합
    - 장전(PREOPEN) 방어: 거래량 0인 당일 빈 봉은 합성하지 않음
    - D-1 거래량 오탐 방어: 당일 정규장이 개장/마감됐으나 당일 거래량이 0(또는 거래정지)이면
      전일 거래량이 당일 거래량(fri_volume)으로 오인되지 않도록 0으로 고정
    """
    try:
        daily = fetch_daily_fdr(
            code,
            this_week_monday.strftime("%Y-%m-%d"),
            today_date.strftime("%Y-%m-%d"),
        )
    except Exception:
        daily = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "trade_value"])

    mkt_status = str(live_quote.get("market_status", "")).upper() if live_quote else ""
    q_vol = float(live_quote.get("volume", 0.0) or 0.0) if live_quote else 0.0
    q_close = float(live_quote.get("close", np.nan)) if live_quote else np.nan
    q_open = float(live_quote.get("open", np.nan)) if live_quote else np.nan
    q_halted = bool(live_quote.get("is_halted", False)) if live_quote else False
    quote_date = _parse_quote_date(str(live_quote.get("traded_at", ""))) if live_quote else None
    if quote_date is None:
        quote_date = today_date if today_date.weekday() < 5 else None

    live_valid = (
        live_quote is not None
        and not q_halted
        and not np.isnan(q_close)
        and q_close > 0
        and not np.isnan(q_open)
        and q_open > 0
        and mkt_status != "PREOPEN"
        and q_vol > 0
        and quote_date is not None
        and quote_date.weekday() < 5
    )
    if live_valid and quote_date is not None and (this_week_monday <= quote_date <= this_week_friday):
        q_high = float(live_quote.get("high", np.nan))
        q_low = float(live_quote.get("low", np.nan))
        q_tv = float(live_quote.get("trade_value", np.nan))
        h_val = max(q_high, q_open, q_close) if (not np.isnan(q_high) and q_high > 0) else max(q_open, q_close)
        l_val = min(q_low, q_open, q_close) if (not np.isnan(q_low) and q_low > 0) else min(q_open, q_close)
        tv_val = q_tv if (not np.isnan(q_tv) and q_tv > 0) else q_close * q_vol
        live_row = pd.DataFrame(
            [
                {
                    "open": q_open,
                    "high": h_val,
                    "low": l_val,
                    "close": q_close,
                    "volume": q_vol,
                    "trade_value": tv_val,
                }
            ],
            index=pd.DatetimeIndex([quote_date], name="Date"),
        )
        if daily.empty:
            daily = live_row
        else:
            daily = daily[daily.index != quote_date]
            daily = pd.concat([daily, live_row]).sort_index()

    if daily.empty:
        return None

    prov = resample_to_weekly(daily)
    if prov.empty:
        return None
    out = prov.loc[[this_week_friday]].copy() if this_week_friday in prov.index else prov.iloc[[-1]].copy()

    # D-1 거래량 오탐 방어: 당일 정규장이 열렸/마감됐으나 당일 거래량이 0(또는 거래정지)인 경우
    today_session_active_zero_vol = (
        live_quote is not None
        and today_date.weekday() < 5
        and quote_date == today_date
        and mkt_status not in ("PREOPEN", "UNKNOWN", "")
        and (q_vol <= 0 or q_halted)
        and (daily.index.max() < today_date)
    )
    if today_session_active_zero_vol:
        out["fri_volume"] = 0.0

    return out


def build_provisional_weekly_df(
    hist_w: pd.DataFrame | None,
    code: str,
    this_week_monday: pd.Timestamp,
    this_week_friday: pd.Timestamp,
    today_date: pd.Timestamp,
    live_quote: dict | None,
    offline: bool = False,
) -> pd.DataFrame | None:
    """확정 주봉 히스토리에 당주 잠정 주봉을 결합해 최신 주봉 DataFrame 반환 (보유 종목 차트 등 공용)."""
    if hist_w is None or hist_w.empty:
        if offline:
            return None
        try:
            start_s = (today_date - timedelta(days=2200)).strftime("%Y-%m-%d")
            ddf = fetch_daily_fdr(code, start_s, today_date.strftime("%Y-%m-%d"))
            if ddf.empty:
                return None
            ddf = merge_intraday_into_daily(ddf, live_quote, today=today_date)
            return resample_to_weekly(ddf)
        except Exception:
            return None

    if offline:
        return hist_w.sort_index()

    prov = synthesize_provisional_weekly_bar(
        code=code,
        this_week_monday=this_week_monday,
        this_week_friday=this_week_friday,
        today_date=today_date,
        live_quote=live_quote,
    )
    if prov is None or prov.empty:
        return hist_w.sort_index()
    combined = pd.concat([hist_w, prov])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined
