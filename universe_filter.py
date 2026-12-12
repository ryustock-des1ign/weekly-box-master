"""대상변경 16개 제외종목 실시간 이중 필터링 및 기본 가격·거래량 필터."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests

from config import DATA_CACHE_DIR, DEFAULT_CONFIG, MasterConfig


HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# 대상변경 16개 제외 항목 (반드시 제외)
EXCLUDED_FLAGS: set[str] = {
    "is_administrative",              # 1. 관리종목
    "is_investment_warning",          # 2. 투자경고/위험
    "is_preferred",                   # 3. 우선주
    "is_trading_halted",              # 4. 거래정지
    "is_investment_attention_issue",  # 5. 환기종목 (투자주의환기종목)
    "is_liquidation_trading",         # 6. 정리매매
    "is_unfaithful_disclosure",       # 7. 불성실공시기업
    "is_etf",                         # 8. ETF
    "is_spac",                        # 9. 스팩 (SPAC)
    "is_etn",                         # 10. ETN
    "is_ultra_low_liquidity",         # 11. 초저유동성종목
    "is_ex_dividend",                 # 12. 배당락종목
    "is_ex_rights",                   # 13. 권리락종목
    "is_short_overheated",            # 14. 공매도과열종목
    "is_short_term_overheat_notice",  # 15. 단기과열예고종목
    "is_warning_notice",              # 16. 경고예고종목
}

# 대상변경 6개 허용 항목 (제외하지 않음)
ALLOWED_FLAGS: set[str] = {
    "is_no_margin_loan",          # 담보대출불가능종목
    "is_margin_100",              # 증거금 100% 종목
    "is_investment_caution",      # 투자주의
    "is_short_term_overheated",   # 단기과열종목
    "is_stock_lending_available", # 대주가능종목
    "is_abnormal_surge",          # 이상급등종목
}

# 실시간 공시·시장경보 키워드 매칭 (투자주의·단기과열 지정 자체는 허용)
EXCLUDED_DISCLOSURE_KEYWORDS: list[tuple[str, str]] = [
    ("관리종목", "관리종목"),
    ("투자경고종목 지정예고", "경고예고"),
    ("투자경고종목 지정", "투자경고"),
    ("투자위험종목 지정", "투자위험"),
    ("투자주의환기종목", "환기종목"),
    ("단기과열종목 지정예고", "단기과열예고"),
    ("공매도 과열종목 지정", "공매도과열"),
    ("정리매매", "정리매매"),
    ("거래정지", "거래정지"),
    ("불성실공시법인 지정", "불성실공시"),
    ("배당락", "배당락"),
    ("권리락", "권리락"),
    ("초저유동성", "초저유동성"),
]


def filter_universe_meta(
    stock_meta: dict,
    config: MasterConfig = DEFAULT_CONFIG,
) -> bool:
    """KOSPI/KOSDAQ 보통주 중 대상변경 16개 제외 항목 차단."""
    if stock_meta.get("market") not in config.allowed_markets:
        return False
    for flag in EXCLUDED_FLAGS:
        if stock_meta.get(flag, False):
            return False
    return True


def infer_meta_from_krx_listing(row: dict) -> dict:
    """KRX/FDR 종목 리스팅 행에서 기본 메타 플래그 추론."""
    code = str(row.get("Code", row.get("Symbol", ""))).zfill(6)
    name = str(row.get("Name", ""))
    market = str(row.get("Market", "")).upper()
    if market.startswith("KOSDAQ"):
        market = "KOSDAQ"
    elif market.startswith("KOSPI"):
        market = "KOSPI"

    dept = str(row.get("Dept", ""))
    # KRX 6자리 종목코드는 보통주 끝자리 '0', 우선주 끝자리 '5/7/9/K/L/M' 등 비-'0'으로 엄격 구분
    # (성우·에코글로우 등 '우'로 끝나는 보통주 오탐 차단)
    is_preferred = (
        (len(code) == 6 and not code.endswith("0"))
        or name.endswith("우B")
        or name.endswith("우(전환)")
        or bool(re.search(r"\d우[A-Z]?$", name))
        or (len(code) != 6 and name.endswith("우"))
    )
    is_spac = ("스팩" in name) or ("SPAC" in name.upper()) or ("SPAC" in dept.upper())
    is_etf = bool(row.get("is_etf", False)) or ("ETF" in dept.upper())
    is_etn = bool(row.get("is_etn", False)) or ("ETN" in name.upper()) or ("ETN" in dept.upper())
    is_administrative = "관리종목" in dept
    is_investment_attention_issue = "투자주의환기" in dept
    is_liquidation = "정리매매" in dept

    return {
        "code": code,
        "name": name,
        "market": market,
        "is_preferred": is_preferred,
        "is_spac": is_spac,
        "is_etf": is_etf,
        "is_etn": is_etn,
        "is_administrative": is_administrative,
        "is_investment_attention_issue": is_investment_attention_issue,
        "is_investment_warning": bool(row.get("is_investment_warning", False)),
        "is_trading_halted": bool(row.get("is_trading_halted", False)),
        "is_liquidation_trading": is_liquidation or bool(row.get("is_liquidation_trading", False)),
        "is_unfaithful_disclosure": bool(row.get("is_unfaithful_disclosure", False)),
        "is_ultra_low_liquidity": bool(row.get("is_ultra_low_liquidity", False)),
        "is_ex_dividend": bool(row.get("is_ex_dividend", False)),
        "is_ex_rights": bool(row.get("is_ex_rights", False)),
        "is_short_overheated": bool(row.get("is_short_overheated", False)),
        "is_short_term_overheat_notice": bool(row.get("is_short_term_overheat_notice", False)),
        "is_warning_notice": bool(row.get("is_warning_notice", False)),
    }


def apply_basic_price_volume_filter(
    weekly_df: pd.DataFrame,
    config: MasterConfig = DEFAULT_CONFIG,
    max_price_override: int | None = None,
) -> pd.Series:
    """가격 범위(2,500~300,000원) 및 매수일 일봉 거래량(>=70,000주) 기본 필터."""
    max_p = max_price_override if max_price_override is not None else config.max_price
    return (
        (weekly_df["close"] >= config.min_price)
        & (weekly_df["close"] <= max_p)
        & (weekly_df["fri_volume"] >= config.min_daily_vol)
    )


def fetch_realtime_excluded_management_codes(
    cache_dir: Path = DATA_CACHE_DIR,
    use_cache: bool = True,
) -> set[str]:
    """KRX 관리종목(FDR) + 네이버 관리종목 API(KOSPI/KOSDAQ)에서 실시간 관리종목 코드 수집 (당일 JSON 캐싱)."""
    meta_dir = cache_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    today_iso = datetime.now().strftime("%Y-%m-%d")
    cache_path = meta_dir / f"exclusions_{today_iso}.json"
    if use_cache and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            codes = raw.get("management_codes") if isinstance(raw, dict) else raw
            if isinstance(codes, list) and len(codes) > 0:
                return {str(c).zfill(6) for c in codes}
        except Exception:
            pass

    excluded: set[str] = set()

    def _fetch_fdr_admin() -> set[str]:
        res: set[str] = set()
        try:
            import FinanceDataReader as fdr

            adm = fdr.StockListing("KRX-ADMINISTRATIVE")
            if not adm.empty and "Symbol" in adm.columns:
                res.update(adm["Symbol"].astype(str).str.zfill(6).tolist())
        except Exception:
            pass
        return res

    def _fetch_naver_mgmt(mkt: str) -> set[str]:
        res: set[str] = set()
        for page in range(1, 5):
            try:
                url = f"https://m.stock.naver.com/api/stocks/management/{mkt}?page={page}&pageSize=100"
                resp = requests.get(url, headers=HEADERS, timeout=6)
                if resp.status_code != 200:
                    break
                stocks = resp.json().get("stocks", [])
                if not stocks:
                    break
                for st in stocks:
                    code = str(st.get("itemCode", "")).zfill(6)
                    if code:
                        res.add(code)
                if len(stocks) < 100:
                    break
            except Exception:
                break
        return res

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_fetch_fdr_admin),
            pool.submit(_fetch_naver_mgmt, "KOSPI"),
            pool.submit(_fetch_naver_mgmt, "KOSDAQ"),
        ]
        for fut in futs:
            excluded.update(fut.result())

    if excluded and use_cache:
        try:
            cache_path.write_text(
                json.dumps({"date": today_iso, "management_codes": sorted(excluded)}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    return excluded


def load_live_filtered_universe(
    config: MasterConfig = DEFAULT_CONFIG,
    cache_dir: Path = DATA_CACHE_DIR,
    offline: bool = False,
) -> pd.DataFrame:
    """실시간 KRX 리스팅 + 관리종목 리스트에 대상변경 1차 필터 적용 (당일 메타 캐시 재사용)."""
    filtered_cache = cache_dir / "krx_universe_filtered.parquet"
    raw_cache = cache_dir / "krx_listing_raw.parquet"
    meta_dir = cache_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    today_iso = datetime.now().strftime("%Y-%m-%d")
    daily_univ_cache = meta_dir / f"universe_filtered_{today_iso}.parquet"

    if offline and filtered_cache.exists():
        df = pd.read_parquet(filtered_cache)
        df["code"] = df["code"].astype(str).str.zfill(6)
        return df

    if not offline and daily_univ_cache.exists():
        try:
            df = pd.read_parquet(daily_univ_cache)
            if not df.empty and {"code", "name", "market"}.issubset(df.columns):
                df["code"] = df["code"].astype(str).str.zfill(6)
                return df
        except Exception:
            pass

    raw_listing = None
    if not offline:
        try:
            import FinanceDataReader as fdr

            raw_listing = fdr.StockListing("KRX")
        except Exception:
            raw_listing = None

    if raw_listing is None or raw_listing.empty:
        if raw_cache.exists():
            raw_listing = pd.read_parquet(raw_cache)
        elif filtered_cache.exists():
            df = pd.read_parquet(filtered_cache)
            df["code"] = df["code"].astype(str).str.zfill(6)
            return df
        else:
            raise FileNotFoundError(f"KRX 종목 리스팅 캐시가 없습니다: {cache_dir}")

    admin_codes = set() if offline else fetch_realtime_excluded_management_codes(cache_dir=cache_dir, use_cache=True)

    kept: list[dict] = []
    for _, row in raw_listing.iterrows():
        meta = infer_meta_from_krx_listing(row.to_dict())
        if meta["code"] in admin_codes:
            meta["is_administrative"] = True
        if filter_universe_meta(meta, config=config):
            kept.append(
                {
                    "code": meta["code"],
                    "name": meta["name"],
                    "market": meta["market"],
                    "dept": str(row.get("Dept", "")),
                }
            )
    out_df = pd.DataFrame(kept).drop_duplicates(subset=["code"]).reset_index(drop=True)
    if not offline and not out_df.empty:
        try:
            out_df.to_parquet(daily_univ_cache, index=False)
        except Exception:
            pass
    return out_df


def check_candidate_realtime_exclusions(
    code: str,
    quote: dict | None = None,
    recent_avg_daily_vol: float = np.nan,
    timeout: float = 4.5,
) -> list[str]:
    """
    후보 종목 2차 실시간 이중 제외 검증 (대상변경 16개 항목):
      - 거래정지 (realtime polling + Naver basic API)
      - 초저유동성종목 (최근 20주 일평균 거래량 < 1,000주)
      - 최근 14일 내 투자경고/위험/경고예고/단기과열예고/공매도과열/정리매매/불성실공시/배당락/권리락 공시
    """
    code = str(code).zfill(6)
    reasons: list[str] = []

    if quote and quote.get("is_halted", False):
        reasons.append("거래정지")
    if not np.isnan(recent_avg_daily_vol) and recent_avg_daily_vol < 1000:
        reasons.append("초저유동성")

    # 1) 네이버 종목 기본 정보 API (관리종목·거래정지·시장경보)
    try:
        basic_url = f"https://m.stock.naver.com/api/stock/{code}/basic"
        resp = requests.get(basic_url, headers=HEADERS, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            status = str(data.get("marketStatus", ""))
            tradable_status = str(data.get("tradableStatus", "")).lower()
            stop_info = data.get("tradeStopType") or {}
            stop_code = str(stop_info.get("code", "")).strip() if isinstance(stop_info, dict) else ""
            stop_name = str(stop_info.get("name", "")).upper() if isinstance(stop_info, dict) else str(stop_info).upper()

            if bool(data.get("isManagement", False)) and "관리종목" not in reasons:
                reasons.append("관리종목")

            blob = " ".join(
                str(data.get(k, ""))
                for k in (
                    "stockName",
                    "stockExchangeName",
                    "marketStatus",
                    "stockEndType",
                    "investmentAlert",
                    "tradeStopType",
                    "tradableStatus",
                )
            )
            if (
                "TRADE_STOP" in status.upper()
                or stop_name == "HALTED"
                or stop_code == "2"
                or tradable_status == "halt"
                or "HALTED" in blob.upper()
                or "거래정지" in blob
            ):
                if "거래정지" not in reasons:
                    reasons.append("거래정지")
            for kw, label in EXCLUDED_DISCLOSURE_KEYWORDS:
                if kw == "투자경고종목 지정" and "투자경고종목 지정예고" in blob:
                    continue
                if kw in blob and label not in reasons:
                    reasons.append(label)
    except Exception:
        pass

    # 2) 네이버 종목 공시 API (최근 14일 시장조치/권리 이벤트, datetime 필드 정확 파싱)
    cutoff = pd.Timestamp.now().normalize() - timedelta(days=14)
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/disclosure?page=1&pageSize=10"
        resp2 = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp2.status_code == 200:
            items = resp2.json()
            if isinstance(items, dict):
                items = items.get("disclosures", items.get("list", items.get("items", [])))
            if isinstance(items, list):
                for it in items[:10]:
                    title = str(it.get("title", "") or it.get("subject", ""))
                    dt_str = str(
                        it.get("datetime", "") or it.get("date", "") or it.get("reDate", "")
                    )
                    if dt_str:
                        digits = re.sub(r"[^0-9]", "", dt_str)[:8]
                        if len(digits) == 8:
                            try:
                                if pd.to_datetime(digits, format="%Y%m%d") < cutoff:
                                    continue
                            except Exception:
                                pass
                    if re.search(r"해제|철회|거래재개", title):
                        continue
                    for kw, label in EXCLUDED_DISCLOSURE_KEYWORDS:
                        if kw == "투자경고종목 지정" and "투자경고종목 지정예고" in title:
                            continue
                        if kw in title and label not in reasons:
                            reasons.append(label)
    except Exception:
        pass

    return reasons
