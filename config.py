"""주봉 박스상단 3-in-1 실시간 통합 대시보드 전역 설정 및 전략 확정 파라미터."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"
HOLDINGS_CSV_PATH = PROJECT_ROOT / "holdings.csv"
ENV_FILE_PATH = PROJECT_ROOT / ".env"
WEEKLY_MASTER_POSITIONS_PATH = LOGS_DIR / "weekly_master_positions.json"

# 키움 모의투자(MODE=MOCK 전용) 자금 배정 · 포지션 격리 · 이중 안전잠금 정책
STRATEGY_ID_WEEKLY_MASTER = "weekly_box_master"
MOCK_ALLOWED_MODE = "MOCK"
MOCK_ALLOWED_BASE_URL = "https://mockapi.kiwoom.com"
MOCK_STRATEGY_BUDGET_KRW = 15_000_000       # 전략 배정 총액: 1,500만 원
MOCK_PER_STOCK_BUDGET_KRW = 7_500_000       # 종목당 투자금: 750만 원
MOCK_MAX_CONCURRENT_POSITIONS = 2           # 최대 동시 보유 종목: 2종목 (750만 x 2 = 1,500만 한도)
MOCK_POSITION_WEIGHT_PCT = 50.0             # 전략 배정 총액 대비 종목당 비중 (50%)

# 기존 프로젝트 캐시 경로 (읽기 전용 복사 원본 — 절대 수정하지 않음)
LEGACY_BREAKOUT_CACHE_DIR = Path(r"C:\Users\user\Desktop\weekly_box_breakout\data_cache")
LEGACY_PULLBACK_CACHE_DIR = Path(r"C:\Users\user\Desktop\weekly_box_pullback\data_cache")

# 한국 표준시 (KST, UTC+9)
KST = timezone(timedelta(hours=9))

# 보유 종목 전략 식별자
STRATEGY_SECTION1 = "SECTION1_BREAKOUT"
STRATEGY_SECTION2 = "SECTION2_DAILY_PULLBACK"
STRATEGY_SECTION3 = "SECTION3_WEEKLY_PULLBACK"


@dataclass
class MasterConfig:
    # 1. 키움 원본 주봉 박스상단 수식 파라미터 (기간 = 45, R = 2)
    period: int = 45
    r: int = 2

    # 2. 공통 유니버스 가격·거래량 필터 (대상변경 기준)
    min_price: int = 2_500
    max_price: int = 300_000
    min_daily_vol: int = 70_000
    candidate_min_daily_vol: int = 55_000  # 장중 14:30 마감 70,000주 돌파 예상 후보 하한

    # 3. 시장 국면 필터 (KOSPI/KOSDAQ 20주선)
    use_market_regime: bool = True
    market_regime_sma_weeks: int = 20

    # 4. 섹션 1 — 1차 주봉 돌파 (최종 1안 확정)
    min_soft_score: int = 60
    max_box_gap: float | None = None
    take_profit_pct: float = 0.40
    section1_stop_loss_pct: float = -0.15  # max(박스상단, 매수가 * 0.85)

    # 5대 Hard Filter 파라미터 (36종목 실증 정밀 보정판)
    f1_min_52w_pre_ratio: float = 0.80
    f1_min_52w_t1_ratio: float = 0.75
    f1_lookback_weeks: int = 52
    f1_max_prior_same_box_signals: int = 1
    f1_same_box_tol: float = 0.02

    f2_bearish_drop_pct: float = -0.03
    f2_bearish_body_pct: float = -0.05
    f2_extreme_drop_pct: float = -0.10
    f2_extreme_drop_min_vol_ratio: float = 0.30

    f3_max_upper_wick: float = 0.13
    f3_surge_exception_pct: float = 0.40

    f4_sma120_lookback: int = 8
    f4_sma120_min_ratio: float = 0.98
    f4_strong_vol_mult: float = 2.0

    f5_min_vol_mult: float = 1.0
    f5_min_trade_value: float = 5_000_000_000.0
    f5_check_trade_value: bool = True

    # 이평선 및 지표 기간
    sma_period: int = 120
    ema_period: int = 224
    vol_ma_period: int = 20
    hhv_period: int = 52
    hhv_min_periods: int = 26

    # Soft Score 배점 (100점 만점)
    score_ma_aligned: int = 25
    score_candle_sig: int = 25
    score_vol_high: int = 25
    score_vol_mid: int = 15
    score_box_gap: int = 15
    score_consolidation: int = 10
    score_consolidation_weeks: int = 60

    # 5. 섹션 2 (일봉 눌림 모드 A) & 섹션 3 (주봉 눌림 모드 B)
    max_lookback_days: int = 40            # 모드 A: 1차 매수 후 최대 40거래일
    max_lookback_weeks: int = 8            # 모드 B: 1차 매수 후 최대 8주
    min_body_pct: float = 0.01             # 반등 양봉 최소 몸통 비율 (1.0%)
    allow_reclaim_entry: bool = True       # True: 확장모드(재돌파 포함), False: 엄격모드
    strict_daily_support: bool = True      # 모드 A: 모든 일봉 종가 >= entry_box_top
    prior_tp_invalidation_pct: float = 0.40
    section2_stop_loss_pct: float = -0.10  # 모드 A: max(박스상단, 매수가 * 0.90)
    section3_stop_loss_pct: float | None = None  # 모드 B: 박스상단 종가 이탈 단독

    # 6. 신뢰도 등급 기준 (100점 만점)
    grade_s_min: int = 85
    grade_a_min: int = 70
    grade_b_min: int = 60

    # 7. 보유 종목 감시 및 장중 자동 갱신 설정
    holding_sl_warn_pct: float = 0.03      # 손절가 대비 +3% 이내 접근 시 [손절 주의]
    watch_interval_minutes: int = 10
    market_open_hhmm: tuple[int, int] = (9, 0)
    market_close_hhmm: tuple[int, int] = (15, 30)

    # 8. 캐시 기본 파일 구간
    cache_start: str = "2014-01-01"
    cache_end: str = "2026-12-08"

    # 9. 대상 시장
    allowed_markets: tuple[str, ...] = field(default_factory=lambda: ("KOSPI", "KOSDAQ"))


@dataclass(frozen=True)
class MockTradingConfig:
    """키움 모의투자(MODE=MOCK 전용) 자금 배정·포지션 격리·이중 안전잠금 설정."""

    strategy_id: str = STRATEGY_ID_WEEKLY_MASTER
    allowed_mode: str = MOCK_ALLOWED_MODE
    allowed_base_url: str = MOCK_ALLOWED_BASE_URL
    live_order_blocked: bool = True
    strategy_budget_krw: int = MOCK_STRATEGY_BUDGET_KRW
    per_stock_budget_krw: int = MOCK_PER_STOCK_BUDGET_KRW
    max_concurrent_positions: int = MOCK_MAX_CONCURRENT_POSITIONS
    position_weight_pct: float = MOCK_POSITION_WEIGHT_PCT
    isolate_strategy_positions: bool = True
    positions_ledger_path: Path = WEEKLY_MASTER_POSITIONS_PATH


DEFAULT_CONFIG = MasterConfig()
DEFAULT_MOCK_TRADING_CONFIG = MockTradingConfig()
