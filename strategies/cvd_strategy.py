"""
CVD Divergence Strategy - Python Implementation
Converted from Pine Script strategy

This strategy detects divergences between price and Cumulative Volume Delta (CVD)
and uses ATR-based dynamic stop loss and take profit levels.

GPU Acceleration (AMD Radeon RX 580 / any OpenCL device):
  The ML sliding-window grid search can run on the GPU via PyOpenCL.
  Install with:  pip install pyopencl
  The strategy auto-detects your GPU (preferring AMD) and falls back to CPU
  if PyOpenCL is not installed or no compatible device is found.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from zoneinfo import ZoneInfo
from strategies import BaseStrategy

# ── Optional GPU support ────────────────────────────────────────────────────
try:
    import pyopencl as cl
    _PYOPENCL_AVAILABLE = True
except ImportError:
    _PYOPENCL_AVAILABLE = False
    cl = None  # type: ignore

# Eastern Time zone used for the end-of-day close rule
_ET = ZoneInfo('America/New_York')

# ── OpenCL kernel ────────────────────────────────────────────────────────────
# One work-item per parameter combination.
# Each item independently replays the full CVD simulation on the window and
# writes its score to the output array.
_OPENCL_KERNEL = r"""
__kernel void grid_search(
    __global const float* price_high,
    __global const float* price_high_prev,
    __global const float* cvd_low,
    __global const float* cvd_low_prev,
    __global const float* price_low,
    __global const float* price_low_prev,
    __global const float* cvd_high,
    __global const float* cvd_high_prev,
    __global const float* atr_arr,
    __global const float* high_arr,
    __global const float* low_arr,
    __global const float* close_arr,
    const int   n_candles,
    const int   min_idx,
    __global const float* am_vals,
    __global const float* rr_vals,
    __global const int*   cc_vals,
    __global const int*   oe_vals,
    const int n_am,
    const int n_rr,
    const int n_cc,
    const int n_oe,
    __global float* scores
) {
    int gid = get_global_id(0);
    if (gid >= n_am * n_rr * n_cc * n_oe) return;

    /* Decode combination index (row-major: am outermost, oe innermost) */
    int tmp  = gid;
    int oe_i = tmp % n_oe; tmp /= n_oe;
    int cc_i = tmp % n_cc; tmp /= n_cc;
    int rr_i = tmp % n_rr; tmp /= n_rr;
    int am_i = tmp;

    float am = am_vals[am_i];
    float rr = rr_vals[rr_i];
    int   cc = cc_vals[cc_i];
    int   oe = oe_vals[oe_i];

    float score  = 0.0f;
    int   trades = 0;

    int bull_cnt = 0, bear_cnt = 0;
    int in_trade = 0, dir = 0;
    float t_sl = 0.0f, t_tp = 0.0f;
    int opp_cnt = 0;

    for (int i = 0; i < n_candles; i++) {

        /* ── Divergence detection ── */
        int bull = 0, bear = 0;
        if (i >= min_idx) {
            float ph  = price_high[i],      php = price_high_prev[i];
            float cl_ = cvd_low[i],         clp = cvd_low_prev[i];
            float pl  = price_low[i],       plp = price_low_prev[i];
            float ch  = cvd_high[i],        chp = cvd_high_prev[i];

            if (!isnan(ph)  && !isnan(php) &&
                !isnan(cl_) && !isnan(clp) &&
                !isnan(pl)  && !isnan(plp) &&
                !isnan(ch)  && !isnan(chp)) {
                bull = (ph > php) & (cl_ < clp);
                bear = (pl < plp) & (ch  > chp);
            }
        }

        if      (bull & !bear) { bull_cnt++; bear_cnt  = 0; }
        else if (bear & !bull) { bear_cnt++; bull_cnt  = 0; }
        else                   { bull_cnt  = 0; bear_cnt = 0; }

        /* ── ATR guard ── */
        float a = atr_arr[i];
        if (isnan(a) || a == 0.0f) continue;

        float sl_d = a * am;
        float tp_d = sl_d * rr;

        /* ── Manage open trade ── */
        int skip_entry = 0;
        if (in_trade) {
            if (dir == 1) {   /* long */
                if (low_arr[i] <= t_sl) {
                    score -= 1.0f; trades++; in_trade = 0; opp_cnt = 0; skip_entry = 1;
                } else if (high_arr[i] >= t_tp) {
                    score += rr;   trades++; in_trade = 0; opp_cnt = 0; skip_entry = 1;
                } else {
                    opp_cnt = (bear & !bull) ? opp_cnt + 1 : (!bear ? 0 : opp_cnt);
                    if (opp_cnt >= oe) { in_trade = 0; opp_cnt = 0; }
                }
            } else {          /* short */
                if (high_arr[i] >= t_sl) {
                    score -= 1.0f; trades++; in_trade = 0; opp_cnt = 0; skip_entry = 1;
                } else if (low_arr[i] <= t_tp) {
                    score += rr;   trades++; in_trade = 0; opp_cnt = 0; skip_entry = 1;
                } else {
                    opp_cnt = (bull & !bear) ? opp_cnt + 1 : (!bull ? 0 : opp_cnt);
                    if (opp_cnt >= oe) { in_trade = 0; opp_cnt = 0; }
                }
            }
        }

        /* ── New entry (flat only) ── */
        if (!in_trade && !skip_entry) {
            if (bull_cnt >= cc) {
                t_sl = close_arr[i] - sl_d;
                t_tp = close_arr[i] + tp_d;
                dir = 1; in_trade = 1; bull_cnt = 0; opp_cnt = 0;
            } else if (bear_cnt >= cc) {
                t_sl = close_arr[i] + sl_d;
                t_tp = close_arr[i] - tp_d;
                dir = -1; in_trade = 1; bear_cnt = 0; opp_cnt = 0;
            }
        }
    }

    scores[gid] = (trades == 0) ? -1.0e30f : score / (float)trades;
}
"""


class CVDDivergenceStrategy(BaseStrategy):
    """
    CVD Divergence Strategy

    Entry Logic:
    - LONG:  Price makes higher high BUT CVD makes lower low (bullish divergence)
             Requires X consecutive one-sided signals (default 3)
    - SHORT: Price makes lower low BUT CVD makes higher high (bearish divergence)
             Requires X consecutive one-sided signals (default 3)

    Exit Logic:
    - ATR-based stop loss and take profit
    - Opposite divergence exit (if X opposite signals detected, default 2)
    - Cannot exit in same candle as entry
    - End-of-day close: forces any open position closed at close_time_et

    Parameters:
    - lookback            : Period for divergence detection (default 7)
    - consecutive_candles : Required consecutive one-sided signals for entry (default 3)
    - atr_length          : ATR calculation period (default 100)
    - atr_multiplier      : ATR multiplier for stop loss distance (default 1.5)
    - risk_reward_ratio   : Take profit as multiple of stop loss distance (default 2.0)
    - opposite_exit_count : Consecutive opposite signals to force exit (default 2)
    - close_time_et       : Force-close all positions at this time each day,
                            "HH:MM" 24-hour Eastern Time (default "18:58")
    """

    def __init__(self,
                 lookback=7,
                 consecutive_candles=3,
                 atr_length=100,
                 atr_multiplier=1.5,
                 risk_reward_ratio=2.0,
                 opposite_exit_count=2,
                 close_time_et="18:58"):
        super().__init__()
        self.lookback = lookback
        self.consecutive_candles = consecutive_candles
        self.atr_length = atr_length
        self.atr_multiplier = atr_multiplier
        self.risk_reward_ratio = risk_reward_ratio
        self.opposite_exit_count = opposite_exit_count

        # Parse close time
        _h, _m = close_time_et.split(':')
        self._close_hour_et = int(_h)
        self._close_minute_et = int(_m)

        # Divergence counting state
        self.bullish_div_count = 0
        self.bearish_div_count = 0
        self.opposite_while_long = 0
        self.opposite_while_short = 0
        self.entry_bar = None

    # ──────────────────────────────────────────────────────────────────
    # Indicator helpers
    # ──────────────────────────────────────────────────────────────────

    def _calculate_cvd(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Cumulative Volume Delta"""
        delta = np.where(data['close'] > data['open'],
                         data['volume'],
                         np.where(data['close'] < data['open'],
                                  -data['volume'],
                                  0))
        return pd.Series(delta, index=data.index).cumsum()

    def _calculate_atr(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Average True Range"""
        high, low, close = data['high'], data['low'], data['close']
        tr = pd.concat([high - low,
                        (high - close.shift(1)).abs(),
                        (low  - close.shift(1)).abs()], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    def init(self, data: pd.DataFrame):
        """Initialize strategy with data and pre-calculate all indicators"""
        super().init(data)

        self.data['cvd'] = self._calculate_cvd(self.data)
        self.data['atr'] = self._calculate_atr(self.data, self.atr_length)

        # Rolling highs/lows for divergence detection – current window
        self.data['price_high'] = self.data['high'].rolling(window=self.lookback).max()
        self.data['price_low']  = self.data['low'].rolling(window=self.lookback).min()
        self.data['cvd_high']   = self.data['cvd'].rolling(window=self.lookback).max()
        self.data['cvd_low']    = self.data['cvd'].rolling(window=self.lookback).min()

        # Previous window (shifted by lookback)
        self.data['price_high_prev'] = self.data['high'].shift(self.lookback).rolling(window=self.lookback).max()
        self.data['price_low_prev']  = self.data['low'].shift(self.lookback).rolling(window=self.lookback).min()
        self.data['cvd_high_prev']   = self.data['cvd'].shift(self.lookback).rolling(window=self.lookback).max()
        self.data['cvd_low_prev']    = self.data['cvd'].shift(self.lookback).rolling(window=self.lookback).min()

    # ──────────────────────────────────────────────────────────────────
    # EOD helpers
    # ──────────────────────────────────────────────────────────────────

    def _to_et(self, ts) -> object:
        """Convert a pandas Timestamp to an ET-aware datetime."""
        ts = pd.Timestamp(ts)
        if ts.tzinfo is not None:
            return ts.astimezone(_ET)
        return ts.tz_localize('UTC').astimezone(_ET)

    def _get_et(self, index: int):
        return self._to_et(self.data.iloc[index]['timestamp'])

    def _is_past_close_time(self, index: int) -> bool:
        """Return True if the candle's ET time is at or past the configured close time."""
        ts_et = self._get_et(index)
        return (ts_et.hour > self._close_hour_et or
                (ts_et.hour == self._close_hour_et and
                 ts_et.minute >= self._close_minute_et))

    # ──────────────────────────────────────────────────────────────────
    # Divergence detection
    # ──────────────────────────────────────────────────────────────────

    def _detect_divergence(self, index: int) -> tuple:
        """Return (bullish_detected, bearish_detected)."""
        if index < self.lookback * 2:
            return False, False
        row = self.data.iloc[index]
        bullish = (row['price_high'] > row['price_high_prev'] and
                   row['cvd_low']   < row['cvd_low_prev'])
        bearish = (row['price_low'] < row['price_low_prev'] and
                   row['cvd_high']  > row['cvd_high_prev'])
        return bullish, bearish

    # ──────────────────────────────────────────────────────────────────
    # Core strategy interface
    # ──────────────────────────────────────────────────────────────────

    def generate_signals(self, index: int) -> Optional[Dict]:
        """Generate entry signals based on consecutive one-sided divergences."""

        if index < self.lookback * 2:
            return None

        # Divergence counting
        bullish_detected, bearish_detected = self._detect_divergence(index)

        if bullish_detected and not bearish_detected:
            self.bullish_div_count += 1
            self.bearish_div_count = 0
        elif bearish_detected and not bullish_detected:
            self.bearish_div_count += 1
            self.bullish_div_count = 0
        else:
            self.bullish_div_count = 0
            self.bearish_div_count = 0

        current = self.data.iloc[index]
        atr = current['atr']
        if pd.isna(atr) or atr == 0:
            return None
        sl_dist = atr * self.atr_multiplier
        tp_dist = sl_dist * self.risk_reward_ratio

        if self.bullish_div_count >= self.consecutive_candles:
            stop_loss   = current['close'] - sl_dist
            take_profit = current['close'] + tp_dist

            self.bullish_div_count = 0
            self.opposite_while_long = 0
            self.entry_bar = index

            return {'direction': 'long', 'stop_loss': stop_loss, 'take_profit': take_profit}

        if self.bearish_div_count >= self.consecutive_candles:
            stop_loss   = current['close'] + sl_dist
            take_profit = current['close'] - tp_dist

            self.bearish_div_count = 0
            self.opposite_while_short = 0
            self.entry_bar = index

            return {'direction': 'short', 'stop_loss': stop_loss, 'take_profit': take_profit}

        return None

    def check_exit(self, index: int, position_direction: str) -> Optional[str]:
        """
        Check for exit signals.
        Priority order:
          1. Same-candle guard (never exit on entry candle)
          2. End-of-day close  → 'end_of_day_close'
          3. Opposite divergence → 'opposite_divergence'
        """

        # 1. Never exit on the same candle we entered
        if self.entry_bar is not None and index == self.entry_bar:
            return None

        if index < self.lookback * 2:
            return None

        # 2. End-of-day forced close
        if self._is_past_close_time(index):
            return 'end_of_day_close'

        # 3. Opposite-divergence exit
        bullish_detected, bearish_detected = self._detect_divergence(index)

        if position_direction == 'long':
            if bearish_detected and not bullish_detected:
                self.opposite_while_long += 1
            elif not bearish_detected:
                self.opposite_while_long = 0

            if self.opposite_while_long >= self.opposite_exit_count:
                self.opposite_while_long = 0
                return 'opposite_divergence'

        elif position_direction == 'short':
            if bullish_detected and not bearish_detected:
                self.opposite_while_short += 1
            elif not bullish_detected:
                self.opposite_while_short = 0

            if self.opposite_while_short >= self.opposite_exit_count:
                self.opposite_while_short = 0
                return 'opposite_divergence'

        return None


# ──────────────────────────────────────────────────────────────────────
# Preset variants
# ──────────────────────────────────────────────────────────────────────

class CVDDivergenceStrategyAggressive(CVDDivergenceStrategy):
    """Aggressive version with tighter parameters"""
    def __init__(self):
        super().__init__(
            lookback=7,
            consecutive_candles=2,
            atr_length=50,
            atr_multiplier=1.0,
            risk_reward_ratio=1.5,
            opposite_exit_count=1,
            close_time_et="18:58",
        )


class CVDDivergenceStrategyConservative(CVDDivergenceStrategy):
    """Conservative version with safer parameters"""
    def __init__(self):
        super().__init__(
            lookback=10,
            consecutive_candles=5,
            atr_length=100,
            atr_multiplier=2.0,
            risk_reward_ratio=3.0,
            opposite_exit_count=3,
            close_time_et="18:58",
        )


# ──────────────────────────────────────────────────────────────────────
# ML sliding-window variant
# ──────────────────────────────────────────────────────────────────────

class CVDDivergenceStrategyML(CVDDivergenceStrategy):
    """
    CVD Divergence Strategy with Sliding Window Parameter Optimization

    Every `retrain_every` candles, a grid search is run over key parameters
    on the most recent `window_size` candles. The combo that scores best
    (highest average reward per trade) is applied going forward until the
    next retrain. No lookahead bias — only past data is used at each retrain.

    GPU Acceleration:
        When use_gpu=True (default) and PyOpenCL is installed, the grid search
        runs in parallel on your GPU (RX 580 or any OpenCL-compatible device).
        Each work-item handles one parameter combination independently.
        Falls back to CPU automatically if GPU is unavailable.

        Install PyOpenCL with:  pip install pyopencl

    Parameters optimized dynamically:
    - atr_multiplier      : Base stop loss distance as ATR multiple
    - risk_reward_ratio   : Base take profit as multiple of stop loss
    - consecutive_candles : Consecutive divergence signals required for entry
    - opposite_exit_count : Opposite signals needed to force exit

    Fixed parameters (set at construction):
    - lookback            : Divergence detection period
    - atr_length          : ATR smoothing period
    - close_time_et       : Forced EOD close time in ET ("HH:MM")
    - window_size         : Candles of history used for each retrain
    - retrain_every       : How often (in candles) to retrain
    - use_gpu             : Whether to attempt GPU acceleration (default True)
    """

    # Parameter grid searched at each retrain
    PARAM_GRID = {
        'atr_multiplier':      [1,1.5,2,2.5,3,3.5,4,4.5,5],
        'risk_reward_ratio':   [0.5,0.75,1,1.25,1.35,1.45,1.67,1.9,2.31,2.45,2.67,3,3.14,3.5,4,4.5,5],
        'consecutive_candles': [5,8,11,13,21,27,30],
        'opposite_exit_count': [1, 2, 3, 4, 5, 6, 7],
    }

    def __init__(self,
                 lookback=7,
                 atr_length=100,
                 # Starting defaults (overwritten after first retrain)
                 atr_multiplier=3,
                 risk_reward_ratio=1,
                 consecutive_candles=3,
                 opposite_exit_count=5,
                 # EOD rule
                 close_time_et="18:58",
                 # Sliding window settings
                 window_size=300,
                 retrain_every=50,
                 # GPU settings
                 use_gpu=True):
        super().__init__(
            lookback=lookback,
            consecutive_candles=consecutive_candles,
            atr_length=atr_length,
            atr_multiplier=atr_multiplier,
            risk_reward_ratio=risk_reward_ratio,
            opposite_exit_count=opposite_exit_count,
            close_time_et=close_time_et,
        )
        self.window_size = window_size
        self.retrain_every = retrain_every
        self.last_retrain_index = -1
        # Log of every retrain event for post-run inspection
        self.param_history = []

        # GPU state
        self.use_gpu = use_gpu
        self._gpu_ready = False
        self._cl_ctx   = None
        self._cl_queue = None
        self._cl_prog  = None

        if use_gpu:
            self._setup_gpu()

    # ------------------------------------------------------------------
    # GPU setup
    # ------------------------------------------------------------------

    def _setup_gpu(self):
        """
        Detect an OpenCL GPU (preferring AMD) and compile the grid-search kernel.
        Sets self._gpu_ready = True on success, silently falls back otherwise.
        """
        if not _PYOPENCL_AVAILABLE:
            print("[GPU] PyOpenCL not installed — using CPU grid search.")
            print("      To enable GPU acceleration run:  pip install pyopencl")
            return

        try:
            # 1. Prefer AMD GPU
            preferred = None
            for platform in cl.get_platforms():
                for device in platform.get_devices():
                    if device.type == cl.device_type.GPU:
                        vendor = device.vendor.lower()
                        if any(k in vendor for k in ('amd', 'advanced micro')):
                            preferred = device
                            break
                if preferred:
                    break

            # 2. Fall back to any GPU
            if preferred is None:
                for platform in cl.get_platforms():
                    gpus = platform.get_devices(cl.device_type.GPU)
                    if gpus:
                        preferred = gpus[0]
                        break

            # 3. Fall back to any device (CPU OpenCL still faster with parallelism)
            if preferred is None:
                for platform in cl.get_platforms():
                    devs = platform.get_devices()
                    if devs:
                        preferred = devs[0]
                        break

            if preferred is None:
                print("[GPU] No OpenCL device found — using Python CPU grid search.")
                return

            self._cl_ctx   = cl.Context([preferred])
            self._cl_queue = cl.CommandQueue(self._cl_ctx)
            self._cl_prog  = cl.Program(self._cl_ctx, _OPENCL_KERNEL).build()
            self._gpu_ready = True

            mem_mb = preferred.global_mem_size // (1024 ** 2)
            print(f"[GPU] Device: {preferred.name.strip()}")
            print(f"      Platform: {preferred.platform.name.strip()}")
            print(f"      Compute units: {preferred.max_compute_units}  |  "
                  f"Global memory: {mem_mb} MB")
            n_combos = (len(self.PARAM_GRID['atr_multiplier']) *
                        len(self.PARAM_GRID['risk_reward_ratio']) *
                        len(self.PARAM_GRID['consecutive_candles']) *
                        len(self.PARAM_GRID['opposite_exit_count']))
            print(f"      Grid size: {n_combos:,} combinations per retrain")

        except Exception as exc:
            print(f"[GPU] Initialization failed: {exc}")
            print("      Falling back to CPU grid search.")
            self._gpu_ready = False

    # ------------------------------------------------------------------
    # Core simulation used by the CPU grid search
    # ------------------------------------------------------------------

    def _simulate_params(self,
                         window: pd.DataFrame,
                         atr_multiplier: float,
                         risk_reward_ratio: float,
                         consecutive_candles: int,
                         opposite_exit_count: int) -> float:
        """
        Replay the CVD divergence logic on `window` using the given params.

        Returns average score per trade:
            +risk_reward_ratio  if take-profit hit
            -1.0                if stop-loss hit
             0.0                if opposite-divergence exit (break-even approx)
        Returns -inf if no trades were generated.
        """
        score = 0.0
        trades = 0
        bullish_count = 0
        bearish_count = 0
        in_trade = False
        trade_direction = None
        trade_sl = None
        trade_tp = None
        opp_count = 0
        min_idx = self.lookback * 2

        for pos, (_, row) in enumerate(window.iterrows()):
            # Divergence detection
            if pos >= min_idx:
                ph, php = row.get('price_high'), row.get('price_high_prev')
                cl_, clp = row.get('cvd_low'),    row.get('cvd_low_prev')
                pl, plp = row.get('price_low'),  row.get('price_low_prev')
                ch, chp = row.get('cvd_high'),   row.get('cvd_high_prev')

                if any(pd.isna(v) for v in [ph, php, cl_, clp, pl, plp, ch, chp]):
                    bullish = bearish = False
                else:
                    bullish = (ph > php) and (cl_ < clp)
                    bearish = (pl < plp) and (ch > chp)

                if bullish and not bearish:
                    bullish_count += 1
                    bearish_count = 0
                elif bearish and not bullish:
                    bearish_count += 1
                    bullish_count = 0
                else:
                    bullish_count = 0
                    bearish_count = 0
            else:
                bullish = bearish = False

            atr = row.get('atr', np.nan)
            if pd.isna(atr) or atr == 0:
                continue
            sl_dist = atr * atr_multiplier
            tp_dist = sl_dist * risk_reward_ratio

            # Manage open trade
            if in_trade:
                if trade_direction == 'long':
                    if row['low'] <= trade_sl:
                        score -= 1.0; trades += 1; in_trade = False; opp_count = 0; continue
                    if row['high'] >= trade_tp:
                        score += risk_reward_ratio; trades += 1; in_trade = False; opp_count = 0; continue
                    opp_count = (opp_count + 1) if (bearish and not bullish) else (0 if not bearish else opp_count)
                    if opp_count >= opposite_exit_count:
                        in_trade = False; opp_count = 0
                else:  # short
                    if row['high'] >= trade_sl:
                        score -= 1.0; trades += 1; in_trade = False; opp_count = 0; continue
                    if row['low'] <= trade_tp:
                        score += risk_reward_ratio; trades += 1; in_trade = False; opp_count = 0; continue
                    opp_count = (opp_count + 1) if (bullish and not bearish) else (0 if not bullish else opp_count)
                    if opp_count >= opposite_exit_count:
                        in_trade = False; opp_count = 0

            # New entry (flat only)
            if not in_trade:
                if bullish_count >= consecutive_candles:
                    trade_sl = row['close'] - sl_dist
                    trade_tp = row['close'] + tp_dist
                    trade_direction = 'long'
                    in_trade = True; bullish_count = 0; opp_count = 0
                elif bearish_count >= consecutive_candles:
                    trade_sl = row['close'] + sl_dist
                    trade_tp = row['close'] - tp_dist
                    trade_direction = 'short'
                    in_trade = True; bearish_count = 0; opp_count = 0

        return -np.inf if trades == 0 else score / trades

    # ------------------------------------------------------------------
    # CPU grid search
    # ------------------------------------------------------------------

    def _retrain_cpu(self, window: pd.DataFrame) -> Tuple[Optional[tuple], float]:
        """Sequential CPU grid search. Returns (best_params, best_score)."""
        best_score  = -np.inf
        best_params = None

        for atr_mult in self.PARAM_GRID['atr_multiplier']:
            for rrr in self.PARAM_GRID['risk_reward_ratio']:
                for cc in self.PARAM_GRID['consecutive_candles']:
                    for oec in self.PARAM_GRID['opposite_exit_count']:
                        s = self._simulate_params(window, atr_mult, rrr, cc, oec)
                        if s > best_score:
                            best_score  = s
                            best_params = (atr_mult, rrr, cc, oec)

        return best_params, best_score

    # ------------------------------------------------------------------
    # GPU grid search
    # ------------------------------------------------------------------

    def _retrain_gpu(self, window: pd.DataFrame) -> Tuple[Optional[tuple], float]:
        """
        Parallel GPU grid search via PyOpenCL.

        Each GPU work-item processes one parameter combination independently.
        All window data is uploaded once; scores are read back after kernel finish.

        Returns (best_params, best_score).
        """
        mf = cl.mem_flags

        def _f32_buf(col: str) -> 'cl.Buffer':
            arr = np.ascontiguousarray(window[col].values.astype(np.float32))
            return cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=arr)

        n          = np.int32(len(window))
        min_idx    = np.int32(self.lookback * 2)

        # Upload window columns
        ph_buf  = _f32_buf('price_high');     php_buf = _f32_buf('price_high_prev')
        cl_buf  = _f32_buf('cvd_low');        clp_buf = _f32_buf('cvd_low_prev')
        pl_buf  = _f32_buf('price_low');      plp_buf = _f32_buf('price_low_prev')
        ch_buf  = _f32_buf('cvd_high');       chp_buf = _f32_buf('cvd_high_prev')
        atr_buf = _f32_buf('atr')
        hi_buf  = _f32_buf('high')
        lo_buf  = _f32_buf('low')
        cp_buf  = _f32_buf('close')

        # Upload parameter arrays
        am_arr = np.array(self.PARAM_GRID['atr_multiplier'],      dtype=np.float32)
        rr_arr = np.array(self.PARAM_GRID['risk_reward_ratio'],   dtype=np.float32)
        cc_arr = np.array(self.PARAM_GRID['consecutive_candles'], dtype=np.int32)
        oe_arr = np.array(self.PARAM_GRID['opposite_exit_count'], dtype=np.int32)

        am_buf = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=am_arr)
        rr_buf = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rr_arr)
        cc_buf = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cc_arr)
        oe_buf = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=oe_arr)

        n_total   = len(am_arr) * len(rr_arr) * len(cc_arr) * len(oe_arr)
        scores_np = np.empty(n_total, dtype=np.float32)
        sc_buf    = cl.Buffer(self._cl_ctx, mf.WRITE_ONLY, scores_np.nbytes)

        # Launch kernel
        self._cl_prog.grid_search(
            self._cl_queue, (n_total,), None,
            ph_buf, php_buf, cl_buf, clp_buf,
            pl_buf, plp_buf, ch_buf, chp_buf,
            atr_buf, hi_buf, lo_buf, cp_buf,
            n, min_idx,
            am_buf, rr_buf, cc_buf, oe_buf,
            np.int32(len(am_arr)), np.int32(len(rr_arr)),
            np.int32(len(cc_arr)), np.int32(len(oe_arr)),
            sc_buf,
        )
        self._cl_queue.finish()
        cl.enqueue_copy(self._cl_queue, scores_np, sc_buf)
        self._cl_queue.finish()

        # Find best
        best_flat = int(np.argmax(scores_np))
        best_score = float(scores_np[best_flat])

        if best_score <= -1e29:
            return None, -np.inf

        # Decode flat index (same encoding as kernel)
        tmp  = best_flat
        oe_i = tmp % len(oe_arr); tmp //= len(oe_arr)
        cc_i = tmp % len(cc_arr); tmp //= len(cc_arr)
        rr_i = tmp % len(rr_arr); tmp //= len(rr_arr)
        am_i = tmp

        best_params = (
            float(am_arr[am_i]),
            float(rr_arr[rr_i]),
            int(cc_arr[cc_i]),
            int(oe_arr[oe_i]),
        )
        return best_params, best_score

    # ------------------------------------------------------------------
    # Grid search dispatcher
    # ------------------------------------------------------------------

    def _retrain(self, current_index: int):
        """
        Run a grid search on the most recent window_size candles and
        update live parameters to the best-scoring combination.

        Uses GPU if available, otherwise falls back to CPU automatically.
        """
        start  = max(0, current_index - self.window_size)
        window = self.data.iloc[start:current_index]

        if len(window) < self.lookback * 4:
            return  # not enough history yet

        # Dispatch to GPU or CPU
        if self._gpu_ready:
            try:
                best_params, best_score = self._retrain_gpu(window)
            except Exception as exc:
                print(f"[GPU] Retrain error: {exc} — falling back to CPU this cycle.")
                best_params, best_score = self._retrain_cpu(window)
        else:
            best_params, best_score = self._retrain_cpu(window)

        if best_params is None:
            return

        old = (self.atr_multiplier, self.risk_reward_ratio,
               self.consecutive_candles, self.opposite_exit_count)

        self.atr_multiplier      = best_params[0]
        self.risk_reward_ratio   = best_params[1]
        self.consecutive_candles = best_params[2]
        self.opposite_exit_count = best_params[3]

        ts = self.data.iloc[current_index]['timestamp']
        self.param_history.append({
            'index':               current_index,
            'timestamp':           str(ts),
            'atr_multiplier':      self.atr_multiplier,
            'risk_reward_ratio':   self.risk_reward_ratio,
            'consecutive_candles': self.consecutive_candles,
            'opposite_exit_count': self.opposite_exit_count,
            'score':               round(best_score, 4),
        })

        if old != best_params:
            print(f"  [ML retrain @ {ts}]  "
                  f"atr_mult={self.atr_multiplier}  "
                  f"R:R={self.risk_reward_ratio}  "
                  f"consec={self.consecutive_candles}  "
                  f"opp_exit={self.opposite_exit_count}  "
                  f"(avg score/trade={best_score:.3f})")

    # ------------------------------------------------------------------
    # Override generate_signals to trigger retraining first
    # ------------------------------------------------------------------

    def generate_signals(self, index: int) -> Optional[Dict]:
        # Retrain when enough new candles have accumulated
        if (index - self.last_retrain_index) >= self.retrain_every:
            self._retrain(index)
            self.last_retrain_index = index

        # Delegate to parent (includes ATR-based SL/TP + EOD close)
        return super().generate_signals(index)


# ──────────────────────────────────────────────────────────────────────
# ML preset variants
# ──────────────────────────────────────────────────────────────────────

class CVDDivergenceStrategyMLAggressive(CVDDivergenceStrategyML):
    """ML version with a tighter starting point and more frequent retraining"""
    def __init__(self):
        super().__init__(
            lookback=7,
            atr_length=50,
            atr_multiplier=1.0,
            risk_reward_ratio=1.5,
            consecutive_candles=2,
            opposite_exit_count=1,
            close_time_et="18:58",
            window_size=200,
            retrain_every=30,
        )


class CVDDivergenceStrategyMLConservative(CVDDivergenceStrategyML):
    """ML version with a wider starting point and less frequent retraining"""
    def __init__(self):
        super().__init__(
            lookback=10,
            atr_length=100,
            atr_multiplier=2.0,
            risk_reward_ratio=3.0,
            consecutive_candles=4,
            opposite_exit_count=3,
            close_time_et="18:58",
            window_size=500,
            retrain_every=100,
        )


class CVDDivergenceStrategyMLContrarian(CVDDivergenceStrategyML):
    """
    Contrarian version of the ML sliding-window strategy.

    On every candle the ML grid search still finds the parameter set that was
    optimal over the most recent window — but instead of following that signal,
    the strategy takes the OPPOSITE trade and swaps the SL/TP levels:

        Optimal says  LONG  @ close, SL=Y, TP=X
        → We go       SHORT @ close, SL=X, TP=Y

        Optimal says  SHORT @ close, SL=Y, TP=X
        → We go       LONG  @ close, SL=X, TP=Y

    The rationale: if a pattern was dominant enough to be "optimal" in the
    recent past, it may be exhausted — fading it captures mean-reversion.

    All other behaviour (EOD close, opposite-divergence exit, retraining
    schedule) is inherited unchanged from CVDDivergenceStrategyML.
    """

    def generate_signals(self, index: int) -> Optional[Dict]:
        # Let the ML parent handle retraining and produce the "optimal" signal
        signal = super().generate_signals(index)

        if signal is None:
            return None

        # Flip direction and swap SL ↔ TP
        # Original LONG:  SL is below close, TP is above close
        # Contrarian SHORT: price going UP hits old TP → our new SL
        #                   price going DOWN hits old SL → our new TP
        # (Same arithmetic applies symmetrically for SHORT → LONG)
        return {
            'direction':   'short' if signal['direction'] == 'long' else 'long',
            'stop_loss':   signal['take_profit'],
            'take_profit': signal['stop_loss'],
        }


# Note: SL/TP levels are computed at entry time using ATR * multiplier.
# The engine stores these fixed levels on the Position object and checks
# them on every subsequent candle until the position is closed.
