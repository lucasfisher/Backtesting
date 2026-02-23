"""
CVD Divergence Strategy - Python Implementation
Converted from Pine Script strategy

This strategy detects divergences between price and Cumulative Volume Delta (CVD)
and uses ATR-based dynamic stop loss and take profit levels.

FlipTimeframe:
    A configurable time window (Eastern Time) during which all signals are
    reversed: LONG ↔ SHORT, and SL ↔ TP swap positions.  The ML variant
    includes the flip window as an optimized parameter so the walk-forward
    grid search finds the time range that maximises historical performance.

GPU Acceleration (AMD Radeon RX 580 / any OpenCL device):
  The ML sliding-window grid search can run on the GPU via PyOpenCL.
  Install with:  pip install pyopencl
  The strategy auto-detects your GPU (preferring AMD) and falls back to CPU
  if PyOpenCL is not installed or no compatible device is found.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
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

# Oscillating window constants
_FOUR_YEAR_SECONDS = 4 * 365.25 * 24 * 3600          # ≈ 126,230,400 s
_EPOCH = pd.Timestamp("2020-01-01", tz="UTC")         # reference for phase (wave = 0 here)

# ── OpenCL kernel ────────────────────────────────────────────────────────────
# One work-item per (atr_mult, risk_reward, consec, opp_exit, flip_timeframe)
# combination.  Each item independently replays the full CVD simulation on the
# window and writes its score to the output array.
_OPENCL_KERNEL = r"""
__kernel void grid_search(
    /* ── Window data (one value per candle) ── */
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
    __global const int*   tod_min_arr,   /* ET time-of-day in minutes (0-1439) */
    const int   n_candles,
    const int   min_idx,
    /* ── Parameter option arrays ── */
    __global const float* am_vals,       /* atr_multiplier options              */
    __global const float* rr_vals,       /* risk_reward_ratio options           */
    __global const int*   cc_vals,       /* consecutive_candles options         */
    __global const int*   oe_vals,       /* opposite_exit_count options         */
    __global const int*   ft_start_arr,  /* flip start minutes (-1 = disabled)  */
    __global const int*   ft_end_arr,    /* flip end   minutes (-1 = disabled)  */
    /* ── Dimension sizes ── */
    const int n_am,
    const int n_rr,
    const int n_cc,
    const int n_oe,
    const int n_ft,
    /* ── Output ── */
    __global float* scores
) {
    int gid = get_global_id(0);
    if (gid >= n_am * n_rr * n_cc * n_oe * n_ft) return;

    /* Decode combination (ft innermost → am outermost) */
    int tmp  = gid;
    int ft_i = tmp % n_ft; tmp /= n_ft;
    int oe_i = tmp % n_oe; tmp /= n_oe;
    int cc_i = tmp % n_cc; tmp /= n_cc;
    int rr_i = tmp % n_rr; tmp /= n_rr;
    int am_i = tmp;

    float am   = am_vals[am_i];
    float rr   = rr_vals[rr_i];
    int   cc   = cc_vals[cc_i];
    int   oe   = oe_vals[oe_i];
    int   ft_s = ft_start_arr[ft_i];   /* -1 means no flip */
    int   ft_e = ft_end_arr[ft_i];

    float score  = 0.0f;
    int   trades = 0;

    int bull_cnt = 0, bear_cnt = 0;
    int in_trade = 0, dir = 0;        /* dir: 1=long, -1=short */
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
            /* Flip flag: are we inside the configured flip time window? */
            int tod = tod_min_arr[i];
            int in_flip = (ft_s >= 0) & (tod >= ft_s) & (tod < ft_e);

            if (bull_cnt >= cc) {
                if (in_flip) {
                    /* Bullish in flip window → SHORT with SL/TP swapped.
                       Original LONG:  SL=close-sl_d, TP=close+tp_d
                       Flipped  SHORT: SL=close+tp_d (was TP)
                                       TP=close-sl_d (was SL)              */
                    t_sl = close_arr[i] + tp_d;
                    t_tp = close_arr[i] - sl_d;
                    dir = -1;
                } else {
                    t_sl = close_arr[i] - sl_d;
                    t_tp = close_arr[i] + tp_d;
                    dir = 1;
                }
                in_trade = 1; bull_cnt = 0; opp_cnt = 0;

            } else if (bear_cnt >= cc) {
                if (in_flip) {
                    /* Bearish in flip window → LONG with SL/TP swapped.
                       Original SHORT: SL=close+sl_d, TP=close-tp_d
                       Flipped  LONG:  SL=close-tp_d (was TP)
                                       TP=close+sl_d (was SL)              */
                    t_sl = close_arr[i] - tp_d;
                    t_tp = close_arr[i] + sl_d;
                    dir = 1;
                } else {
                    t_sl = close_arr[i] + sl_d;
                    t_tp = close_arr[i] - tp_d;
                    dir = -1;
                }
                in_trade = 1; bear_cnt = 0; opp_cnt = 0;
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
    - flip_timeframe      : ET time range "HH:MM-HH:MM" during which all signals
                            are inverted (LONG↔SHORT, SL↔TP). None = disabled.
                            Example: "9:30-16:00" flips during the regular session.
    """

    def __init__(self,
                 lookback=7,
                 consecutive_candles=3,
                 atr_length=100,
                 atr_multiplier=1.5,
                 risk_reward_ratio=2.0,
                 opposite_exit_count=2,
                 close_time_et="18:58",
                 flip_timeframe=None):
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

        # Flip-timeframe state (stored as minutes from midnight ET; -1 = disabled)
        self.flip_timeframe = flip_timeframe
        self._flip_start_min, self._flip_end_min = \
            CVDDivergenceStrategy._parse_flip_timeframe_str(flip_timeframe)

        # Divergence counting state
        self.bullish_div_count = 0
        self.bearish_div_count = 0
        self.opposite_while_long = 0
        self.opposite_while_short = 0
        self.entry_bar = None

    # ──────────────────────────────────────────────────────────────────
    # Flip-timeframe helpers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_flip_timeframe_str(s) -> Tuple[int, int]:
        """
        Parse a flip_timeframe string into (start_minutes, end_minutes).
        Returns (-1, -1) when s is None (disabled).

        Examples:
            "9:30-16:00"  →  (570, 960)
            "10:30-17:00" →  (630, 1020)
            None          →  (-1, -1)
        """
        if s is None:
            return -1, -1

        def _to_min(t: str) -> int:
            h, m = t.strip().split(':')
            return int(h) * 60 + int(m)

        start_s, end_s = s.split('-')
        return _to_min(start_s), _to_min(end_s)

    def _is_in_flip_range(self, index: int) -> bool:
        """Return True if the candle at `index` falls within the flip time window."""
        if self._flip_start_min < 0:
            return False
        et = self._get_et(index)
        tod = et.hour * 60 + et.minute
        return self._flip_start_min <= tod < self._flip_end_min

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
        """
        Generate entry signals based on consecutive one-sided divergences.

        If flip_timeframe is configured and the current candle falls inside
        that ET time window, the signal is inverted before returning:
            LONG  → SHORT  (original TP becomes new SL, original SL becomes new TP)
            SHORT → LONG   (original TP becomes new SL, original SL becomes new TP)
        """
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

        signal = None

        if self.bullish_div_count >= self.consecutive_candles:
            self.bullish_div_count = 0
            self.opposite_while_long = 0
            self.entry_bar = index
            signal = {
                'direction':   'long',
                'stop_loss':   current['close'] - sl_dist,
                'take_profit': current['close'] + tp_dist,
            }

        elif self.bearish_div_count >= self.consecutive_candles:
            self.bearish_div_count = 0
            self.opposite_while_short = 0
            self.entry_bar = index
            signal = {
                'direction':   'short',
                'stop_loss':   current['close'] + sl_dist,
                'take_profit': current['close'] - tp_dist,
            }

        # ── Apply flip_timeframe ──────────────────────────────────────
        # When inside the flip window every signal is reversed:
        #   LONG  SL=close-sl_d, TP=close+tp_d  →  SHORT SL=close+tp_d, TP=close-sl_d
        #   SHORT SL=close+sl_d, TP=close-tp_d  →  LONG  SL=close-tp_d, TP=close+sl_d
        if signal is not None and self._is_in_flip_range(index):
            signal = {
                'direction':   'short' if signal['direction'] == 'long' else 'long',
                'stop_loss':   signal['take_profit'],
                'take_profit': signal['stop_loss'],
            }

        return signal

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
            lookback=10,
            consecutive_candles=2,
            atr_length=117,
            atr_multiplier=1.8,
            risk_reward_ratio=2,
            opposite_exit_count=8,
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
    - flip_timeframe      : ET time window to invert signals (or None = no flip)

    Fixed parameters (set at construction):
    - lookback            : Divergence detection period
    - atr_length          : ATR smoothing period
    - close_time_et       : Forced EOD close time in ET ("HH:MM")
    - window_size         : Candles of history used for each retrain
    - retrain_every       : How often (in candles) to retrain
    - use_gpu             : Whether to attempt GPU acceleration (default True)
    - oscillating_phase   : Phase offset (radians) for oscillating_window (default 0)

    Live computed attribute (updated every candle):
    - oscillating_window  : sin wave in [-1, 1] with a 4-year period, driven by
                            the candle's UTC timestamp relative to the Unix epoch.
                            Access via self.oscillating_window at any point during
                            a run.  Value is also logged in param_history.
    """

    # Parameter grid searched at each retrain
    PARAM_GRID = {
        'atr_multiplier':      [1,1.5,2,2.5,3,3.5,4,4.5,5],
        'risk_reward_ratio':   [0.5,0.75,1,1.25,1.35,1.45,1.67,1.9,2.31,2.45,2.67,3,3.14,3.5,4,4.5,5],
        'consecutive_candles': [5,8,11,13,21,27,30],
        'opposite_exit_count': [1, 2, 3, 4, 5, 6, 7],
        # None = no flip; strings define ET time ranges "HH:MM-HH:MM" to invert signals
        'flip_timeframe':      [
            None,            # no flip (always evaluated)
            "9:30-11:00",    # opening session only
            "9:30-13:00",    # morning
            "9:30-16:00",    # full regular session
            "10:00-12:00",   # late-open to midday
            "10:30-13:00",   # mid-morning
            "11:00-15:00",   # midday window
            "12:00-16:00",   # afternoon
            "13:00-17:00",   # late session
        ],
    }

    def __init__(self,
                 lookback=7,
                 atr_length=100,
                 # Starting defaults (overwritten after first retrain)
                 atr_multiplier=3,
                 risk_reward_ratio=1,
                 consecutive_candles=3,
                 opposite_exit_count=5,
                 flip_timeframe=None,
                 # EOD rule
                 close_time_et="18:58",
                 # Sliding window settings
                 window_size=300,
                 retrain_every=50,
                 # GPU settings
                 use_gpu=True,
                 # Oscillating window
                 oscillating_phase=0.0):
        super().__init__(
            lookback=lookback,
            consecutive_candles=consecutive_candles,
            atr_length=atr_length,
            atr_multiplier=atr_multiplier,
            risk_reward_ratio=risk_reward_ratio,
            opposite_exit_count=opposite_exit_count,
            close_time_et=close_time_et,
            flip_timeframe=flip_timeframe,
        )
        self.window_size = window_size
        self.retrain_every = retrain_every
        self.last_retrain_index = -1
        # Log of every retrain event for post-run inspection
        self.param_history = []

        # Oscillating window: sine wave in [-1, 1] with a 4-year period.
        # Updated each candle via _compute_oscillating_window(); read-only externally.
        self.oscillating_phase = oscillating_phase
        self.oscillating_window: float = 0.0
        # True in the descending half of the cycle (after the wave peaks at +1)
        # → all signals are globally inverted while this is active.
        self.oscillating_flip: bool = False

        # GPU state
        self.use_gpu = use_gpu
        self._gpu_ready = False
        self._cl_ctx   = None
        self._cl_queue = None
        self._cl_prog  = None

        if use_gpu:
            self._setup_gpu()

    # ------------------------------------------------------------------
    # Oscillating window
    # ------------------------------------------------------------------

    def _compute_oscillating_window(self, index: int) -> float:
        """
        Return a sine value in [-1, 1] whose period is exactly 4 years and
        update self.oscillating_flip.

        Phase is anchored to 2020-01-01 UTC, so the wave starts at 0 on that
        date and is deterministic regardless of dataset start.
        An optional oscillating_phase (radians) shifts the wave at construction
        time without changing its period.

        oscillating_flip is True during the descending half of each cycle
        (from the +1 peak back through 0 and down to the -1 trough, then back
        to 0). Equivalently: when the cosine of the same angle is negative.
        While flipped, generate_signals returns the complete opposite trade.

        Timeline (default phase, anchored at 2020-01-01):
            2020-01-01  →  wave = 0, rising   → NOT flipped
            2021-01-01  →  wave ≈ +1 (peak)   → flip turns ON
            2022-01-01  →  wave = 0, falling   → still flipped
            2023-01-01  →  wave ≈ -1 (trough)  → flip turns OFF
            2024-01-01  →  wave = 0, rising    → NOT flipped (cycle repeats)
        """
        ts = pd.Timestamp(self.data.iloc[index]['timestamp'])
        if ts.tzinfo is None:
            ts = ts.tz_localize('UTC')
        elapsed = (ts - _EPOCH).total_seconds()
        angle = 2 * np.pi * elapsed / _FOUR_YEAR_SECONDS + self.oscillating_phase
        self.oscillating_flip = bool(np.cos(angle) < 0)
        return float(np.sin(angle))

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
            n_combos = 1
            for v in self.PARAM_GRID.values():
                n_combos *= len(v)
            print(f"      Grid size: {n_combos:,} combinations per retrain")

        except Exception as exc:
            print(f"[GPU] Initialization failed: {exc}")
            print("      Falling back to CPU grid search.")
            self._gpu_ready = False

    # ------------------------------------------------------------------
    # Tod-minutes helper (used by both CPU and GPU paths)
    # ------------------------------------------------------------------

    def _compute_tod_minutes(self, window: pd.DataFrame) -> np.ndarray:
        """
        Return an int32 array of ET time-of-day (minutes from midnight, 0-1439)
        for every row in `window`.  Used to evaluate flip_timeframe ranges.
        """
        result = []
        for ts in window['timestamp']:
            et = self._to_et(ts)
            result.append(et.hour * 60 + et.minute)
        return np.array(result, dtype=np.int32)

    # ------------------------------------------------------------------
    # Core simulation used by the CPU grid search
    # ------------------------------------------------------------------

    def _simulate_params(self,
                         window: pd.DataFrame,
                         atr_multiplier: float,
                         risk_reward_ratio: float,
                         consecutive_candles: int,
                         opposite_exit_count: int,
                         flip_mask: Optional[List[bool]] = None) -> float:
        """
        Replay the CVD divergence logic on `window` using the given params.

        flip_mask : pre-computed boolean list (one entry per row in window)
                    indicating whether that candle is inside the flip window.
                    Pass None (or omit) for no flip.

        Returns average score per trade:
            +risk_reward_ratio  if take-profit hit
            -1.0                if stop-loss hit
             0.0                if opposite-divergence exit
        Returns -inf if no trades were generated.
        """
        if flip_mask is None:
            flip_mask = [False] * len(window)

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

            # Manage open trade (SL/TP already reflect any flip applied at entry)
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
                in_flip = flip_mask[pos]

                if bullish_count >= consecutive_candles:
                    if in_flip:
                        # Bullish in flip window → SHORT with SL/TP swapped
                        # Original LONG: SL=close-sl_dist, TP=close+tp_dist
                        # Flipped SHORT: SL=close+tp_dist, TP=close-sl_dist
                        trade_sl = row['close'] + tp_dist
                        trade_tp = row['close'] - sl_dist
                        trade_direction = 'short'
                    else:
                        trade_sl = row['close'] - sl_dist
                        trade_tp = row['close'] + tp_dist
                        trade_direction = 'long'
                    in_trade = True; bullish_count = 0; opp_count = 0

                elif bearish_count >= consecutive_candles:
                    if in_flip:
                        # Bearish in flip window → LONG with SL/TP swapped
                        # Original SHORT: SL=close+sl_dist, TP=close-tp_dist
                        # Flipped LONG:  SL=close-tp_dist, TP=close+sl_dist
                        trade_sl = row['close'] - tp_dist
                        trade_tp = row['close'] + sl_dist
                        trade_direction = 'long'
                    else:
                        trade_sl = row['close'] + sl_dist
                        trade_tp = row['close'] - tp_dist
                        trade_direction = 'short'
                    in_trade = True; bearish_count = 0; opp_count = 0

        return -np.inf if trades == 0 else score / trades

    # ------------------------------------------------------------------
    # CPU grid search
    # ------------------------------------------------------------------

    def _retrain_cpu(self, window: pd.DataFrame) -> Tuple[Optional[tuple], float]:
        """
        Sequential CPU grid search over all parameter combinations including
        flip_timeframe.  Flip masks are pre-computed once per timeframe option
        to avoid redundant timestamp conversions in the inner loop.

        Returns (best_params_tuple, best_score).
        best_params_tuple = (atr_mult, risk_reward, consec, opp_exit, flip_tf_str)
        """
        # Pre-compute ET time-of-day once for the whole window
        tod_list = self._compute_tod_minutes(window).tolist()

        # Build a flip mask for every flip_timeframe candidate up-front
        flip_mask_cache: Dict[object, List[bool]] = {}
        for ft in self.PARAM_GRID['flip_timeframe']:
            start_min, end_min = CVDDivergenceStrategy._parse_flip_timeframe_str(ft)
            if start_min < 0:
                flip_mask_cache[ft] = [False] * len(window)
            else:
                flip_mask_cache[ft] = [start_min <= tod < end_min for tod in tod_list]

        best_score  = -np.inf
        best_params = None

        for atr_mult in self.PARAM_GRID['atr_multiplier']:
            for rrr in self.PARAM_GRID['risk_reward_ratio']:
                for cc in self.PARAM_GRID['consecutive_candles']:
                    for oec in self.PARAM_GRID['opposite_exit_count']:
                        for ft in self.PARAM_GRID['flip_timeframe']:
                            s = self._simulate_params(
                                window, atr_mult, rrr, cc, oec,
                                flip_mask=flip_mask_cache[ft])
                            if s > best_score:
                                best_score  = s
                                best_params = (atr_mult, rrr, cc, oec, ft)

        return best_params, best_score

    # ------------------------------------------------------------------
    # GPU grid search
    # ------------------------------------------------------------------

    def _retrain_gpu(self, window: pd.DataFrame) -> Tuple[Optional[tuple], float]:
        """
        Parallel GPU grid search via PyOpenCL.

        Each GPU work-item processes one (atr_mult, rr, cc, oe, flip_tf)
        combination independently.  Window data and tod_minutes are uploaded
        once; parameter arrays and score buffer are re-created each retrain.

        Returns (best_params_tuple, best_score).
        best_params_tuple = (atr_mult, risk_reward, consec, opp_exit, flip_tf_str)
        """
        mf = cl.mem_flags

        def _f32_buf(col: str) -> 'cl.Buffer':
            arr = np.ascontiguousarray(window[col].values.astype(np.float32))
            return cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=arr)

        def _i32_buf(arr: np.ndarray) -> 'cl.Buffer':
            arr = np.ascontiguousarray(arr.astype(np.int32))
            return cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=arr)

        n       = np.int32(len(window))
        min_idx = np.int32(self.lookback * 2)

        # Upload window columns
        ph_buf  = _f32_buf('price_high');     php_buf = _f32_buf('price_high_prev')
        cl_buf  = _f32_buf('cvd_low');        clp_buf = _f32_buf('cvd_low_prev')
        pl_buf  = _f32_buf('price_low');      plp_buf = _f32_buf('price_low_prev')
        ch_buf  = _f32_buf('cvd_high');       chp_buf = _f32_buf('cvd_high_prev')
        atr_buf = _f32_buf('atr')
        hi_buf  = _f32_buf('high')
        lo_buf  = _f32_buf('low')
        cp_buf  = _f32_buf('close')

        # Upload time-of-day array (ET minutes from midnight per candle)
        tod_buf = _i32_buf(self._compute_tod_minutes(window))

        # Upload parameter arrays
        am_arr = np.array(self.PARAM_GRID['atr_multiplier'],      dtype=np.float32)
        rr_arr = np.array(self.PARAM_GRID['risk_reward_ratio'],   dtype=np.float32)
        cc_arr = np.array(self.PARAM_GRID['consecutive_candles'], dtype=np.int32)
        oe_arr = np.array(self.PARAM_GRID['opposite_exit_count'], dtype=np.int32)

        # Build flip_timeframe start/end arrays (-1 = no flip)
        ft_starts_list, ft_ends_list = [], []
        for ft in self.PARAM_GRID['flip_timeframe']:
            s, e = CVDDivergenceStrategy._parse_flip_timeframe_str(ft)
            ft_starts_list.append(s)
            ft_ends_list.append(e)
        ft_starts_arr = np.array(ft_starts_list, dtype=np.int32)
        ft_ends_arr   = np.array(ft_ends_list,   dtype=np.int32)
        n_ft = len(ft_starts_arr)

        am_buf  = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=am_arr)
        rr_buf  = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rr_arr)
        cc_buf  = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cc_arr)
        oe_buf  = cl.Buffer(self._cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=oe_arr)
        fts_buf = _i32_buf(ft_starts_arr)
        fte_buf = _i32_buf(ft_ends_arr)

        n_total   = len(am_arr) * len(rr_arr) * len(cc_arr) * len(oe_arr) * n_ft
        scores_np = np.empty(n_total, dtype=np.float32)
        sc_buf    = cl.Buffer(self._cl_ctx, mf.WRITE_ONLY, scores_np.nbytes)

        # Launch kernel — one work-item per combination
        self._cl_prog.grid_search(
            self._cl_queue, (n_total,), None,
            # window data
            ph_buf, php_buf, cl_buf, clp_buf,
            pl_buf, plp_buf, ch_buf, chp_buf,
            atr_buf, hi_buf, lo_buf, cp_buf,
            tod_buf,
            # scalars
            n, min_idx,
            # parameter arrays
            am_buf, rr_buf, cc_buf, oe_buf, fts_buf, fte_buf,
            # dimension sizes
            np.int32(len(am_arr)), np.int32(len(rr_arr)),
            np.int32(len(cc_arr)), np.int32(len(oe_arr)),
            np.int32(n_ft),
            # output
            sc_buf,
        )
        self._cl_queue.finish()
        cl.enqueue_copy(self._cl_queue, scores_np, sc_buf)
        self._cl_queue.finish()

        # Find best
        best_flat  = int(np.argmax(scores_np))
        best_score = float(scores_np[best_flat])

        if best_score <= -1e29:
            return None, -np.inf

        # Decode flat index (same row-major order as kernel: ft innermost)
        tmp  = best_flat
        ft_i = tmp % n_ft;         tmp //= n_ft
        oe_i = tmp % len(oe_arr);  tmp //= len(oe_arr)
        cc_i = tmp % len(cc_arr);  tmp //= len(cc_arr)
        rr_i = tmp % len(rr_arr);  tmp //= len(rr_arr)
        am_i = tmp

        best_params = (
            float(am_arr[am_i]),
            float(rr_arr[rr_i]),
            int(cc_arr[cc_i]),
            int(oe_arr[oe_i]),
            self.PARAM_GRID['flip_timeframe'][ft_i],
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
               self.consecutive_candles, self.opposite_exit_count,
               self.flip_timeframe)

        # Blend optimized parameters: mean of current value and grid-search winner.
        # Floats are averaged directly; ints are rounded to the nearest integer.
        # This softens the transition between retrain cycles.
        self.atr_multiplier      = (self.atr_multiplier + best_params[0]) / 2
        self.risk_reward_ratio   = (self.risk_reward_ratio + best_params[1]) / 2
        self.consecutive_candles = round((self.consecutive_candles + best_params[2]) / 2)
        self.opposite_exit_count = round((self.opposite_exit_count + best_params[3]) / 2)

        # Apply optimized flip_timeframe (updates string + start/end minutes)
        new_ft = best_params[4]
        self.flip_timeframe = new_ft
        self._flip_start_min, self._flip_end_min = \
            CVDDivergenceStrategy._parse_flip_timeframe_str(new_ft)

        ts = self.data.iloc[current_index]['timestamp']
        self.param_history.append({
            'index':               current_index,
            'timestamp':           str(ts),
            'atr_multiplier':      self.atr_multiplier,
            'risk_reward_ratio':   self.risk_reward_ratio,
            'consecutive_candles': self.consecutive_candles,
            'opposite_exit_count': self.opposite_exit_count,
            'flip_timeframe':      self.flip_timeframe,
            'oscillating_window':  round(self.oscillating_window, 6),
            'oscillating_flip':    self.oscillating_flip,
            'score':               round(best_score, 4),
        })

        if old != tuple(best_params):
            print(f"  [ML retrain @ {ts}]  "
                  f"atr_mult={self.atr_multiplier}  "
                  f"R:R={self.risk_reward_ratio}  "
                  f"consec={self.consecutive_candles}  "
                  f"opp_exit={self.opposite_exit_count}  "
                  f"flip={self.flip_timeframe!r}  "
                  f"(avg score/trade={best_score:.3f})")

    # ------------------------------------------------------------------
    # Override generate_signals to trigger retraining first
    # ------------------------------------------------------------------

    def generate_signals(self, index: int) -> Optional[Dict]:
        # Update oscillating_window and oscillating_flip for this candle
        self.oscillating_window = self._compute_oscillating_window(index)

        # Retrain when enough new candles have accumulated
        if (index - self.last_retrain_index) >= self.retrain_every:
            self._retrain(index)
            self.last_retrain_index = index

        signal = super().generate_signals(index)

        # Global oscillator flip: invert direction and swap SL/TP for the entire
        # descending half of the 4-year cycle (after the wave peaks at +1).
        if signal is not None and self.oscillating_flip:
            signal = {
                'direction':   'short' if signal['direction'] == 'long' else 'long',
                'stop_loss':   signal['take_profit'],
                'take_profit': signal['stop_loss'],
            }

        return signal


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
