"""
Trading Strategies for Backtesting Engine

Create your own strategy by inheriting from BaseStrategy
and implementing the required methods.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


class BaseStrategy:
    """
    Base class for all trading strategies
    
    Subclasses must implement:
    - init(): Initialize indicators
    - generate_signals(): Return entry signals
    - check_exit(): Return exit signals
    """
    
    def __init__(self):
        self.data = None
        
    def init(self, data: pd.DataFrame):
        """
        Initialize the strategy with data
        Calculate all indicators here
        """
        self.data = data.copy()
        
    def generate_signals(self, index: int) -> Optional[Dict]:
        """
        Generate entry signals
        
        Args:
            index: Current candle index
            
        Returns:
            Dict with keys: 'direction' ('long' or 'short'), 
                           'stop_loss' (optional), 
                           'take_profit' (optional)
            or None if no signal
        """
        raise NotImplementedError("Subclasses must implement generate_signals()")
    
    def check_exit(self, index: int, position_direction: str) -> Optional[str]:
        """
        Check if current position should be exited
        
        Args:
            index: Current candle index
            position_direction: 'long' or 'short'
            
        Returns:
            String describing exit reason, or None to stay in position
        """
        return None  # Default: no strategy-based exit


class SimpleMovingAverageCrossover(BaseStrategy):
    """
    Simple Moving Average Crossover Strategy
    
    Entry:
    - LONG when fast SMA crosses above slow SMA
    - SHORT when fast SMA crosses below slow SMA
    
    Exit:
    - Exit LONG when fast SMA crosses below slow SMA
    - Exit SHORT when fast SMA crosses above slow SMA
    - Also uses fixed % stop loss and take profit
    """
    
    def __init__(self, fast_period=20, slow_period=50, stop_loss_pct=2.0, take_profit_pct=4.0):
        super().__init__()
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
    def init(self, data: pd.DataFrame):
        """Calculate SMAs"""
        super().init(data)
        self.data['sma_fast'] = self.data['close'].rolling(window=self.fast_period).mean()
        self.data['sma_slow'] = self.data['close'].rolling(window=self.slow_period).mean()
        
    def generate_signals(self, index: int) -> Optional[Dict]:
        """Generate entry signals based on SMA crossover"""
        # Need at least 2 candles to detect crossover
        if index < max(self.fast_period, self.slow_period) + 1:
            return None
        
        current = self.data.iloc[index]
        previous = self.data.iloc[index - 1]
        
        # Bullish crossover: fast crosses above slow
        if (previous['sma_fast'] <= previous['sma_slow'] and 
            current['sma_fast'] > current['sma_slow']):
            
            stop_loss = current['close'] * (1 - self.stop_loss_pct / 100)
            take_profit = current['close'] * (1 + self.take_profit_pct / 100)
            
            return {
                'direction': 'long',
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
        
        # Bearish crossover: fast crosses below slow
        if (previous['sma_fast'] >= previous['sma_slow'] and 
            current['sma_fast'] < current['sma_slow']):
            
            stop_loss = current['close'] * (1 + self.stop_loss_pct / 100)
            take_profit = current['close'] * (1 - self.take_profit_pct / 100)
            
            return {
                'direction': 'short',
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
        
        return None
    
    def check_exit(self, index: int, position_direction: str) -> Optional[str]:
        """Exit on opposite crossover"""
        if index < max(self.fast_period, self.slow_period) + 1:
            return None
        
        current = self.data.iloc[index]
        previous = self.data.iloc[index - 1]
        
        # Exit LONG on bearish crossover
        if position_direction == 'long':
            if (previous['sma_fast'] >= previous['sma_slow'] and 
                current['sma_fast'] < current['sma_slow']):
                return 'bearish_crossover'
        
        # Exit SHORT on bullish crossover
        if position_direction == 'short':
            if (previous['sma_fast'] <= previous['sma_slow'] and 
                current['sma_fast'] > current['sma_slow']):
                return 'bullish_crossover'
        
        return None


class RSIStrategy(BaseStrategy):
    """
    RSI Oversold/Overbought Strategy
    
    Entry:
    - LONG when RSI crosses above oversold level (default 30)
    - SHORT when RSI crosses below overbought level (default 70)
    
    Exit:
    - Exit LONG when RSI crosses above overbought level
    - Exit SHORT when RSI crosses below oversold level
    """
    
    def __init__(self, rsi_period=14, oversold=30, overbought=70, 
                 stop_loss_pct=3.0, take_profit_pct=6.0):
        super().__init__()
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
        
    def init(self, data: pd.DataFrame):
        """Calculate RSI"""
        super().init(data)
        self.data['rsi'] = self._calculate_rsi(self.data['close'], self.rsi_period)
        
    def generate_signals(self, index: int) -> Optional[Dict]:
        """Generate entry signals based on RSI"""
        if index < self.rsi_period + 1:
            return None
        
        current = self.data.iloc[index]
        previous = self.data.iloc[index - 1]
        
        # LONG: RSI crosses above oversold
        if previous['rsi'] <= self.oversold and current['rsi'] > self.oversold:
            stop_loss = current['close'] * (1 - self.stop_loss_pct / 100)
            take_profit = current['close'] * (1 + self.take_profit_pct / 100)
            
            return {
                'direction': 'long',
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
        
        # SHORT: RSI crosses below overbought
        if previous['rsi'] >= self.overbought and current['rsi'] < self.overbought:
            stop_loss = current['close'] * (1 + self.stop_loss_pct / 100)
            take_profit = current['close'] * (1 - self.take_profit_pct / 100)
            
            return {
                'direction': 'short',
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
        
        return None
    
    def check_exit(self, index: int, position_direction: str) -> Optional[str]:
        """Exit on opposite RSI level"""
        if index < self.rsi_period + 1:
            return None
        
        current = self.data.iloc[index]
        previous = self.data.iloc[index - 1]
        
        # Exit LONG when RSI crosses above overbought
        if position_direction == 'long':
            if previous['rsi'] <= self.overbought and current['rsi'] > self.overbought:
                return 'rsi_overbought'
        
        # Exit SHORT when RSI crosses below oversold
        if position_direction == 'short':
            if previous['rsi'] >= self.oversold and current['rsi'] < self.oversold:
                return 'rsi_oversold'
        
        return None


class BollingerBandsStrategy(BaseStrategy):
    """
    Bollinger Bands Mean Reversion Strategy
    
    Entry:
    - LONG when price touches or crosses below lower band
    - SHORT when price touches or crosses above upper band
    
    Exit:
    - Exit LONG when price crosses above middle band (SMA)
    - Exit SHORT when price crosses below middle band
    """
    
    def __init__(self, period=20, num_std=2.0, stop_loss_pct=2.5, take_profit_pct=5.0):
        super().__init__()
        self.period = period
        self.num_std = num_std
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
    def init(self, data: pd.DataFrame):
        """Calculate Bollinger Bands"""
        super().init(data)
        self.data['bb_middle'] = self.data['close'].rolling(window=self.period).mean()
        std = self.data['close'].rolling(window=self.period).std()
        self.data['bb_upper'] = self.data['bb_middle'] + (std * self.num_std)
        self.data['bb_lower'] = self.data['bb_middle'] - (std * self.num_std)
        
    def generate_signals(self, index: int) -> Optional[Dict]:
        """Generate entry signals based on Bollinger Bands"""
        if index < self.period + 1:
            return None
        
        current = self.data.iloc[index]
        previous = self.data.iloc[index - 1]
        
        # LONG: price crosses below lower band
        if previous['close'] > previous['bb_lower'] and current['close'] <= current['bb_lower']:
            stop_loss = current['close'] * (1 - self.stop_loss_pct / 100)
            take_profit = current['close'] * (1 + self.take_profit_pct / 100)
            
            return {
                'direction': 'long',
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
        
        # SHORT: price crosses above upper band
        if previous['close'] < previous['bb_upper'] and current['close'] >= current['bb_upper']:
            stop_loss = current['close'] * (1 + self.stop_loss_pct / 100)
            take_profit = current['close'] * (1 - self.take_profit_pct / 100)
            
            return {
                'direction': 'short',
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
        
        return None
    
    def check_exit(self, index: int, position_direction: str) -> Optional[str]:
        """Exit when price returns to middle band"""
        if index < self.period + 1:
            return None
        
        current = self.data.iloc[index]
        previous = self.data.iloc[index - 1]
        
        # Exit LONG when price crosses above middle band
        if position_direction == 'long':
            if previous['close'] <= previous['bb_middle'] and current['close'] > current['bb_middle']:
                return 'crossed_middle_band'
        
        # Exit SHORT when price crosses below middle band
        if position_direction == 'short':
            if previous['close'] >= previous['bb_middle'] and current['close'] < current['bb_middle']:
                return 'crossed_middle_band'
        
        return None


class BuyAndHold(BaseStrategy):
    """
    Simple Buy and Hold Strategy
    Buys on first candle and holds until the end
    """
    
    def __init__(self):
        super().__init__()
        self.entered = False
        
    def generate_signals(self, index: int) -> Optional[Dict]:
        """Buy on first available candle"""
        if not self.entered and index > 0:
            self.entered = True
            return {
                'direction': 'long',
                'stop_loss': None,
                'take_profit': None
            }
        return None
    
    def check_exit(self, index: int, position_direction: str) -> Optional[str]:
        """Never exit (hold to end)"""
        return None
