"""
Backtesting Engine for Trading Strategies
Reads candlestick data from CSV and executes strategies
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
from typing import Dict, List, Tuple, Optional
import importlib.util
import sys
from pathlib import Path


class Position:
    """Represents an open trading position"""
    def __init__(self, entry_price: float, size: float, direction: str, 
                 entry_time: datetime, stop_loss: float = None, take_profit: float = None):
        self.entry_price = entry_price
        self.size = size
        self.direction = direction  # 'long' or 'short'
        self.entry_time = entry_time
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.exit_price = None
        self.exit_time = None
        self.exit_reason = None
        self.pnl = 0.0
        
    def close(self, exit_price: float, exit_time: datetime, reason: str):
        """Close the position and calculate P&L"""
        self.exit_price = exit_price
        self.exit_time = exit_time
        self.exit_reason = reason
        
        if self.direction == 'long':
            self.pnl = (exit_price - self.entry_price) * self.size
        else:  # short
            self.pnl = (self.entry_price - exit_price) * self.size
            
    def to_dict(self) -> Dict:
        """Convert position to dictionary for output"""
        return {
            'entry_time': self.entry_time,
            'entry_price': self.entry_price,
            'exit_time': self.exit_time,
            'exit_price': self.exit_price,
            'direction': self.direction,
            'size': self.size,
            'pnl': self.pnl,
            'pnl_pct': (self.pnl / (self.entry_price * self.size)) * 100,
            'exit_reason': self.exit_reason,
            'duration': (self.exit_time - self.entry_time) if self.exit_time else None
        }


class BacktestEngine:
    """Main backtesting engine"""
    
    def __init__(self, initial_capital: float = 1000, position_size_pct: float = 10):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position_size_pct = position_size_pct
        self.current_position: Optional[Position] = None
        self.closed_positions: List[Position] = []
        self.data: pd.DataFrame = None
        self.strategy = None
        
    def load_data(self, csv_path: str) -> pd.DataFrame:
        """
        Load candlestick data from CSV.
        Supports headers: Time, Open, High, Low, Close, Change, %Change, Volume
        Also accepts common variations (date, datetime, o, h, l, c, vol, etc.)
        """
        print(f"Loading data from {csv_path}...")

        df = pd.read_csv(csv_path)

        # Normalize column names to lowercase and strip whitespace for mapping
        df.columns = df.columns.str.strip()
        normalized = {col: col.lower().strip() for col in df.columns}

        # Map normalized names back to standard internal names (all lowercase)
        column_mapping = {
            'Time': 'timestamp',
            'time': 'timestamp',
            'Date': 'timestamp',
            'date': 'timestamp',
            'Datetime': 'timestamp',
            'datetime': 'timestamp',
            'Open': 'open',
            'o': 'open',
            'High': 'high',
            'h': 'high',
            'Low': 'low',
            'l': 'low',
            'Close': 'close',
            'c': 'close',
            'Change': 'change',
            '%Change': 'pct_change',
            'Volume': 'volume',
            'v': 'volume',
            'vol': 'volume',
        }

        df.rename(columns=column_mapping, inplace=True)

        # Ensure required columns exist
        required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}. "
                f"Found columns: {list(df.columns)}"
            )

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.sort_values('timestamp', inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Convert OHLCV columns to numeric
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Convert optional columns to numeric if present
        for col in ['change', 'pct_change']:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace('%', '', regex=False),
                    errors='coerce'
                )

        # Remove rows with NaN in required columns
        df.dropna(subset=required_cols, inplace=True)

        print(f"Loaded {len(df)} candles from {df['timestamp'].min()} to {df['timestamp'].max()}")
        optional_cols = [c for c in ['change', 'pct_change'] if c in df.columns]
        if optional_cols:
            print(f"Optional columns included: {optional_cols}")

        self.data = df
        return df
    
    def load_strategy(self, strategy_path: str, strategy_class_name: str):
        """
        Dynamically load a strategy from a Python file
        
        Args:
            strategy_path: Path to the strategy .py file
            strategy_class_name: Name of the strategy class to instantiate
        """
        print(f"Loading strategy: {strategy_class_name} from {strategy_path}")
        
        # Load the module
        spec = importlib.util.spec_from_file_location("strategy_module", strategy_path)
        strategy_module = importlib.util.module_from_spec(spec)
        sys.modules["strategy_module"] = strategy_module
        spec.loader.exec_module(strategy_module)
        
        # Get the strategy class
        if not hasattr(strategy_module, strategy_class_name):
            raise ValueError(f"Strategy class '{strategy_class_name}' not found in {strategy_path}")
        
        strategy_class = getattr(strategy_module, strategy_class_name)
        self.strategy = strategy_class()
        
        print(f"Strategy loaded: {self.strategy.__class__.__name__}")
        return self.strategy
    
    def run_backtest(self) -> Dict:
        """
        Run the backtest on loaded data with loaded strategy
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        if self.strategy is None:
            raise ValueError("No strategy loaded. Call load_strategy() first.")
        
        print(f"\nRunning backtest with {self.strategy.__class__.__name__}...")
        print("=" * 60)
        
        # Initialize strategy with data
        self.strategy.init(self.data)
        
        # Iterate through each candle
        for i in range(len(self.data)):
            current_candle = self.data.iloc[i]
            
            # Check if we need to exit current position (stop loss, take profit, or strategy signal)
            if self.current_position is not None:
                exit_signal = self._check_exit(i, current_candle)
                if exit_signal:
                    self._close_position(current_candle['close'], current_candle['timestamp'], exit_signal)
            
            # Check for entry signals (only if no position)
            if self.current_position is None:
                entry_signal = self.strategy.generate_signals(i)
                if entry_signal:
                    self._open_position(i, current_candle, entry_signal)
        
        # Close any remaining open position at the end
        if self.current_position is not None:
            last_candle = self.data.iloc[-1]
            self._close_position(last_candle['close'], last_candle['timestamp'], 'end_of_data')
        
        # Calculate and return results
        results = self._calculate_results()
        self._print_results(results)
        
        return results
    
    def _check_exit(self, index: int, candle: pd.Series) -> Optional[str]:
        """Check if we should exit the current position"""
        if self.current_position is None:
            return None
        
        # Check stop loss
        if self.current_position.stop_loss:
            if self.current_position.direction == 'long':
                if candle['low'] <= self.current_position.stop_loss:
                    return 'stop_loss'
            else:  # short
                if candle['high'] >= self.current_position.stop_loss:
                    return 'stop_loss'
        
        # Check take profit
        if self.current_position.take_profit:
            if self.current_position.direction == 'long':
                if candle['high'] >= self.current_position.take_profit:
                    return 'take_profit'
            else:  # short
                if candle['low'] <= self.current_position.take_profit:
                    return 'take_profit'
        
        # Check strategy exit signal
        exit_signal = self.strategy.check_exit(index, self.current_position.direction)
        if exit_signal:
            return exit_signal
        
        return None
    
    def _open_position(self, index: int, candle: pd.Series, signal: Dict):
        """Open a new position"""
        direction = signal['direction']  # 'long' or 'short'
        entry_price = candle['close']
        
        # Calculate position size
        position_value = self.capital * (self.position_size_pct / 100)
        size = position_value / entry_price
        
        # Get stop loss and take profit from signal
        stop_loss = signal.get('stop_loss', None)
        take_profit = signal.get('take_profit', None)
        
        self.current_position = Position(
            entry_price=entry_price,
            size=size,
            direction=direction,
            entry_time=candle['timestamp'],
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        print(f"\n{'LONG' if direction == 'long' else 'SHORT'} Entry @ {entry_price:.2f} on {candle['timestamp']}")
        if stop_loss:
            print(f"  Stop Loss: {stop_loss:.2f}")
        if take_profit:
            print(f"  Take Profit: {take_profit:.2f}")
    
    def _close_position(self, exit_price: float, exit_time: datetime, reason: str):
        """Close the current position"""
        if self.current_position is None:
            return
        
        self.current_position.close(exit_price, exit_time, reason)
        
        # Update capital
        self.capital += self.current_position.pnl
        
        print(f"Exit @ {exit_price:.2f} on {exit_time} [{reason}]")
        print(f"  P&L: ${self.current_position.pnl:.2f} ({self.current_position.pnl / (self.current_position.entry_price * self.current_position.size) * 100:.2f}%)")
        print(f"  Capital: ${self.capital:.2f}")
        
        self.closed_positions.append(self.current_position)
        self.current_position = None
    
    def _calculate_results(self) -> Dict:
        """Calculate backtest performance metrics"""
        if not self.closed_positions:
            return {
                'total_trades': 0,
                'error': 'No trades executed'
            }
        
        trades_df = pd.DataFrame([p.to_dict() for p in self.closed_positions])
        
        # Basic metrics
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = len(trades_df[trades_df['pnl'] < 0])
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # P&L metrics
        total_pnl = trades_df['pnl'].sum()
        total_return_pct = (total_pnl / self.initial_capital) * 100
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0
        
        # Risk metrics
        profit_factor = abs(trades_df[trades_df['pnl'] > 0]['pnl'].sum() / 
                           trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if losing_trades > 0 else float('inf')
        
        max_drawdown = 0
        peak = self.initial_capital
        equity_curve = [self.initial_capital]
        
        for pnl in trades_df['pnl']:
            equity_curve.append(equity_curve[-1] + pnl)
            if equity_curve[-1] > peak:
                peak = equity_curve[-1]
            drawdown = ((peak - equity_curve[-1]) / peak) * 100
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        # Sharpe ratio (simplified - assumes daily returns)
        returns = trades_df['pnl_pct'].values
        sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if len(returns) > 1 and returns.std() != 0 else 0
        
        results = {
            'strategy_name': self.strategy.__class__.__name__,
            'period': f"{self.data['timestamp'].min()} to {self.data['timestamp'].max()}",
            'total_candles': len(self.data),
            'initial_capital': self.initial_capital,
            'final_capital': self.capital,
            'total_return_pct': total_return_pct,
            'total_pnl': total_pnl,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate_pct': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown_pct': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'trades': trades_df.to_dict('records'),
            'equity_curve': equity_curve
        }
        
        return results
    
    def _print_results(self, results: Dict):
        """Print backtest results in a formatted way"""
        print("\n" + "=" * 60)
        print("BACKTEST RESULTS")
        print("=" * 60)
        print(f"Strategy: {results['strategy_name']}")
        print(f"Period: {results['period']}")
        print(f"Total Candles: {results['total_candles']}")
        print("\n" + "-" * 60)
        print("PERFORMANCE")
        print("-" * 60)
        print(f"Initial Capital: ${results['initial_capital']:,.2f}")
        print(f"Final Capital: ${results['final_capital']:,.2f}")
        print(f"Total Return: {results['total_return_pct']:.2f}%")
        print(f"Total P&L: ${results['total_pnl']:,.2f}")
        print("\n" + "-" * 60)
        print("TRADE STATISTICS")
        print("-" * 60)
        print(f"Total Trades: {results['total_trades']}")
        print(f"Winning Trades: {results['winning_trades']}")
        print(f"Losing Trades: {results['losing_trades']}")
        print(f"Win Rate: {results['win_rate_pct']:.2f}%")
        print(f"Average Win: ${results['avg_win']:.2f}")
        print(f"Average Loss: ${results['avg_loss']:.2f}")
        print(f"Profit Factor: {results['profit_factor']:.2f}")
        print("\n" + "-" * 60)
        print("RISK METRICS")
        print("-" * 60)
        print(f"Max Drawdown: {results['max_drawdown_pct']:.2f}%")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
        print("=" * 60)
    
    def save_results(self, results: Dict, output_path: str):
        """Save backtest results to JSON file"""
        # Convert datetime objects to strings for JSON serialization
        results_copy = results.copy()
        if 'trades' in results_copy:
            for trade in results_copy['trades']:
                if 'entry_time' in trade and trade['entry_time']:
                    trade['entry_time'] = str(trade['entry_time'])
                if 'exit_time' in trade and trade['exit_time']:
                    trade['exit_time'] = str(trade['exit_time'])
                if 'duration' in trade and trade['duration']:
                    trade['duration'] = str(trade['duration'])
        
        with open(output_path, 'w') as f:
            json.dump(results_copy, f, indent=2)
        
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    # Example usage
    print("Backtesting Engine")
    print("=" * 60)
    print("Usage: Modify the paths below and run this script")
    print("\nExample:")
    print("  engine = BacktestEngine(initial_capital=10000)")
    print("  engine.load_data('data/BTCUSD_1h.csv')")
    print("  engine.load_strategy('strategies.py', 'SimpleMovingAverageCrossover')")
    print("  results = engine.run_backtest()")
    print("  engine.save_results(results, 'results/backtest_results.json')")
    print("=" * 60)
