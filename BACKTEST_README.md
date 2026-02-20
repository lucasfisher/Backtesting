# Python Backtesting Framework

A flexible backtesting engine for testing trading strategies on candlestick data.

## Features

- ✅ Load candlestick data from CSV files
- ✅ Run multiple strategies on the same data
- ✅ Compare performance across strategies
- ✅ Detailed performance metrics (win rate, profit factor, Sharpe ratio, etc.)
- ✅ Save results to JSON for further analysis
- ✅ Easy to extend with custom strategies

## Quick Start

### 1. Install Required Packages

```bash
pip install pandas numpy
```

### 2. Prepare Your Data

Create a CSV file with candlestick data. Required columns:
- `timestamp` - Date/time of the candle
- `open` - Opening price
- `high` - Highest price
- `low` - Lowest price
- `close` - Closing price
- `volume` - Trading volume

Example format:
```csv
timestamp,open,high,low,close,volume
2024-01-01 00:00:00,42000,42500,41800,42300,1500000
2024-01-01 01:00:00,42300,42800,42100,42600,1600000
```

A sample data file is included at `data/sample_data.csv`

### 3. Run a Single Strategy

```python
from backtest_engine import BacktestEngine

# Create engine
engine = BacktestEngine(initial_capital=10000)

# Load data
engine.load_data('data/sample_data.csv')

# Load strategy
engine.load_strategy('strategies.py', 'SimpleMovingAverageCrossover')

# Run backtest
results = engine.run_backtest()

# Save results
engine.save_results(results, 'results/my_backtest.json')
```

### 4. Run Multiple Strategies

```python
from run_multiple_strategies import run_multiple_strategies, compare_strategies

strategies = [
    {'name': 'SMA_Cross', 'file': 'strategies.py', 'class': 'SimpleMovingAverageCrossover'},
    {'name': 'RSI', 'file': 'strategies.py', 'class': 'RSIStrategy'},
    {'name': 'BB_Bands', 'file': 'strategies.py', 'class': 'BollingerBandsStrategy'},
]

results = run_multiple_strategies('data/sample_data.csv', strategies)
compare_strategies(results)
```

## Built-in Strategies

### 1. SimpleMovingAverageCrossover
Classic SMA crossover strategy
- **Long**: Fast SMA crosses above Slow SMA
- **Short**: Fast SMA crosses below Slow SMA
- Parameters: `fast_period`, `slow_period`, `stop_loss_pct`, `take_profit_pct`

### 2. RSIStrategy
RSI overbought/oversold strategy
- **Long**: RSI crosses above oversold level (30)
- **Short**: RSI crosses below overbought level (70)
- Parameters: `rsi_period`, `oversold`, `overbought`, `stop_loss_pct`, `take_profit_pct`

### 3. BollingerBandsStrategy
Mean reversion using Bollinger Bands
- **Long**: Price touches lower band
- **Short**: Price touches upper band
- Parameters: `period`, `num_std`, `stop_loss_pct`, `take_profit_pct`

### 4. BuyAndHold
Simple buy and hold benchmark
- Buys on first candle and holds until end

## Creating Custom Strategies

Create a new strategy by inheriting from `BaseStrategy`:

```python
from strategies import BaseStrategy
import pandas as pd

class MyCustomStrategy(BaseStrategy):
    def __init__(self, my_param=10):
        super().__init__()
        self.my_param = my_param
        
    def init(self, data: pd.DataFrame):
        """Calculate indicators here"""
        super().init(data)
        # Add your indicators
        self.data['my_indicator'] = self.data['close'].rolling(self.my_param).mean()
        
    def generate_signals(self, index: int):
        """Return entry signals"""
        if index < self.my_param:
            return None
            
        current = self.data.iloc[index]
        
        # Your entry logic
        if current['close'] > current['my_indicator']:
            return {
                'direction': 'long',
                'stop_loss': current['close'] * 0.98,
                'take_profit': current['close'] * 1.04
            }
        
        return None
    
    def check_exit(self, index: int, position_direction: str):
        """Return exit signals (optional)"""
        # Your exit logic
        return None
```

Then test it:

```python
engine = BacktestEngine()
engine.load_data('data/my_data.csv')
engine.load_strategy('my_strategies.py', 'MyCustomStrategy')
results = engine.run_backtest()
```

## Output Metrics

Each backtest provides:

**Performance**
- Initial/Final Capital
- Total Return %
- Total P&L

**Trade Statistics**
- Total Trades
- Winning/Losing Trades
- Win Rate %
- Average Win/Loss
- Profit Factor

**Risk Metrics**
- Maximum Drawdown %
- Sharpe Ratio

**Trade Details**
- Entry/Exit times and prices
- P&L per trade
- Exit reasons
- Trade duration

## File Structure

```
.
├── backtest_engine.py           # Main backtesting engine
├── strategies.py                # Built-in strategy examples
├── run_multiple_strategies.py   # Multi-strategy comparison script
├── data/
│   └── sample_data.csv         # Example candlestick data
└── results/                     # Output directory (auto-created)
    ├── strategy_results.json
    └── strategy_comparison.json
```

## Tips for Good Backtesting

1. **Use enough data**: Test on at least 1-2 years of data
2. **Avoid overfitting**: Don't optimize parameters on the same data you test on
3. **Account for costs**: Real trading has fees and slippage
4. **Walk-forward testing**: Split data into train/test periods
5. **Multiple assets**: Test on different instruments
6. **Different market conditions**: Include bull, bear, and sideways markets

## Converting from Pine Script

If you have a Pine Script strategy, here's how to convert:

| Pine Script | Python Equivalent |
|-------------|-------------------|
| `ta.sma(close, 20)` | `data['close'].rolling(20).mean()` |
| `ta.rsi(close, 14)` | Custom function (see RSIStrategy) |
| `ta.highest(high, 10)` | `data['high'].rolling(10).max()` |
| `ta.lowest(low, 10)` | `data['low'].rolling(10).min()` |
| `crossover(a, b)` | `(prev_a <= prev_b) and (curr_a > curr_b)` |

## Advanced Usage

### Custom Position Sizing

Modify the `BacktestEngine` class:

```python
# In backtest_engine.py, modify _open_position method
position_value = self.capital * 0.5  # Use 50% of capital per trade
```

### Multiple Timeframes

Load data at different timeframes and resample:

```python
# Daily data from hourly
daily_data = hourly_data.resample('D', on='timestamp').agg({
    'open': 'first',
    'high': 'max',
    'low': 'min',
    'close': 'last',
    'volume': 'sum'
})
```

### Commission and Slippage

Add to position opening/closing:

```python
# Deduct commission
commission = entry_price * size * 0.001  # 0.1% commission
self.capital -= commission
```

## Troubleshooting

**"Missing required columns"**
- Check your CSV has: timestamp, open, high, low, close, volume
- Column names should be lowercase

**"No trades executed"**
- Strategy conditions may be too strict
- Not enough historical data for indicators
- Check indicator calculation requirements

**"Strategy not found"**
- Verify class name matches exactly (case-sensitive)
- Ensure strategy file path is correct

## License

Free to use and modify for your trading research.

## Disclaimer

This is for educational and research purposes only. Past performance does not guarantee future results. Always test thoroughly before risking real capital.
