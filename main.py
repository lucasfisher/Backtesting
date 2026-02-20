from backtest_engine import BacktestEngine

# Create engine
engine = BacktestEngine(initial_capital=10000)

# Load data
engine.load_data('data/full_avgo_1min_sorted.csv')

# Load strategy
engine.load_strategy('strategies/cvd_strategy.py', 'CVDDivergenceStrategyMLConservative')

# Run backtest
results = engine.run_backtest()

# Save results
engine.save_results(results, './results/my_backtest.json')