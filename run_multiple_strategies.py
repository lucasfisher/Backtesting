"""
Example: Run Multiple Strategies and Compare Results

This script demonstrates how to:
1. Load candlestick data from CSV
2. Run multiple different strategies
3. Compare their performance
4. Save results to files
"""

from backtest_engine import BacktestEngine
import json
from datetime import datetime


def run_multiple_strategies(csv_path: str, strategies_config: list, initial_capital: float = 10000):
    """
    Run multiple strategies on the same data and compare results
    
    Args:
        csv_path: Path to CSV file with candlestick data
        strategies_config: List of dicts with 'file', 'class', and 'name' keys
        initial_capital: Starting capital for backtests
    
    Returns:
        List of results dictionaries
    """
    
    all_results = []
    
    print(f"\n{'='*80}")
    print(f"RUNNING MULTIPLE STRATEGY BACKTEST")
    print(f"{'='*80}")
    print(f"Data: {csv_path}")
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Strategies to test: {len(strategies_config)}")
    print(f"{'='*80}\n")
    
    for i, config in enumerate(strategies_config, 1):
        print(f"\n{'#'*80}")
        print(f"STRATEGY {i}/{len(strategies_config)}: {config['name']}")
        print(f"{'#'*80}\n")
        
        try:
            # Create new engine for each strategy
            engine = BacktestEngine(initial_capital=initial_capital)
            
            # Load data
            engine.load_data(csv_path)
            
            # Load strategy
            engine.load_strategy(config['file'], config['class'])
            
            # Run backtest
            results = engine.run_backtest()
            
            # Add strategy name to results
            results['config'] = config
            
            # Save individual results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"results/{config['name']}_{timestamp}.json"
            engine.save_results(results, output_file)
            
            all_results.append(results)
            
        except Exception as e:
            print(f"\n❌ ERROR running {config['name']}: {str(e)}")
            print(f"Skipping this strategy and continuing...\n")
            continue
    
    return all_results


def compare_strategies(results: list):
    """
    Print a comparison table of all strategy results
    """
    if not results:
        print("No results to compare!")
        return
    
    print(f"\n\n{'='*100}")
    print(f"STRATEGY COMPARISON")
    print(f"{'='*100}\n")
    
    # Header
    print(f"{'Strategy':<30} {'Return %':<12} {'Trades':<10} {'Win Rate %':<12} "
          f"{'Profit Factor':<15} {'Max DD %':<12} {'Sharpe':<10}")
    print(f"{'-'*100}")
    
    # Sort by return
    sorted_results = sorted(results, key=lambda x: x.get('total_return_pct', -999999), reverse=True)
    
    for result in sorted_results:
        name = result['strategy_name'][:28]
        ret = result.get('total_return_pct', 0)
        trades = result.get('total_trades', 0)
        win_rate = result.get('win_rate_pct', 0)
        pf = result.get('profit_factor', 0)
        dd = result.get('max_drawdown_pct', 0)
        sharpe = result.get('sharpe_ratio', 0)
        
        print(f"{name:<30} {ret:>10.2f}% {trades:>9} {win_rate:>10.2f}% "
              f"{pf:>13.2f} {dd:>10.2f}% {sharpe:>9.2f}")
    
    print(f"{'='*100}\n")
    
    # Highlight best performers
    if len(sorted_results) > 0:
        best = sorted_results[0]
        print(f"🏆 Best Overall Return: {best['strategy_name']} ({best['total_return_pct']:.2f}%)")
        
        best_sharpe = max(sorted_results, key=lambda x: x.get('sharpe_ratio', -999))
        if best_sharpe.get('sharpe_ratio', 0) > 0:
            print(f"📊 Best Risk-Adjusted Return: {best_sharpe['strategy_name']} "
                  f"(Sharpe: {best_sharpe['sharpe_ratio']:.2f})")
        
        best_win_rate = max(sorted_results, key=lambda x: x.get('win_rate_pct', 0))
        print(f"🎯 Best Win Rate: {best_win_rate['strategy_name']} "
              f"({best_win_rate['win_rate_pct']:.2f}%)")
        
        print()


def save_comparison(results: list, output_path: str):
    """Save comparison results to JSON file"""
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'num_strategies': len(results),
        'strategies': []
    }
    
    for result in results:
        comparison['strategies'].append({
            'name': result['strategy_name'],
            'total_return_pct': result.get('total_return_pct', 0),
            'total_trades': result.get('total_trades', 0),
            'win_rate_pct': result.get('win_rate_pct', 0),
            'profit_factor': result.get('profit_factor', 0),
            'max_drawdown_pct': result.get('max_drawdown_pct', 0),
            'sharpe_ratio': result.get('sharpe_ratio', 0),
            'final_capital': result.get('final_capital', 0)
        })
    
    with open(output_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"Comparison saved to {output_path}\n")


if __name__ == "__main__":
    # Example usage
    
    # Define strategies to test
    strategies_to_test = [
        {
            'name': 'SMA_Crossover_20_50',
            'file': 'strategies.py',
            'class': 'SimpleMovingAverageCrossover'
        },
        {
            'name': 'RSI_Strategy',
            'file': 'strategies.py',
            'class': 'RSIStrategy'
        },
        {
            'name': 'Bollinger_Bands',
            'file': 'strategies.py',
            'class': 'BollingerBandsStrategy'
        },
        {
            'name': 'Buy_And_Hold',
            'file': 'strategies.py',
            'class': 'BuyAndHold'
        }
    ]
    
    # Path to your CSV data file
    # Format: timestamp, open, high, low, close, volume
    csv_data_path = 'data/candlestick_data.csv'
    
    print("\n" + "="*80)
    print("MULTI-STRATEGY BACKTESTING FRAMEWORK")
    print("="*80)
    print("\nThis script will:")
    print("  1. Load candlestick data from CSV")
    print("  2. Run multiple strategies on the same data")
    print("  3. Compare their performance")
    print("  4. Save results to files")
    print("\nTo use this script:")
    print(f"  1. Place your CSV file at: {csv_data_path}")
    print("     Required columns: timestamp, open, high, low, close, volume")
    print("  2. Modify the strategies_to_test list above")
    print("  3. Run: python run_multiple_strategies.py")
    print("\nOr import this module and call run_multiple_strategies() directly")
    print("="*80 + "\n")
    
    # Uncomment below to run automatically
    # Make sure you have a CSV file at the specified path first!
    
    # results = run_multiple_strategies(
    #     csv_path=csv_data_path,
    #     strategies_config=strategies_to_test,
    #     initial_capital=10000
    # )
    # 
    # compare_strategies(results)
    # save_comparison(results, 'results/strategy_comparison.json')
