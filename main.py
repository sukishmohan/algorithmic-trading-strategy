"""
Algorithmic Trading Strategy - Main Entry Point

Orchestrates the complete backtesting workflow:
1. Download data once and cache it
2. Run full backtest
3. Run Walk-Forward Analysis
4. Calculate Robustness Score
5. Print final summary and save plots
"""

import os
import pandas as pd
import numpy as np
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

from backtest import run_full_backtest, download_stock_data, plot_equity_curve, print_backtest_results
from walk_forward import run_wfa_main, get_wfa_folds
from robustness import calculate_robustness_score, print_robustness_results


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Configuration constants
STOCK_SYMBOL = 'AAPL'
DATA_START = '2015-01-01'
DATA_END = '2024-12-31'
DATA_CACHE_FILE = 'market_data_cache.pkl'


def load_or_download_data(symbol, start_date, end_date, cache_file=DATA_CACHE_FILE):
    """
    Load cached data or download fresh data from yfinance.
    
    Args:
        symbol (str): Stock ticker symbol
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        cache_file (str): Path to cache file
    
    Returns:
        pd.DataFrame: OHLCV historical data
    """
    # Check if cached data exists and is valid
    if os.path.exists(cache_file):
        try:
            logger.info(f"Loading cached data from {cache_file}")
            data = pd.read_pickle(cache_file)
            
            # Verify date range
            if (data.index[0].date() <= pd.to_datetime(start_date).date() and
                data.index[-1].date() >= pd.to_datetime(end_date).date()):
                logger.info("Cache valid, using cached data")
                return data.loc[start_date:end_date]
            else:
                logger.info("Cache date range insufficient, downloading fresh data")
        except Exception as e:
            logger.warning(f"Could not load cache: {e}")
    
    # Download fresh data
    logger.info("Downloading fresh data")
    data = download_stock_data(symbol, start_date, end_date)
    
    # Cache for future use
    try:
        data.to_pickle(cache_file)
        logger.info(f"Data cached to {cache_file}")
    except Exception as e:
        logger.warning(f"Could not cache data: {e}")
    
    return data


def build_oos_data_dict(data_df):
    """
    Build a dictionary mapping fold numbers to OOS data for stability testing.
    
    Args:
        data_df (pd.DataFrame): Full historical data
    
    Returns:
        dict: Mapping of fold_num -> oos_data
    """
    oos_data_dict = {}
    
    for fold_num, _, oos_data in get_wfa_folds(data_df):
        oos_data_dict[fold_num] = oos_data.copy()
    
    return oos_data_dict


def create_wfa_results_plot(fold_results, filename='wfa_results.png'):
    """
    Create visualization of WFA results across folds.
    
    Args:
        fold_results (list): Results from all WFA folds
        filename (str): Output filename
    """
    try:
        if not fold_results:
            logger.warning("No fold results to plot")
            return
        
        logger.info(f"Creating WFA results plot: {filename}")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        folds = [r['fold'] for r in fold_results]
        is_sharpes = [r['is_sharpe'] for r in fold_results]
        oos_sharpes = [r['oos_sharpe'] for r in fold_results]
        oos_returns = [r['oos_return'] for r in fold_results]
        oos_max_dds = [r['oos_max_dd'] for r in fold_results]
        
        # Plot 1: IS vs OOS Sharpe Ratio
        ax1.plot(folds, is_sharpes, 'o-', label='IS Sharpe', linewidth=2, markersize=8)
        ax1.plot(folds, oos_sharpes, 's-', label='OOS Sharpe', linewidth=2, markersize=8)
        ax1.set_xlabel('Fold Number')
        ax1.set_ylabel('Sharpe Ratio')
        ax1.set_title('Sharpe Ratio: In-Sample vs Out-of-Sample')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: OOS Return by Fold
        colors = ['green' if r > 0 else 'red' for r in oos_returns]
        ax2.bar(folds, oos_returns, color=colors, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Fold Number')
        ax2.set_ylabel('Return (%)')
        ax2.set_title('Out-of-Sample Returns by Fold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: OOS Max Drawdown by Fold
        ax3.bar(folds, oos_max_dds, color='orange', alpha=0.7)
        ax3.axhline(y=10, color='red', linestyle='--', linewidth=1, label='10% target')
        ax3.set_xlabel('Fold Number')
        ax3.set_ylabel('Max Drawdown (%)')
        ax3.set_title('Maximum Drawdown by Fold')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Cumulative OOS Return
        cumulative_returns = []
        cumulative = 1
        for r in oos_returns:
            cumulative *= (1 + r / 100)
            cumulative_returns.append((cumulative - 1) * 100)
        
        ax4.plot(folds, cumulative_returns, 'o-', linewidth=2, markersize=8, color='purple')
        ax4.set_xlabel('Fold Number')
        ax4.set_ylabel('Cumulative Return (%)')
        ax4.set_title('Cumulative Out-of-Sample Returns')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"WFA results plot saved to {filename}")
    except Exception as e:
        logger.warning(f"Could not create WFA plot: {e}")


def print_final_summary(backtest_results, wfa_metrics, robustness_score):
    """
    Print final results summary table.
    
    Args:
        backtest_results (dict): Full backtest results
        wfa_metrics (dict): WFA aggregated metrics
        robustness_score (dict): Robustness score components
    """
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    print(f"{'Metric':<40} {'Value':<40}")
    print("-"*80)
    print(f"{'Stock Symbol':<40} {backtest_results['symbol']:<40}")
    print(f"{'Backtest Period':<40} {backtest_results['start_date']} to {backtest_results['end_date']:<21}")
    print(f"{'Starting Capital':<40} ${backtest_results['starting_cash']:,.2f}")
    print(f"{'Ending Capital (Full Backtest)':<40} ${backtest_results['final_value']:,.2f}")
    print(f"{'Total Return %':<40} {backtest_results['total_return_pct']:.2f}%")
    print(f"{'Maximum Drawdown %':<40} {backtest_results['max_drawdown_pct']:.2f}%")
    print(f"{'Sharpe Ratio':<40} {backtest_results['sharpe_ratio']:.4f}")
    print(f"{'Total Trades (Full Period)':<40} {backtest_results['num_trades']}")
    print("-"*80)
    print(f"{'WFA Folds':<40} {wfa_metrics['num_folds']}")
    print(f"{'WFA Efficiency Ratio':<40} {wfa_metrics['efficiency_ratio']:.4f} (target > 0.5)")
    print(f"{'OOS Win Rate':<40} {wfa_metrics['oos_win_rate']:.2%}")
    print(f"{'Mean OOS Sharpe':<40} {wfa_metrics['mean_oos_sharpe']:.4f}")
    print(f"{'Mean OOS Return %':<40} {wfa_metrics['mean_oos_return']:.2f}%")
    print("-"*80)
    print(f"{'ROBUSTNESS SCORE':<40} {robustness_score['total_score']:.2f}/100")
    print(f"{'  - WFA Efficiency Component':<40} {robustness_score['efficiency_score']:.2f}/25")
    print(f"{'  - OOS Consistency Component':<40} {robustness_score['consistency_score']:.2f}/25")
    print(f"{'  - Parameter Stability Component':<40} {robustness_score['stability_score']:.2f}/25")
    print(f"{'  - Drawdown Control Component':<40} {robustness_score['drawdown_score']:.2f}/25")
    print("-"*80)
    
    if robustness_score['total_score'] > 75:
        print(f"{'ROBUSTNESS RESULT':<40} [PASS] Score > 75")
    else:
        print(f"{'ROBUSTNESS RESULT':<40} [FAIL] Score <= 75")
    
    print("="*80 + "\n")


def main():
    """
    Main execution function.
    
    Orchestrates:
    1. Data loading/downloading
    2. Full backtest
    3. Walk-Forward Analysis
    4. Robustness Score calculation
    5. Results summary and plotting
    """
    logger.info("="*80)
    logger.info("ALGORITHMIC TRADING STRATEGY - COMPLETE WORKFLOW")
    logger.info("="*80)
    
    try:
        # Step 1: Load data
        logger.info("\n[STEP 1] Loading market data")
        data_df = load_or_download_data(STOCK_SYMBOL, DATA_START, DATA_END)
        logger.info(f"Loaded {len(data_df)} trading days")
        
        # Step 2: Run full backtest
        logger.info("\n[STEP 2] Running full backtest")
        backtest_results = run_full_backtest(data_df, STOCK_SYMBOL)
        print_backtest_results(backtest_results)
        plot_equity_curve(backtest_results['cerebro'], backtest_results['strat'], 'equity_curve.png')
        
        # Step 3: Run Walk-Forward Analysis
        logger.info("\n[STEP 3] Running Walk-Forward Analysis")
        fold_results, wfa_metrics = run_wfa_main(data_df)
        
        # Step 4: Build OOS data dictionary for robustness analysis
        logger.info("\n[STEP 4] Building OOS data dictionary for robustness analysis")
        oos_data_dict = build_oos_data_dict(data_df)
        
        # Step 5: Calculate Robustness Score
        logger.info("\n[STEP 5] Calculating Robustness Score")
        robustness_score = calculate_robustness_score(fold_results, wfa_metrics, oos_data_dict)
        print_robustness_results(robustness_score)
        
        # Step 6: Print final summary
        logger.info("\n[STEP 6] Printing final summary")
        print_final_summary(backtest_results, wfa_metrics, robustness_score)
        
        # Step 7: Create plots
        logger.info("\n[STEP 7] Creating plots")
        create_wfa_results_plot(fold_results, 'wfa_results.png')
        logger.info("Plots saved: equity_curve.png, wfa_results.png")
        
        logger.info("\n" + "="*80)
        logger.info("WORKFLOW COMPLETE")
        logger.info("="*80)
        
        # Return success code
        return 0
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    exit_code = main()
    exit(exit_code)
