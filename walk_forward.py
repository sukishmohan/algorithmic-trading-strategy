"""
Walk-Forward Analysis (WFA) Engine

Implements rolling walk-forward analysis with in-sample optimization
and out-of-sample testing. Each fold consists of:
- In-sample (IS) period: 2 years of data for optimization
- Out-of-sample (OOS) period: 6 months for validation
- Rolling window: advances 6 months each iteration
"""

import backtrader as bt
import pandas as pd
import numpy as np
import logging
from itertools import product
from datetime import datetime, timedelta

from strategy import DualEMACrossoverStrategy
from backtest import (
    create_backtrader_data_feed, DEFAULT_STARTING_CASH, COMMISSION_RATE, STOCK_SYMBOL
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# WFA Configuration Constants
IS_PERIOD_DAYS = 504  # ~2 years (252 trading days/year * 2)
OOS_PERIOD_DAYS = 126  # ~6 months (252 trading days/year * 0.5)
STEP_DAYS = 126  # Roll forward by 6 months
MIN_TRADES_PER_FOLD = 2  # Minimum trades to include fold in analysis
OPTIMIZATION_TIMEOUT = 300  # seconds

# Parameter grid for optimization
PARAM_GRID = {
    'ma_period': [10, 15, 20, 25, 30],
}


def get_wfa_folds(data_df):
    """
    Generate walk-forward analysis folds from historical data.
    
    Each fold contains (IS_start, IS_end, OOS_start, OOS_end) date pairs.
    
    Args:
        data_df (pd.DataFrame): Full historical OHLCV data
    
    Yields:
        tuple: (fold_number, is_data, oos_data)
            - fold_number (int): Fold identifier
            - is_data (pd.DataFrame): In-sample training data
            - oos_data (pd.DataFrame): Out-of-sample test data
    """
    dates = data_df.index
    
    fold_number = 1
    is_start_idx = 0
    
    while True:
        # Calculate fold boundaries
        is_end_idx = is_start_idx + IS_PERIOD_DAYS
        oos_end_idx = is_end_idx + OOS_PERIOD_DAYS
        
        # Break if not enough data for complete fold
        if oos_end_idx >= len(dates):
            logger.info(f"Reached end of data. Total folds: {fold_number - 1}")
            break
        
        # Extract fold data
        is_data = data_df.iloc[is_start_idx:is_end_idx].copy()
        oos_data = data_df.iloc[is_end_idx:oos_end_idx].copy()
        
        logger.info(f"Fold {fold_number}: IS [{is_data.index[0].date()} to {is_data.index[-1].date()}] "
                   f"OOS [{oos_data.index[0].date()} to {oos_data.index[-1].date()}]")
        
        yield fold_number, is_data, oos_data
        
        # Advance to next fold
        is_start_idx += STEP_DAYS
        fold_number += 1


def optimize_in_sample(is_data, param_grid):
    """
    Optimize strategy parameters on in-sample data using Backtrader.
    
    Returns best parameters selected by Sharpe ratio.
    
    Args:
        is_data (pd.DataFrame): In-sample training data
        param_grid (dict): Parameter space to optimize
    
    Returns:
        dict: Best parameters with highest Sharpe ratio
        dict: Optimizer results for all parameter combinations
    """
    logger.info("Starting in-sample optimization")
    
    cerebro = bt.Cerebro(maxcpus=1)  # Single-threaded for stability
    cerebro.broker.setcash(DEFAULT_STARTING_CASH)
    cerebro.broker.setcommission(commission=COMMISSION_RATE)
    
    # Add analyzers first
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    
    # Add data feed
    data_feed = create_backtrader_data_feed(is_data, STOCK_SYMBOL)
    cerebro.adddata(data_feed)
    
    # Run optimizer
    try:
        results = cerebro.optstrategy(
            DualEMACrossoverStrategy,
            ma_period=param_grid['ma_period'],
        )
    except Exception as e:
        logger.error(f"Optimization error: {e}")
        results = None
    
    # Extract results and find best parameters by Sharpe ratio
    best_sharpe = -np.inf
    best_params = None
    optimization_results = []
    
    if results is None:
        logger.warning("Optimization returned None, using default parameters")
        best_params = {
            'ma_period': 20,
        }
        return best_params, optimization_results
    
    for strat_result in results:
        try:
            sharpe = strat_result.analyzers.sharpe.get_analysis().get('f-sharperatio', -np.inf)
            returns_analysis = strat_result.analyzers.returns.get_analysis()
            total_return = returns_analysis.get('rtot', 0)
            
            params = {
                'ma_period': strat_result.params.ma_period,
            }
            
            optimization_results.append({
                'params': params,
                'sharpe': sharpe,
                'return': total_return,
            })
            
            if sharpe > best_sharpe and not np.isnan(sharpe):
                best_sharpe = sharpe
                best_params = params
        except Exception as e:
            logger.debug(f"Error extracting result: {e}")
            continue
    
    if best_params is None:
        logger.warning("No valid optimization results found, using defaults")
        best_params = {
            'ma_period': 20,
        }
    
    logger.info(f"Best IS parameters: {best_params}, Sharpe: {best_sharpe:.4f}")
    return best_params, optimization_results


def run_oos_backtest(oos_data, best_params):
    """
    Run strategy on out-of-sample data with fixed parameters.
    
    No re-optimization — uses parameters from in-sample period.
    
    Args:
        oos_data (pd.DataFrame): Out-of-sample test data
        best_params (dict): Fixed parameters from IS optimization
    
    Returns:
        dict: OOS performance metrics
    """
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(DEFAULT_STARTING_CASH)
    cerebro.broker.setcommission(commission=COMMISSION_RATE)
    
    # Add strategy with best parameters from IS
    cerebro.addstrategy(
        DualEMACrossoverStrategy,
        ma_period=best_params['ma_period'],
    )
    
    # Add analyzers
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    
    # Add data feed
    data_feed = create_backtrader_data_feed(oos_data, STOCK_SYMBOL)
    cerebro.adddata(data_feed)
    
    # Run backtest
    results = cerebro.run()
    strat = results[0]
    
    # Extract metrics
    sharpe = strat.analyzers.sharpe.get_analysis().get('f-sharperatio', np.nan)
    drawdown_analysis = strat.analyzers.drawdown.get_analysis()
    
    # Extract max drawdown safely
    try:
        max_dd_data = drawdown_analysis.get('max', {'drawdown': 0})
        if isinstance(max_dd_data, dict):
            max_dd = max_dd_data.get('drawdown', 0)
        else:
            max_dd = max_dd_data if max_dd_data else 0
        # Clamp to valid range and convert to percentage
        max_dd = max(0, min(1, float(max_dd)))
        max_dd_pct = max_dd * 100
    except:
        max_dd_pct = 0
    
    returns_analysis = strat.analyzers.returns.get_analysis()
    total_return = returns_analysis.get('rtot', 0)
    trades_analysis = strat.analyzers.trades.get_analysis()
    num_trades = len(trades_analysis.get('total', {})) if 'total' in trades_analysis else 0
    
    final_value = cerebro.broker.getvalue()
    
    return {
        'sharpe': sharpe,
        'max_drawdown': max_dd_pct,
        'return': total_return * 100,
        'num_trades': num_trades,
        'final_value': final_value,
        'total_return_pct': ((final_value - DEFAULT_STARTING_CASH) / DEFAULT_STARTING_CASH) * 100,
    }


def run_walk_forward_analysis(data_df):
    """
    Execute full walk-forward analysis.
    
    Args:
        data_df (pd.DataFrame): Full historical OHLCV data
    
    Returns:
        list: List of fold results
        dict: Aggregated WFA metrics
    """
    logger.info("Starting Walk-Forward Analysis")
    
    all_fold_results = []
    
    for fold_num, is_data, oos_data in get_wfa_folds(data_df):
        logger.info(f"\n--- Processing Fold {fold_num} ---")
        
        # In-sample optimization
        best_params, opt_results = optimize_in_sample(is_data, PARAM_GRID)
        
        # Get IS metrics (best result from optimization)
        best_is_result = max(
            [r for r in opt_results if not np.isnan(r.get('sharpe', -np.inf))],
            key=lambda x: x.get('sharpe', -np.inf),
            default={'sharpe': np.nan, 'return': np.nan}
        )
        
        # Out-of-sample testing
        oos_result = run_oos_backtest(oos_data, best_params)
        
        # Skip fold if too few trades
        if oos_result['num_trades'] < MIN_TRADES_PER_FOLD:
            logger.warning(f"Fold {fold_num} skipped: only {oos_result['num_trades']} trades")
            continue
        
        # Store results
        fold_result = {
            'fold': fold_num,
            'is_start': is_data.index[0].date(),
            'is_end': is_data.index[-1].date(),
            'oos_start': oos_data.index[0].date(),
            'oos_end': oos_data.index[-1].date(),
            'params': best_params,
            'is_sharpe': best_is_result.get('sharpe', np.nan),
            'is_return': best_is_result.get('return', np.nan),
            'oos_sharpe': oos_result['sharpe'],
            'oos_return': oos_result['return'],
            'oos_max_dd': oos_result['max_drawdown'],
            'oos_num_trades': oos_result['num_trades'],
            'oos_profitable': oos_result['return'] > 0,
        }
        
        all_fold_results.append(fold_result)
        logger.info(f"Fold {fold_num} complete: IS Sharpe={fold_result['is_sharpe']:.4f}, "
                   f"OOS Sharpe={fold_result['oos_sharpe']:.4f}, OOS Return={fold_result['oos_return']:.2f}%")
    
    # Calculate WFA metrics
    wfa_metrics = calculate_wfa_metrics(all_fold_results)
    
    return all_fold_results, wfa_metrics


def calculate_wfa_metrics(fold_results):
    """
    Calculate aggregate WFA metrics from fold results.
    
    Args:
        fold_results (list): Results from all WFA folds
    
    Returns:
        dict: Aggregated WFA metrics
    """
    if not fold_results:
        logger.warning("No valid fold results for WFA metrics")
        return {
            'num_folds': 0,
            'mean_is_sharpe': np.nan,
            'mean_oos_sharpe': np.nan,
            'efficiency_ratio': np.nan,
            'oos_win_rate': 0,
            'mean_oos_return': 0,
        }
    
    is_sharpes = [r['is_sharpe'] for r in fold_results if not np.isnan(r['is_sharpe'])]
    oos_sharpes = [r['oos_sharpe'] for r in fold_results if not np.isnan(r['oos_sharpe'])]
    oos_returns = [r['oos_return'] for r in fold_results]
    oos_profitable = [r['oos_profitable'] for r in fold_results]
    
    mean_is_sharpe = np.mean(is_sharpes) if is_sharpes else np.nan
    mean_oos_sharpe = np.mean(oos_sharpes) if oos_sharpes else np.nan
    
    # WFA Efficiency Ratio
    if not np.isnan(mean_is_sharpe) and mean_is_sharpe != 0:
        efficiency_ratio = mean_oos_sharpe / mean_is_sharpe
    else:
        efficiency_ratio = np.nan
    
    # OOS Win Rate
    oos_win_rate = sum(oos_profitable) / len(oos_profitable) if oos_profitable else 0
    
    return {
        'num_folds': len(fold_results),
        'mean_is_sharpe': mean_is_sharpe,
        'mean_oos_sharpe': mean_oos_sharpe,
        'efficiency_ratio': efficiency_ratio,
        'oos_win_rate': oos_win_rate,
        'mean_oos_return': np.mean(oos_returns),
    }


def print_wfa_results(fold_results, wfa_metrics):
    """
    Print WFA results in formatted tables.
    
    Args:
        fold_results (list): Results from all WFA folds
        wfa_metrics (dict): Aggregated WFA metrics
    """
    print("\n" + "="*100)
    print("WALK-FORWARD ANALYSIS RESULTS")
    print("="*100)
    
    # Print fold table
    if fold_results:
        print("\nFold Results:")
        print("-"*100)
        print(f"{'Fold':<6} {'IS Sharpe':<12} {'OOS Sharpe':<12} {'OOS Return %':<15} {'OOS Max DD %':<15} {'Trades':<8} {'Profitable':<12}")
        print("-"*100)
        
        for result in fold_results:
            print(f"{result['fold']:<6} {result['is_sharpe']:<12.4f} {result['oos_sharpe']:<12.4f} "
                  f"{result['oos_return']:<15.2f} {result['oos_max_dd']:<15.2f} {result['oos_num_trades']:<8} "
                  f"{'Yes' if result['oos_profitable'] else 'No':<12}")
        
        print("-"*100)
    else:
        print("\nNo valid folds (all folds had < 5 trades - insufficient data for reliable analysis)")
    
    # Print aggregate metrics
    print("\nAggregate WFA Metrics:")
    print(f"Number of Folds: {wfa_metrics.get('num_folds', 0)}")
    
    is_sharpe = wfa_metrics.get('mean_is_sharpe', np.nan)
    oos_sharpe = wfa_metrics.get('mean_oos_sharpe', np.nan)
    eff_ratio = wfa_metrics.get('efficiency_ratio', np.nan)
    
    if not np.isnan(is_sharpe):
        print(f"Mean IS Sharpe: {is_sharpe:.4f}")
    else:
        print(f"Mean IS Sharpe: N/A")
    
    if not np.isnan(oos_sharpe):
        print(f"Mean OOS Sharpe: {oos_sharpe:.4f}")
    else:
        print(f"Mean OOS Sharpe: N/A")
    
    if not np.isnan(eff_ratio):
        print(f"WFA Efficiency Ratio: {eff_ratio:.4f} (target > 0.5)")
    else:
        print(f"WFA Efficiency Ratio: N/A")
    
    print(f"OOS Win Rate: {wfa_metrics.get('oos_win_rate', 0):.2%}")
    print(f"Mean OOS Return: {wfa_metrics.get('mean_oos_return', 0):.2f}%")
    print("="*100 + "\n")


def run_wfa_main(data_df):
    """
    Main entry point for WFA.
    
    Args:
        data_df (pd.DataFrame): Full historical OHLCV data
    
    Returns:
        tuple: (fold_results, wfa_metrics)
    """
    fold_results, wfa_metrics = run_walk_forward_analysis(data_df)
    print_wfa_results(fold_results, wfa_metrics)
    return fold_results, wfa_metrics


if __name__ == '__main__':
    pass
