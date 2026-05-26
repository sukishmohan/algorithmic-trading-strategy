"""
Robustness Score Calculator

Computes a composite Robustness Score (0–100) using 4 components:
1. WFA Efficiency (0–25): Mean OOS Sharpe / Mean IS Sharpe
2. OOS Consistency (0–25): % of profitable OOS folds
3. Parameter Stability (0–25): Stability of parameters across nearby variants
4. Drawdown Control (0–25): Control of maximum drawdown
"""

import backtrader as bt
import pandas as pd
import numpy as np
import logging
from itertools import product

from backtest import create_backtrader_data_feed, DEFAULT_STARTING_CASH, COMMISSION_RATE, STOCK_SYMBOL
from strategy import DualEMACrossoverStrategy


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Robustness score constants
MAX_DD_TARGET = 10  # 10% drawdown considered acceptable
DD_PENALTY_MULTIPLIER = 1.25  # Penalty per % above target
EFFICIENCY_TARGET = 0.7  # WFA efficiency ratio target


def calculate_efficiency_score(wfa_metrics):
    """
    Calculate WFA Efficiency component score (0–25 points).
    
    Score = min(25, WFA_efficiency_ratio * 25 / 0.7)
    - Efficiency ratio of 0.7 or above = full 25 points
    - Lower ratios score proportionally lower
    
    Args:
        wfa_metrics (dict): WFA metrics including efficiency_ratio
    
    Returns:
        float: Score 0–25
    """
    efficiency_ratio = wfa_metrics.get('efficiency_ratio', 0)
    
    if np.isnan(efficiency_ratio) or efficiency_ratio <= 0:
        return 0
    
    # Score scales with efficiency ratio, capped at EFFICIENCY_TARGET
    score = (efficiency_ratio / EFFICIENCY_TARGET) * 25
    score = min(25, score)
    
    logger.info(f"WFA Efficiency Score: {score:.2f}/25 (ratio: {efficiency_ratio:.4f})")
    return score


def calculate_consistency_score(fold_results):
    """
    Calculate OOS Consistency component score (0–25 points).
    
    Score = (number of profitable OOS folds / total folds) * 25
    - All folds profitable = 25 pts
    - Half profitable = 12.5 pts
    
    Args:
        fold_results (list): Results from all WFA folds
    
    Returns:
        float: Score 0–25
    """
    if not fold_results:
        return 0
    
    profitable_count = sum(1 for r in fold_results if r.get('oos_profitable', False))
    total_folds = len(fold_results)
    
    score = (profitable_count / total_folds) * 25
    
    logger.info(f"OOS Consistency Score: {score:.2f}/25 ({profitable_count}/{total_folds} profitable)")
    return score


def calculate_stability_score(fold_results, oos_data_dict):
    """
    Calculate Parameter Stability component score (0–25 points).
    
    For each fold, test 8 nearby parameter variants (±1 step on each parameter).
    Measure % of variants that produce positive OOS returns.
    Score = avg_stability_pct * 25
    
    Args:
        fold_results (list): Results from all WFA folds
        oos_data_dict (dict): Dict mapping fold number to OOS data
    
    Returns:
        float: Score 0–25
    """
    logger.info("Calculating Parameter Stability Score")
    
    stability_scores = []
    
    for fold_result in fold_results:
        fold_num = fold_result['fold']
        best_params = fold_result['params']
        oos_data = oos_data_dict.get(fold_num)
        
        if oos_data is None:
            continue
        
        # Generate nearby parameter variants (±1 step in parameter space)
        variants = _generate_parameter_variants(best_params)
        
        # Test each variant on OOS data
        profitable_variants = 0
        total_variants = 0
        
        for variant_params in variants:
            try:
                oos_return = _test_oos_variant(oos_data, variant_params)
                total_variants += 1
                if oos_return > 0:
                    profitable_variants += 1
            except Exception as e:
                logger.debug(f"Error testing variant: {e}")
                continue
        
        # Calculate stability for this fold
        if total_variants > 0:
            fold_stability = profitable_variants / total_variants
            stability_scores.append(fold_stability)
    
    # Average stability across all folds
    if stability_scores:
        avg_stability = np.mean(stability_scores)
        score = avg_stability * 25
    else:
        logger.warning("No stability scores calculated")
        score = 0
    
    logger.info(f"Parameter Stability Score: {score:.2f}/25 (avg stability: {avg_stability:.2%})")
    return score


def calculate_drawdown_score(fold_results):
    """
    Calculate Drawdown Control component score (0–25 points).
    
    Score = max(0, 25 - (max_drawdown_pct - 10) * 1.25)
    - Max drawdown ≤ 10% = 25 pts
    - Max drawdown = 30% = 0 pts
    - Penalizes each % above 10% by 1.25 points
    
    Args:
        fold_results (list): Results from all WFA folds
    
    Returns:
        float: Score 0–25
    """
    if not fold_results:
        return 0
    
    # Use maximum drawdown from all folds
    max_dds = [r.get('oos_max_dd', 0) for r in fold_results]
    worst_dd = max(max_dds) if max_dds else 0
    
    # Calculate score
    dd_excess = worst_dd - MAX_DD_TARGET
    score = max(0, 25 - (dd_excess * DD_PENALTY_MULTIPLIER))
    
    logger.info(f"Drawdown Control Score: {score:.2f}/25 (max DD: {worst_dd:.2f}%)")
    return score


def _generate_parameter_variants(base_params):
    """
    Generate parameter variants by adjusting each param ±1 step.
    
    Creates 8 variants (2^3 for 3 parameters that can change):
    - fast_ema: ±1
    - slow_ema: ±1
    - rsi_low: ±1
    
    Args:
        base_params (dict): Base parameters
    
    Returns:
        list: List of parameter dicts for variants
    """
    variants = []
    
    # Define parameter step sizes
    param_steps = {
        'ma_period': 5,
    }
    
    # Possible adjustments for each param
    adjustments_ma_period = [max(10, base_params['ma_period'] - param_steps['ma_period']),
                              base_params['ma_period'] + param_steps['ma_period']]
    
    # Generate variants
    for ma_period in adjustments_ma_period:
        if ma_period > 0:
            variant = {
                'ma_period': int(ma_period),
            }
            variants.append(variant)
    
    return variants


def _test_oos_variant(oos_data, variant_params):
    """
    Test a parameter variant on OOS data and return total return.
    
    Args:
        oos_data (pd.DataFrame): Out-of-sample data
        variant_params (dict): Parameters to test
    
    Returns:
        float: Total return percentage
    """
    try:
        cerebro = bt.Cerebro()
        cerebro.broker.setcash(DEFAULT_STARTING_CASH)
        cerebro.broker.setcommission(commission=COMMISSION_RATE)
        
        # Add strategy with variant parameters
        cerebro.addstrategy(
            DualEMACrossoverStrategy,
            ma_period=variant_params['ma_period'],
        )
        
        # Add analyzer for returns
        cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
        
        # Add data feed
        data_feed = create_backtrader_data_feed(oos_data, STOCK_SYMBOL)
        cerebro.adddata(data_feed)
        
        # Run backtest
        results = cerebro.run()
        strat = results[0]
        
        # Extract return
        returns_analysis = strat.analyzers.returns.get_analysis()
        total_return = returns_analysis.get('rtot', 0) * 100
        
        return total_return
    except Exception as e:
        logger.debug(f"Error in variant test: {e}")
        return 0


def calculate_robustness_score(fold_results, wfa_metrics, oos_data_dict):
    """
    Calculate composite Robustness Score (0–100).
    
    Combines 4 components, each worth 0–25 points.
    
    Args:
        fold_results (list): Results from all WFA folds
        wfa_metrics (dict): Aggregated WFA metrics
        oos_data_dict (dict): Dict mapping fold numbers to OOS data
    
    Returns:
        dict: Component scores and total robustness score
    """
    logger.info("\n" + "="*60)
    logger.info("CALCULATING ROBUSTNESS SCORE")
    logger.info("="*60)
    
    # Handle empty fold results
    if not fold_results:
        logger.warning("No valid folds for robustness scoring")
        return {
            'efficiency_score': 0,
            'consistency_score': 0,
            'stability_score': 0,
            'drawdown_score': 0,
            'total_score': 0,
        }
    
    # Calculate each component
    efficiency_score = calculate_efficiency_score(wfa_metrics)
    consistency_score = calculate_consistency_score(fold_results)
    stability_score = calculate_stability_score(fold_results, oos_data_dict)
    drawdown_score = calculate_drawdown_score(fold_results)
    
    # Total robustness score
    total_score = efficiency_score + consistency_score + stability_score + drawdown_score
    
    robustness = {
        'efficiency_score': efficiency_score,
        'consistency_score': consistency_score,
        'stability_score': stability_score,
        'drawdown_score': drawdown_score,
        'total_score': total_score,
    }
    
    return robustness


def print_robustness_results(robustness):
    """
    Print robustness score components and total in formatted table.
    
    Args:
        robustness (dict): Component and total scores
    """
    print("\n" + "="*60)
    print("ROBUSTNESS SCORE BREAKDOWN")
    print("="*60)
    print(f"{'Component':<30} {'Score':<15} {'Max':<10}")
    print("-"*60)
    print(f"{'WFA Efficiency':<30} {robustness['efficiency_score']:<15.2f} {25:<10}")
    print(f"{'OOS Consistency':<30} {robustness['consistency_score']:<15.2f} {25:<10}")
    print(f"{'Parameter Stability':<30} {robustness['stability_score']:<15.2f} {25:<10}")
    print(f"{'Drawdown Control':<30} {robustness['drawdown_score']:<15.2f} {25:<10}")
    print("-"*60)
    print(f"{'TOTAL ROBUSTNESS SCORE':<30} {robustness['total_score']:<15.2f} {100:<10}")
    print("="*60)
    
    # Interpretation
    if robustness['total_score'] > 75:
        status = "[PASS] Score > 75"
    else:
        status = "[FAIL] Score <= 75"
    
    print(f"\nStatus: {status}\n")


if __name__ == '__main__':
    pass
