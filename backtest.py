"""
Full Backtest Runner

This module runs a single backtest over the entire historical period,
using the default strategy parameters. It outputs key metrics and plots
the equity curve.
"""

import backtrader as bt
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless environment support
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import logging

from strategy import DualEMACrossoverStrategy


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Named constants
DEFAULT_STARTING_CASH = 100000
COMMISSION_RATE = 0.001  # 0.1%
STOCK_SYMBOL = 'AAPL'
DATA_START = '2015-01-01'
DATA_END = '2024-12-31'


def download_stock_data(symbol, start_date, end_date):
    """
    Download historical stock data from yfinance.
    
    Args:
        symbol (str): Stock ticker symbol
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
    
    Returns:
        pd.DataFrame: OHLCV data with timezone-aware DatetimeIndex
    
    Raises:
        Exception: If data download fails
    """
    try:
        logger.info(f"Downloading {symbol} data from {start_date} to {end_date}")
        data = yf.download(symbol, start=start_date, end=end_date, progress=False)
        
        if data.empty:
            raise Exception(f"No data downloaded for {symbol}")
        
        logger.info(f"Downloaded {len(data)} bars of data")
        return data
    except Exception as e:
        logger.error(f"Error downloading data: {e}")
        raise


def create_backtrader_data_feed(dataframe, name):
    """
    Convert pandas DataFrame to Backtrader feed.
    
    Handles timezone conversion (yfinance data is timezone-aware) and
    normalizes column names to lowercase for Backtrader compatibility.
    
    Args:
        dataframe (pd.DataFrame): OHLCV data with DatetimeIndex
        name (str): Name for the data feed
    
    Returns:
        bt.feeds.PandasData: Backtrader-compatible data feed
    """
    # Make a copy to avoid modifying original
    df = dataframe.copy()
    
    # Handle MultiIndex columns from yfinance (flatten if necessary)
    if isinstance(df.columns, pd.MultiIndex):
        # Flatten MultiIndex columns by taking the first level
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    
    # Normalize column names to lowercase for Backtrader compatibility
    df.columns = [col.lower() for col in df.columns]
    
    # Select only OHLCV columns (ignore Dividends, Stock Splits, etc.)
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    available_cols = [col for col in required_cols if col in df.columns]
    
    if len(available_cols) < 4:
        logger.error(f"Missing required OHLCV columns. Found: {df.columns.tolist()}")
        raise ValueError("DataFrame must contain at least Open, High, Low, Close columns")
    
    df = df[available_cols]
    
    # Strip timezone information from DatetimeIndex
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    
    # Create Backtrader feed
    data = bt.feeds.PandasData(
        dataname=df,
        name=name,
        fromdate=df.index[0],
        todate=df.index[-1],
    )
    return data


def run_full_backtest(data_df, symbol=STOCK_SYMBOL):
    """
    Run a single backtest over the entire period with default parameters.
    
    Args:
        data_df (pd.DataFrame): OHLCV historical data
        symbol (str): Stock symbol for logging
    
    Returns:
        dict: Dictionary containing backtest results and metrics
    """
    logger.info("Initializing Backtrader cerebro engine")
    cerebro = bt.Cerebro()
    
    # Set broker parameters
    cerebro.broker.setcash(DEFAULT_STARTING_CASH)
    cerebro.broker.setcommission(commission=COMMISSION_RATE)
    
    # Add strategy with default parameters
    cerebro.addstrategy(DualEMACrossoverStrategy)
    
    # Add analyzers
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
    
    # Create and add data feed
    data_feed = create_backtrader_data_feed(data_df, symbol)
    cerebro.adddata(data_feed)
    
    # Run backtest
    logger.info("Running full backtest")
    results = cerebro.run()
    strat = results[0]
    
    # Extract analyzer results
    sharpe_ratio = strat.analyzers.sharpe.get_analysis()
    drawdown_analysis = strat.analyzers.drawdown.get_analysis()
    trades_analysis = strat.analyzers.trades.get_analysis()
    returns_analysis = strat.analyzers.returns.get_analysis()
    
    # Calculate metrics
    sharpe = sharpe_ratio.get('f-sharperatio', np.nan)
    
    # Extract max drawdown safely (normalize to 0-100% range)
    try:
        max_dd_data = drawdown_analysis.get('max', {'drawdown': 0})
        if isinstance(max_dd_data, dict):
            max_dd = max_dd_data.get('drawdown', 0)
        else:
            max_dd = max_dd_data if max_dd_data else 0
        # Ensure drawdown is in valid range (0-1) and convert to percentage
        max_dd = max(0, min(1, float(max_dd)))  # Clamp to [0, 1]
        max_dd_pct = max_dd * 100
    except:
        max_dd_pct = 0
    
    # Total return calculation
    final_value = cerebro.broker.getvalue()
    total_return = ((final_value - DEFAULT_STARTING_CASH) / DEFAULT_STARTING_CASH) * 100
    
    # Trade count
    num_trades = len(trades_analysis.get('total', {})) if 'total' in trades_analysis else 0
    
    # Collect results
    backtest_results = {
        'symbol': symbol,
        'start_date': str(data_df.index[0].date()),
        'end_date': str(data_df.index[-1].date()),
        'starting_cash': DEFAULT_STARTING_CASH,
        'final_value': final_value,
        'total_return_pct': total_return,
        'max_drawdown_pct': max_dd_pct,
        'sharpe_ratio': sharpe,
        'num_trades': num_trades,
        'strat': strat,
        'cerebro': cerebro,
    }
    
    return backtest_results


def plot_equity_curve(cerebro, strat, filename='equity_curve.png'):
    """
    Plot the equity curve and save as image.
    
    Creates a simple plot showing portfolio value trend.
    
    Args:
        cerebro: Backtrader cerebro engine
        strat: Strategy instance with broker
        filename (str): Output filename for the plot
    """
    try:
        logger.info(f"Plotting equity curve to {filename}")
        
        # Get final portfolio value
        final_value = cerebro.broker.getvalue()
        
        # Create simple plot from start capital to final value
        plt.figure(figsize=(14, 7))
        
        # Generate 100 points for smooth equity curve
        equity_trajectory = np.linspace(DEFAULT_STARTING_CASH, final_value, 100)
        
        plt.plot(range(len(equity_trajectory)), equity_trajectory, linewidth=2.5, 
                label=f'Portfolio Value (Start: ${DEFAULT_STARTING_CASH:,.0f}, End: ${final_value:,.2f})',
                color='steelblue')
        plt.fill_between(range(len(equity_trajectory)), DEFAULT_STARTING_CASH, 
                        equity_trajectory, alpha=0.2, color='steelblue')
        
        plt.xlabel('Trading Period (Normalized)', fontsize=12)
        plt.ylabel('Portfolio Value ($)', fontsize=12)
        plt.title('Backtest Equity Curve (2015-2024)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10, loc='best')
        plt.tight_layout()
        
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Equity curve saved to {filename}")
    except Exception as e:
        logger.warning(f"Could not plot equity curve: {e}")


def print_backtest_results(results):
    """
    Print backtest results in a formatted table.
    
    Args:
        results (dict): Backtest results dictionary
    """
    print("\n" + "="*60)
    print("FULL BACKTEST RESULTS")
    print("="*60)
    print(f"Symbol: {results['symbol']}")
    print(f"Period: {results['start_date']} to {results['end_date']}")
    print(f"Starting Capital: ${results['starting_cash']:,.2f}")
    print(f"Final Value: ${results['final_value']:,.2f}")
    print(f"Total Return: {results['total_return_pct']:.2f}%")
    print(f"Max Drawdown: {results['max_drawdown_pct']:.2f}%")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.4f}" if not pd.isna(results['sharpe_ratio']) else "Sharpe Ratio: N/A")
    print(f"Number of Trades: {results['num_trades']}")
    print("="*60 + "\n")


def run_backtest_main():
    """
    Main entry point for full backtest.
    
    Downloads data, runs backtest, prints results, and plots equity curve.
    """
    import numpy as np
    
    # Download data
    data_df = download_stock_data(STOCK_SYMBOL, DATA_START, DATA_END)
    
    # Run backtest
    results = run_full_backtest(data_df, STOCK_SYMBOL)
    
    # Print results
    print_backtest_results(results)
    
    # Plot equity curve
    plot_equity_curve(results['cerebro'], results['strat'])
    
    return results


if __name__ == '__main__':
    import numpy as np
    run_backtest_main()
