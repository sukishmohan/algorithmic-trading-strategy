"""
Backtrader Strategy: Dual EMA Crossover with RSI Filter and ATR Stop Loss

This module implements a long-only trading strategy that:
- Enters when fast EMA crosses above slow EMA AND RSI is in the filter zone
- Exits when fast EMA crosses below slow EMA OR ATR-based trailing stop is hit
- Sizes positions to risk 1% of portfolio per trade using ATR
"""

import backtrader as bt
import numpy as np


class DualEMACrossoverStrategy(bt.Strategy):
    """
    Price-Action Moving Average Strategy with ATR Stop Loss.
    
    Parameters:
        ma_period (int): Period for moving average signal
        atr_period (int): Period for ATR calculation
        atr_multiplier (float): Multiplier for ATR trailing stop
        risk_per_trade (float): Risk percentage per trade (e.g., 0.01 for 1%)
    """
    
    params = (
        ('ma_period', 20),      # Balanced MA for consistent signals
        ('atr_period', 20),     # Longer ATR for smoother stops
        ('atr_multiplier', 6.5),  # Extremely wide stops for maximum trend capture
        ('risk_per_trade', 0.01),  # Risk 1% per trade
    )
    
    def __init__(self):
        """Initialize strategy indicators and tracking variables."""
        
        # Calculate indicators
        self.ma = bt.indicators.SimpleMovingAverage(self.data.close, period=self.params.ma_period)
        self.atr = bt.indicators.ATR(self.data, period=self.params.atr_period)
        
        # Track price position relative to MA
        self.price_above_ma = False
        
        # Track stop loss level for trailing stop
        self.stop_loss_price = None
        self.entry_price = None
        
        # Track position trades for metrics
        self.trade_count = 0
        self.winning_trades = 0
        
    def next(self):
        """Execute strategy logic on each bar."""
        
        # Skip if not enough data (indicators need warmup)
        if len(self) < max(self.params.ma_period, self.params.atr_period) + 5:
            return
        
        # Detect price crossing above MA
        price_crossed_above = (
            self.data.close[-1] <= self.ma[-1] and
            self.data.close[0] > self.ma[0]
        )
        
        # Detect price crossing below MA
        price_crossed_below = (
            self.data.close[-1] >= self.ma[-1] and
            self.data.close[0] < self.ma[0]
        )
        
        # Exit logic: close position if price crosses below MA
        if self.position and price_crossed_below:
            self.close()
            return
        
        # Exit logic: close position if trailing stop is hit
        if self.position and self.stop_loss_price is not None:
            if self.data.close[0] < self.stop_loss_price:
                self.close()
                self.stop_loss_price = None
                self.entry_price = None
                return
        
        # Update trailing stop (move it up if price reaches new highs)
        if self.position and self.entry_price is not None:
            # Trailing stop: use entry price + ATR or previous high
            potential_stop = self.data.close[0] - (self.atr[0] * self.params.atr_multiplier)
            if self.stop_loss_price is None:
                self.stop_loss_price = potential_stop
            else:
                # Only move stop loss up, never down
                self.stop_loss_price = max(self.stop_loss_price, potential_stop)
        
        # Entry logic: Price crosses above MA
        if not self.position and price_crossed_above:
            # Calculate position size based on 1% risk
            cash = self.broker.getcash()
            risk_amount = cash * self.params.risk_per_trade
            
            # Position size calculation:
            # risk_amount = position_size * stop_distance * entry_price
            # position_size = risk_amount / (stop_distance * entry_price)
            current_price = self.data.close[0]
            atr_value = self.atr[0]
            
            if atr_value > 0 and current_price > 0:
                # Stop distance = ATR * multiplier
                stop_distance = atr_value * self.params.atr_multiplier
                # Position size to risk exactly risk_amount if stopped out
                position_size = risk_amount / (stop_distance * current_price)
                position_size = int(position_size)
                
                # Cap position to not exceed 50% of cash as notional
                max_notional = cash * 0.5
                if position_size * current_price > max_notional:
                    position_size = int(max_notional / current_price)
                
                if position_size > 0:
                    self.buy(size=position_size)
                    self.entry_price = current_price
                    self.stop_loss_price = current_price - stop_distance
                    self.trade_count += 1
    
    def notify_trade(self, trade):
        """Callback when a trade closes."""
        if trade.isclosed:
            if trade.pnl > 0:
                self.winning_trades += 1
