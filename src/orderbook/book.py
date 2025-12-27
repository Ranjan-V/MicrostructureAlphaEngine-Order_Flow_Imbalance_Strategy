"""
OrderBook Manager - Maintains real-time order book state from exchange updates
"""
from typing import Dict, List, Tuple
from collections import OrderedDict
import pandas as pd
import time


class OrderBook:
    """
    Manages a live order book with bid/ask sides
    Handles both snapshot initialization and delta updates
    """
    
    def __init__(self, symbol: str, max_depth: int = 20):
        self.symbol = symbol
        self.max_depth = max_depth
        
        # OrderedDict maintains price-time priority
        # Key: price (float), Value: quantity (float)
        self.bids = OrderedDict()  # Sorted descending (highest first)
        self.asks = OrderedDict()  # Sorted ascending (lowest first)
        
        self.last_update_id = 0
        self.last_update_time = 0
        
    def process_snapshot(self, bids: List[List], asks: List[List], update_id: int = None):
        """
        Initialize order book from snapshot
        
        Args:
            bids: List of [price, quantity] pairs
            asks: List of [price, quantity] pairs
            update_id: Exchange update ID for sync
        """
        self.bids.clear()
        self.asks.clear()
        
        # Process bids (sorted descending by price)
        for price, qty in bids:
            price, qty = float(price), float(qty)
            if qty > 0:
                self.bids[price] = qty
        
        # Process asks (sorted ascending by price)
        for price, qty in asks:
            price, qty = float(price), float(qty)
            if qty > 0:
                self.asks[price] = qty
        
        # Sort to maintain price-time priority
        self.bids = OrderedDict(sorted(self.bids.items(), reverse=True))
        self.asks = OrderedDict(sorted(self.asks.items()))
        
        # Trim to max depth
        self._trim_depth()
        
        if update_id:
            self.last_update_id = update_id
        self.last_update_time = time.time()
        
    def process_update(self, bids: List[List], asks: List[List], update_id: int = None):
        """
        Apply delta updates to order book
        
        Args:
            bids: List of [price, quantity] updates
            asks: List of [price, quantity] updates
            update_id: Exchange update ID
        """
        # Update bids
        for price, qty in bids:
            price, qty = float(price), float(qty)
            if qty == 0:
                # Remove price level
                self.bids.pop(price, None)
            else:
                # Add or update price level
                self.bids[price] = qty
        
        # Update asks
        for price, qty in asks:
            price, qty = float(price), float(qty)
            if qty == 0:
                self.asks.pop(price, None)
            else:
                self.asks[price] = qty
        
        # Re-sort after updates
        self.bids = OrderedDict(sorted(self.bids.items(), reverse=True))
        self.asks = OrderedDict(sorted(self.asks.items()))
        
        # Trim to max depth
        self._trim_depth()
        
        if update_id:
            self.last_update_id = update_id
        self.last_update_time = time.time()
    
    def _trim_depth(self):
        """Keep only top N levels on each side"""
        if len(self.bids) > self.max_depth:
            self.bids = OrderedDict(list(self.bids.items())[:self.max_depth])
        if len(self.asks) > self.max_depth:
            self.asks = OrderedDict(list(self.asks.items())[:self.max_depth])
    
    def get_top_levels(self, n: int = 5) -> Tuple[List, List]:
        """
        Get top N bid/ask levels
        
        Returns:
            (bids, asks) where each is [(price, qty), ...]
        """
        bids = list(self.bids.items())[:n]
        asks = list(self.asks.items())[:n]
        return bids, asks
    
    def get_mid_price(self) -> float:
        """Calculate mid price between best bid and ask"""
        if not self.bids or not self.asks:
            return 0.0
        best_bid = next(iter(self.bids))
        best_ask = next(iter(self.asks))
        return (best_bid + best_ask) / 2
    
    def get_spread(self) -> Tuple[float, float]:
        """
        Get bid-ask spread
        
        Returns:
            (absolute_spread, percentage_spread)
        """
        if not self.bids or not self.asks:
            return 0.0, 0.0
        
        best_bid = next(iter(self.bids))
        best_ask = next(iter(self.asks))
        
        spread = best_ask - best_bid
        spread_pct = spread / self.get_mid_price() if self.get_mid_price() > 0 else 0
        
        return spread, spread_pct
    
    def get_book_imbalance(self, levels: int = 5) -> float:
        """
        Calculate order book imbalance
        
        Imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
        Range: [-1, 1] where +1 = all bids, -1 = all asks
        """
        bids, asks = self.get_top_levels(levels)
        
        bid_volume = sum(qty for _, qty in bids)
        ask_volume = sum(qty for _, qty in asks)
        
        total = bid_volume + ask_volume
        if total == 0:
            return 0.0
        
        return (bid_volume - ask_volume) / total
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert current book state to DataFrame for analysis
        
        Returns:
            DataFrame with columns: side, price, quantity, level
        """
        rows = []
        
        # Bids
        for level, (price, qty) in enumerate(self.bids.items()):
            rows.append({
                'side': 'bid',
                'price': price,
                'quantity': qty,
                'level': level
            })
        
        # Asks
        for level, (price, qty) in enumerate(self.asks.items()):
            rows.append({
                'side': 'ask',
                'price': price,
                'quantity': qty,
                'level': level
            })
        
        return pd.DataFrame(rows)
    
    def get_snapshot_dict(self) -> Dict:
        """
        Get current book state as dictionary for logging/storage
        """
        return {
            'timestamp': self.last_update_time,
            'symbol': self.symbol,
            'mid_price': self.get_mid_price(),
            'spread': self.get_spread()[0],
            'spread_pct': self.get_spread()[1],
            'book_imbalance': self.get_book_imbalance(),
            'bids': list(self.bids.items())[:10],
            'asks': list(self.asks.items())[:10],
            'update_id': self.last_update_id
        }
    
    def is_valid(self) -> bool:
        """Check if order book state is valid"""
        if not self.bids or not self.asks:
            return False
        
        best_bid = next(iter(self.bids))
        best_ask = next(iter(self.asks))
        
        # Best bid should be less than best ask
        return best_bid < best_ask
    
    def __repr__(self):
        return (f"OrderBook(symbol={self.symbol}, "
                f"mid={self.get_mid_price():.2f}, "
                f"spread={self.get_spread()[1]*100:.4f}%, "
                f"levels={len(self.bids)}/{len(self.asks)})")