"""
Order Flow Imbalance (OFI) Calculator
The core microstructure feature that predicts short-term price movements

Theory: Net buying/selling pressure in the order book predicts future price changes
"""
import pandas as pd
import numpy as np
from typing import List, Tuple


class OFICalculator:
    """
    Calculate Order Flow Imbalance features from order book snapshots
    
    OFI measures the net change in volume at bid vs ask sides:
    OFI = Δ(bid_volume) - Δ(ask_volume)
    
    Positive OFI = More buying pressure → Price should rise
    Negative OFI = More selling pressure → Price should fall
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize with order book snapshot data
        
        Args:
            df: DataFrame with columns: bid_price_0, bid_qty_0, ask_price_0, ask_qty_0, etc.
        """
        self.df = df.copy()
        self.df = self.df.sort_values('unix_ms').reset_index(drop=True)
        
    def calculate_ofi(self, levels: List[int] = [0, 1, 2]) -> pd.Series:
        """
        Calculate OFI across specified order book levels
        
        Args:
            levels: Which price levels to include (e.g., [0,1,2] = top 3 levels)
        
        Returns:
            Series of OFI values
        """
        ofi = pd.Series(0.0, index=self.df.index)
        
        for level in levels:
            bid_qty_col = f'bid_qty_{level}'
            ask_qty_col = f'ask_qty_{level}'
            
            # Skip if columns don't exist
            if bid_qty_col not in self.df.columns or ask_qty_col not in self.df.columns:
                continue
            
            # Calculate delta (change from previous snapshot)
            bid_delta = self.df[bid_qty_col].diff().fillna(0)
            ask_delta = self.df[ask_qty_col].diff().fillna(0)
            
            # OFI = Change in bids - Change in asks
            ofi += bid_delta - ask_delta
        
        return ofi
    
    def calculate_ofi_imbalance(self, levels: List[int] = [0, 1, 2]) -> pd.Series:
        """
        Calculate normalized OFI (between -1 and 1)
        
        Returns:
            OFI / (|bid_volume| + |ask_volume|)
        """
        bid_volume = pd.Series(0.0, index=self.df.index)
        ask_volume = pd.Series(0.0, index=self.df.index)
        
        for level in levels:
            bid_qty_col = f'bid_qty_{level}'
            ask_qty_col = f'ask_qty_{level}'
            
            if bid_qty_col in self.df.columns and ask_qty_col in self.df.columns:
                bid_volume += self.df[bid_qty_col].abs()
                ask_volume += self.df[ask_qty_col].abs()
        
        total_volume = bid_volume + ask_volume
        
        # Calculate OFI
        ofi = self.calculate_ofi(levels)
        
        # Normalize (avoid division by zero)
        ofi_normalized = ofi / total_volume.replace(0, np.nan)
        ofi_normalized = ofi_normalized.fillna(0)
        
        return ofi_normalized
    
    def calculate_ofi_momentum(self, levels: List[int] = [0, 1, 2], window: int = 10) -> pd.Series:
        """
        Calculate OFI momentum (rate of change of OFI)
        
        Args:
            levels: Price levels to use
            window: Lookback window for momentum calculation
        
        Returns:
            OFI momentum (current OFI - past OFI)
        """
        ofi = self.calculate_ofi(levels)
        ofi_momentum = ofi - ofi.shift(window)
        return ofi_momentum.fillna(0)
    
    def calculate_ofi_acceleration(self, levels: List[int] = [0, 1, 2], window: int = 10) -> pd.Series:
        """
        Calculate OFI acceleration (second derivative)
        
        Returns:
            Rate of change of OFI momentum
        """
        ofi_mom = self.calculate_ofi_momentum(levels, window)
        ofi_accel = ofi_mom - ofi_mom.shift(window)
        return ofi_accel.fillna(0)
    
    def calculate_weighted_ofi(self, max_levels: int = 10) -> pd.Series:
        """
        Calculate volume-weighted OFI (closer levels get more weight)
        
        Weight = 1 / (level + 1)
        Level 0 gets weight 1.0, Level 1 gets 0.5, Level 2 gets 0.33, etc.
        """
        weighted_ofi = pd.Series(0.0, index=self.df.index)
        
        for level in range(max_levels):
            weight = 1.0 / (level + 1)
            ofi_level = self.calculate_ofi([level])
            weighted_ofi += weight * ofi_level
        
        return weighted_ofi
    
    def calculate_all_ofi_features(self) -> pd.DataFrame:
        """
        Calculate comprehensive set of OFI features
        
        Returns:
            DataFrame with all OFI-based features
        """
        features = pd.DataFrame(index=self.df.index)
        
        print("Calculating OFI features...")
        
        # Raw OFI at different depths
        print("  - OFI at different levels...")
        features['ofi_top1'] = self.calculate_ofi([0])
        features['ofi_top3'] = self.calculate_ofi([0, 1, 2])
        features['ofi_top5'] = self.calculate_ofi([0, 1, 2, 3, 4])
        features['ofi_top10'] = self.calculate_ofi(list(range(10)))
        
        # Normalized OFI (imbalance ratios)
        print("  - OFI imbalance ratios...")
        features['ofi_imb_top3'] = self.calculate_ofi_imbalance([0, 1, 2])
        features['ofi_imb_top5'] = self.calculate_ofi_imbalance([0, 1, 2, 3, 4])
        
        # OFI momentum (different windows)
        print("  - OFI momentum...")
        features['ofi_mom_10'] = self.calculate_ofi_momentum([0, 1, 2], window=10)
        features['ofi_mom_50'] = self.calculate_ofi_momentum([0, 1, 2], window=50)
        features['ofi_mom_100'] = self.calculate_ofi_momentum([0, 1, 2], window=100)
        
        # OFI acceleration
        print("  - OFI acceleration...")
        features['ofi_accel_10'] = self.calculate_ofi_acceleration([0, 1, 2], window=10)
        features['ofi_accel_50'] = self.calculate_ofi_acceleration([0, 1, 2], window=50)
        
        # Weighted OFI
        print("  - Weighted OFI...")
        features['ofi_weighted'] = self.calculate_weighted_ofi(max_levels=10)
        
        # Rolling statistics
        print("  - Rolling OFI statistics...")
        ofi_base = self.calculate_ofi([0, 1, 2])
        features['ofi_mean_10'] = ofi_base.rolling(10).mean().fillna(0)
        features['ofi_std_10'] = ofi_base.rolling(10).std().fillna(0)
        features['ofi_mean_50'] = ofi_base.rolling(50).mean().fillna(0)
        features['ofi_std_50'] = ofi_base.rolling(50).std().fillna(0)
        
        print(f"✓ Calculated {len(features.columns)} OFI features")
        
        return features
    
    def calculate_book_pressure_features(self) -> pd.DataFrame:
        """
        Additional order book pressure features
        """
        features = pd.DataFrame(index=self.df.index)
        
        print("Calculating book pressure features...")
        
        # Bid/Ask volume ratios
        bid_vol_top5 = sum([self.df[f'bid_qty_{i}'] for i in range(5)])
        ask_vol_top5 = sum([self.df[f'ask_qty_{i}'] for i in range(5)])
        
        features['volume_imbalance'] = (bid_vol_top5 - ask_vol_top5) / (bid_vol_top5 + ask_vol_top5 + 1e-9)
        
        # Bid/Ask depth (total volume)
        features['bid_depth'] = bid_vol_top5
        features['ask_depth'] = ask_vol_top5
        features['total_depth'] = bid_vol_top5 + ask_vol_top5
        
        # Microprice (volume-weighted mid)
        bid_price_0 = self.df['bid_price_0']
        ask_price_0 = self.df['ask_price_0']
        bid_qty_0 = self.df['bid_qty_0']
        ask_qty_0 = self.df['ask_qty_0']
        
        features['microprice'] = (
            (bid_price_0 * ask_qty_0 + ask_price_0 * bid_qty_0) / 
            (bid_qty_0 + ask_qty_0 + 1e-9)
        )
        
        # Spread features
        features['spread'] = self.df['spread']
        features['spread_pct'] = self.df['spread_pct']
        features['spread_bps'] = self.df['spread_pct'] * 10000  # Basis points
        
        print(f"✓ Calculated {len(features.columns)} book pressure features")
        
        return features


def calculate_target_returns(df: pd.DataFrame, horizons: List[int] = [10, 50, 100]) -> pd.DataFrame:
    """
    Calculate future returns at different time horizons
    
    Args:
        df: DataFrame with 'mid_price' column
        horizons: List of forward-looking periods (in snapshots)
    
    Returns:
        DataFrame with target return columns
    """
    targets = pd.DataFrame(index=df.index)
    
    print(f"\nCalculating target returns at {len(horizons)} horizons...")
    
    for horizon in horizons:
        # Forward return = (future_price - current_price) / current_price
        future_price = df['mid_price'].shift(-horizon)
        current_price = df['mid_price']
        
        returns = (future_price - current_price) / current_price
        targets[f'return_{horizon}'] = returns
        
        # Also create binary classification target (up/down)
        targets[f'direction_{horizon}'] = (returns > 0).astype(int)
    
    print(f"✓ Calculated returns for horizons: {horizons}")
    
    return targets


# Example usage
if __name__ == "__main__":
    # Load sample data
    print("Loading data...")
    df = pd.read_csv("data/raw/BTCUSDT_20251226_084315_part1.csv")
    print(f"Loaded {len(df):,} snapshots\n")
    
    # Calculate OFI features
    ofi_calc = OFICalculator(df.head(10000))  # Test on first 10k rows
    
    ofi_features = ofi_calc.calculate_all_ofi_features()
    book_features = ofi_calc.calculate_book_pressure_features()
    
    print(f"\nOFI Features shape: {ofi_features.shape}")
    print(f"Book Features shape: {book_features.shape}")
    
    # Calculate targets
    targets = calculate_target_returns(df.head(10000), horizons=[10, 50, 100])
    print(f"Targets shape: {targets.shape}")
    
    # Preview
    print("\nSample OFI features:")
    print(ofi_features.head())