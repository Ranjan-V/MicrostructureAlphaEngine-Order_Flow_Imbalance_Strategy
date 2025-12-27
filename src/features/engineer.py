"""
Feature Engineering Pipeline
Transforms raw order book data into ML-ready features
"""
import pandas as pd
import numpy as np
import glob
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.features.ofi import OFICalculator, calculate_target_returns


class FeatureEngineer:
    """
    End-to-end feature engineering pipeline
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.df = None
        self.features = None
        self.targets = None
        
    def load_data(self, nrows: int = None):
        """
        Load all CSV files from data directory
        
        Args:
            nrows: Limit number of rows (for testing). None = load all
        """
        print("\n" + "="*70)
        print("LOADING DATA")
        print("="*70 + "\n")
        
        files = sorted(glob.glob(str(self.data_dir / "BTCUSDT*.csv")))
        
        if not files:
            raise FileNotFoundError(f"No data files found in {self.data_dir}")
        
        print(f"Found {len(files)} file(s)")
        
        dfs = []
        total_rows = 0
        
        for filepath in files:
            filename = Path(filepath).name
            
            if nrows and total_rows >= nrows:
                break
            
            rows_to_read = nrows - total_rows if nrows else None
            df = pd.read_csv(filepath, nrows=rows_to_read)
            
            dfs.append(df)
            total_rows += len(df)
            
            print(f"  ✓ {filename}: {len(df):,} rows")
        
        self.df = pd.concat(dfs, ignore_index=True)
        
        # Sort by timestamp
        self.df = self.df.sort_values('unix_ms').reset_index(drop=True)
        
        print(f"\n✓ Loaded {len(self.df):,} total rows")
        print(f"  Time range: {self.df['timestamp'].min()} → {self.df['timestamp'].max()}")
        print("="*70 + "\n")
        
        return self.df
    
    def engineer_features(self, prediction_horizon: int = 50):
        """
        Generate all features from raw order book data
        
        Args:
            prediction_horizon: How many snapshots ahead to predict (50 = ~5 seconds)
        """
        if self.df is None:
            raise ValueError("Must load data first! Call load_data()")
        
        print("="*70)
        print("FEATURE ENGINEERING")
        print("="*70 + "\n")
        
        # 1. Calculate OFI features
        print("Step 1: Calculating OFI features...\n")
        ofi_calc = OFICalculator(self.df)
        ofi_features = ofi_calc.calculate_all_ofi_features()
        
        # 2. Calculate book pressure features
        print("\nStep 2: Calculating book features...\n")
        book_features = ofi_calc.calculate_book_pressure_features()
        
        # 3. Add time-based features
        print("\nStep 3: Adding time features...")
        time_features = self._create_time_features()
        print(f"✓ Calculated {len(time_features.columns)} time features")
        
        # 4. Add price momentum features
        print("\nStep 4: Adding price momentum features...")
        price_features = self._create_price_features()
        print(f"✓ Calculated {len(price_features.columns)} price features")
        
        # 5. Combine all features
        print("\nStep 5: Combining features...")
        self.features = pd.concat([
            self.df[['timestamp', 'unix_ms', 'symbol', 'mid_price']],
            ofi_features,
            book_features,
            time_features,
            price_features
        ], axis=1)
        
        print(f"✓ Total features: {len(self.features.columns)}")
        
        # 6. Calculate target variables
        print(f"\nStep 6: Calculating targets (horizon={prediction_horizon})...")
        self.targets = calculate_target_returns(
            self.df, 
            horizons=[prediction_horizon]
        )
        
        print("\n" + "="*70)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*70)
        print(f"Feature columns: {len(self.features.columns)}")
        print(f"Target columns: {len(self.targets.columns)}")
        print(f"Total rows: {len(self.features):,}")
        print("="*70 + "\n")
        
        return self.features, self.targets
    
    def _create_time_features(self) -> pd.DataFrame:
        """Create time-based features"""
        features = pd.DataFrame(index=self.df.index)
        
        # Convert to datetime
        dt = pd.to_datetime(self.df['timestamp'])
        
        # Hour of day (0-23)
        features['hour'] = dt.dt.hour
        
        # Minute of hour (0-59)
        features['minute'] = dt.dt.minute
        
        # Time of day categories
        features['is_morning'] = ((dt.dt.hour >= 6) & (dt.dt.hour < 12)).astype(int)
        features['is_afternoon'] = ((dt.dt.hour >= 12) & (dt.dt.hour < 18)).astype(int)
        features['is_evening'] = ((dt.dt.hour >= 18) & (dt.dt.hour < 24)).astype(int)
        features['is_night'] = ((dt.dt.hour >= 0) & (dt.dt.hour < 6)).astype(int)
        
        return features
    
    def _create_price_features(self) -> pd.DataFrame:
        """Create price momentum and volatility features"""
        features = pd.DataFrame(index=self.df.index)
        
        price = self.df['mid_price']
        
        # Returns at different horizons (past returns as features)
        features['past_return_10'] = price.pct_change(10).fillna(0)
        features['past_return_50'] = price.pct_change(50).fillna(0)
        features['past_return_100'] = price.pct_change(100).fillna(0)
        
        # Rolling volatility
        features['volatility_10'] = price.pct_change().rolling(10).std().fillna(0)
        features['volatility_50'] = price.pct_change().rolling(50).std().fillna(0)
        
        # Price momentum (relative to recent high/low)
        features['price_vs_high_50'] = (price - price.rolling(50).max()) / price
        features['price_vs_low_50'] = (price - price.rolling(50).min()) / price
        
        return features
    
    def create_training_dataset(self, test_size: float = 0.2, remove_outliers: bool = True):
        """
        Create train/test split and clean data
        
        Args:
            test_size: Fraction of data for testing
            remove_outliers: Remove extreme values
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        if self.features is None or self.targets is None:
            raise ValueError("Must engineer features first!")
        
        print("\n" + "="*70)
        print("CREATING TRAINING DATASET")
        print("="*70 + "\n")
        
        # Combine features and targets
        df_full = pd.concat([self.features, self.targets], axis=1)
        
        # Remove rows with NaN targets (last N rows)
        print("Removing rows with NaN targets...")
        before = len(df_full)
        df_full = df_full.dropna(subset=self.targets.columns)
        removed = before - len(df_full)
        print(f"  Removed {removed:,} rows ({removed/before*100:.2f}%)")
        
        # Remove outliers if requested
        if remove_outliers:
            print("\nRemoving outliers...")
            before = len(df_full)
            
            # Remove extreme returns (> 5%)
            for col in self.targets.columns:
                if col.startswith('return_'):
                    df_full = df_full[df_full[col].abs() < 0.05]
            
            removed = before - len(df_full)
            print(f"  Removed {removed:,} outliers ({removed/before*100:.2f}%)")
        
        # Split features and targets
        feature_cols = [c for c in df_full.columns if c not in self.targets.columns 
                       and c not in ['timestamp', 'symbol']]
        target_cols = [c for c in self.targets.columns if c.startswith('return_')]
        
        X = df_full[feature_cols]
        y = df_full[target_cols[0]]  # Use first return column
        
        # Time-based train/test split (NO SHUFFLING - prevents lookahead)
        split_idx = int(len(df_full) * (1 - test_size))
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        print("\n" + "="*70)
        print("DATASET SUMMARY")
        print("="*70)
        print(f"Total samples: {len(X):,}")
        print(f"Training samples: {len(X_train):,} ({len(X_train)/len(X)*100:.1f}%)")
        print(f"Testing samples: {len(X_test):,} ({len(X_test)/len(X)*100:.1f}%)")
        print(f"Features: {len(feature_cols)}")
        print(f"Target: {target_cols[0]}")
        print("="*70 + "\n")
        
        return X_train, X_test, y_train, y_test, feature_cols
    
    def save_features(self, output_dir: str = "data/processed"):
        """Save engineered features to disk"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Combine and save
        df_full = pd.concat([self.features, self.targets], axis=1)
        
        output_file = output_path / "features_engineered.csv"
        df_full.to_csv(output_file, index=False)
        
        print(f"✓ Saved features to: {output_file}")
        print(f"  Size: {output_file.stat().st_size / (1024**2):.2f} MB")
        
        return output_file


def quick_pipeline(nrows: int = None, prediction_horizon: int = 50):
    """
    Quick end-to-end pipeline for testing
    
    Args:
        nrows: Number of rows to process (None = all)
        prediction_horizon: Forward-looking period
    """
    # Initialize
    fe = FeatureEngineer(data_dir="data/raw")
    
    # Load data
    fe.load_data(nrows=nrows)
    
    # Engineer features
    features, targets = fe.engineer_features(prediction_horizon=prediction_horizon)
    
    # Create train/test split
    X_train, X_test, y_train, y_test, feature_cols = fe.create_training_dataset(
        test_size=0.2,
        remove_outliers=True
    )
    
    # Save
    fe.save_features()
    
    print("\n✅ Pipeline complete!")
    print(f"   Use X_train, y_train to train your model")
    print(f"   Features saved to: data/processed/features_engineered.csv\n")
    
    return X_train, X_test, y_train, y_test, feature_cols


if __name__ == "__main__":
    # Run pipeline on first 50k rows for testing
    print("Running feature engineering pipeline on sample data...\n")
    
    X_train, X_test, y_train, y_test, features = quick_pipeline(
        nrows=50000,
        prediction_horizon=50  # 50 snapshots = ~5 seconds
    )
    
    print("="*70)
    print("QUICK STATISTICS")
    print("="*70)
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train mean: {y_train.mean():.6f}")
    print(f"y_train std: {y_train.std():.6f}")
    print("="*70)