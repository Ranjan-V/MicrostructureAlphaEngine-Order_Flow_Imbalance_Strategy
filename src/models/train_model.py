"""
ML Model Training - XGBoost for OFI-based return prediction
Learns when OFI signals work and when they don't
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))

try:
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import cross_val_score
except ImportError:
    print("❌ XGBoost not installed!")
    print("   Run: pip install xgboost")
    sys.exit(1)


class OFIModelTrainer:
    """
    Train ML models to predict returns using OFI features
    """
    
    def __init__(self, features_file: str = "data/processed/features_engineered.csv"):
        self.features_file = features_file
        self.df = None
        self.model = None
        self.feature_importance = None
        
    def load_data(self, test_size: float = 0.2):
        """Load and split data"""
        print("\n" + "="*70)
        print("LOADING DATA FOR ML TRAINING")
        print("="*70 + "\n")
        
        self.df = pd.read_csv(self.features_file)
        print(f"Loaded {len(self.df):,} rows")
        
        # Remove rows with NaN in return_50
        before = len(self.df)
        self.df = self.df.dropna(subset=['return_50'])
        removed = before - len(self.df)
        if removed > 0:
            print(f"Removed {removed:,} rows with NaN targets")
        
        # Time-based split (NO SHUFFLING!)
        split_idx = int(len(self.df) * (1 - test_size))
        
        self.df_train = self.df.iloc[:split_idx].copy()
        self.df_test = self.df.iloc[split_idx:].copy()
        
        print(f"\nTrain set: {len(self.df_train):,} rows")
        print(f"Test set:  {len(self.df_test):,} rows")
        print(f"Split ratio: {(1-test_size)*100:.0f}% / {test_size*100:.0f}%")
        
        # Check time ranges
        print(f"\nTrain period: {self.df_train['timestamp'].min()} → {self.df_train['timestamp'].max()}")
        print(f"Test period:  {self.df_test['timestamp'].min()} → {self.df_test['timestamp'].max()}")
        
        print("="*70 + "\n")
        
    def prepare_features(self, for_classification: bool = True):
        """
        Prepare X and y for training
        
        Args:
            for_classification: If True, predict direction (up/down)
                              If False, predict returns (regression)
        """
        # Feature columns (exclude metadata and target)
        exclude_cols = ['timestamp', 'symbol', 'unix_ms', 'return_50', 'direction_50', 'mid_price']
        feature_cols = [c for c in self.df_train.columns if c not in exclude_cols]
        
        print(f"Using {len(feature_cols)} features:")
        
        # Group by type
        ofi_feats = [f for f in feature_cols if 'ofi' in f]
        book_feats = [f for f in feature_cols if any(x in f for x in ['spread', 'volume', 'depth', 'microprice'])]
        price_feats = [f for f in feature_cols if 'return' in f or 'volatility' in f or 'price_vs' in f]
        time_feats = [f for f in feature_cols if any(x in f for x in ['hour', 'minute', 'is_'])]
        
        print(f"  OFI features: {len(ofi_feats)}")
        print(f"  Book features: {len(book_feats)}")
        print(f"  Price features: {len(price_feats)}")
        print(f"  Time features: {len(time_feats)}")
        print()
        
        # Prepare X
        X_train = self.df_train[feature_cols].values
        X_test = self.df_test[feature_cols].values
        
        # Prepare y
        if for_classification:
            # Binary: 1 if return > 0, else 0
            y_train = (self.df_train['return_50'] > 0).astype(int).values
            y_test = (self.df_test['return_50'] > 0).astype(int).values
            
            print("Target: CLASSIFICATION (up/down)")
            print(f"  Train positive class: {y_train.mean()*100:.1f}%")
            print(f"  Test positive class:  {y_test.mean()*100:.1f}%")
        else:
            # Regression: predict actual returns
            y_train = self.df_train['return_50'].values
            y_test = self.df_test['return_50'].values
            
            print("Target: REGRESSION (returns)")
            print(f"  Train mean return: {y_train.mean()*100:.4f}%")
            print(f"  Test mean return:  {y_test.mean()*100:.4f}%")
        
        print()
        
        return X_train, X_test, y_train, y_test, feature_cols
    
    def train_xgboost(
        self,
        X_train, y_train,
        X_test, y_test,
        for_classification: bool = True
    ):
        """
        Train XGBoost model
        """
        print("="*70)
        print("TRAINING XGBOOST MODEL")
        print("="*70 + "\n")
        
        if for_classification:
            print("Model type: XGBClassifier (predicting direction)")
            
            # Calculate class weights (handle imbalance)
            neg_count = (y_train == 0).sum()
            pos_count = (y_train == 1).sum()
            scale_pos_weight = neg_count / pos_count
            
            print(f"Class balance: {pos_count:,} positive / {neg_count:,} negative")
            print(f"Scale pos weight: {scale_pos_weight:.2f}\n")
            
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                eval_metric='logloss'
            )
        else:
            print("Model type: XGBRegressor (predicting returns)")
            
            model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                eval_metric='rmse'
            )
        
        # Train
        print("Training... (this may take 1-2 minutes)")
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        print("✓ Training complete!\n")
        
        self.model = model
        
        return model
    
    def evaluate_model(
        self,
        X_train, y_train,
        X_test, y_test,
        feature_cols,
        for_classification: bool = True
    ):
        """
        Evaluate model performance
        """
        print("="*70)
        print("MODEL EVALUATION")
        print("="*70 + "\n")
        
        # Predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        if for_classification:
            # Classification metrics
            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_test_pred)
            
            print("Accuracy:")
            print(f"  Train: {train_acc*100:.2f}%")
            print(f"  Test:  {test_acc*100:.2f}%")
            
            # Baseline (always predict majority class)
            baseline_train = max(y_train.mean(), 1 - y_train.mean())
            baseline_test = max(y_test.mean(), 1 - y_test.mean())
            
            print(f"\nBaseline (always predict majority):")
            print(f"  Train: {baseline_train*100:.2f}%")
            print(f"  Test:  {baseline_test*100:.2f}%")
            
            print(f"\nImprovement over baseline:")
            print(f"  Train: +{(train_acc - baseline_train)*100:.2f}%")
            print(f"  Test:  +{(test_acc - baseline_test)*100:.2f}%")
            
            # Classification report
            print("\nTest Set Classification Report:")
            print(classification_report(y_test, y_test_pred, target_names=['DOWN', 'UP']))
            
        else:
            # Regression metrics
            from sklearn.metrics import mean_squared_error, r2_score
            
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            
            print("RMSE:")
            print(f"  Train: {train_rmse*100:.4f}%")
            print(f"  Test:  {test_rmse*100:.4f}%")
            
            print(f"\nR² Score:")
            print(f"  Train: {train_r2:.4f}")
            print(f"  Test:  {test_r2:.4f}")
        
        # Feature importance
        print("\n" + "="*70)
        print("TOP 15 MOST IMPORTANT FEATURES")
        print("="*70 + "\n")
        
        importance = self.model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        self.feature_importance = feature_importance_df
        
        for i, row in feature_importance_df.head(15).iterrows():
            print(f"{row.name+1:2}. {row['feature']:25} | {row['importance']:.4f}")
        
        print("\n" + "="*70 + "\n")
        
        return {
            'train_pred': y_train_pred,
            'test_pred': y_test_pred,
            'feature_importance': feature_importance_df
        }


def train_and_evaluate(
    for_classification: bool = True,
    test_size: float = 0.2
):
    """
    Complete training pipeline
    """
    # Initialize trainer
    trainer = OFIModelTrainer()
    
    # Load data
    trainer.load_data(test_size=test_size)
    
    # Prepare features
    X_train, X_test, y_train, y_test, feature_cols = trainer.prepare_features(
        for_classification=for_classification
    )
    
    # Train model
    model = trainer.train_xgboost(
        X_train, y_train,
        X_test, y_test,
        for_classification=for_classification
    )
    
    # Evaluate
    results = trainer.evaluate_model(
        X_train, y_train,
        X_test, y_test,
        feature_cols,
        for_classification=for_classification
    )
    
    # Save predictions to test dataframe
    trainer.df_test['ml_prediction'] = results['test_pred']
    
    # Save model
    import joblib
    model_path = Path("results/models/xgboost_ofi_model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"✓ Model saved to: {model_path}\n")
    
    return trainer, results


if __name__ == "__main__":
    print("\n" + "="*70)
    print("XGBOOST MODEL TRAINING FOR OFI STRATEGY")
    print("="*70)
    print("Training model to predict price direction using OFI features")
    print("="*70 + "\n")
    
    trainer, results = train_and_evaluate(
        for_classification=True,
        test_size=0.2
    )
    
    print("\n✅ Training complete!")
    print("   Model learns WHEN OFI signals work and WHEN they don't")
    print("   Next: Run backtest with ML predictions!\n")