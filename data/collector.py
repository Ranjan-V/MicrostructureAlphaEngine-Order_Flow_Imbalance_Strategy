"""
Data Collector - Saves order book snapshots to CSV for analysis
Run this to collect training data for your models
"""
import asyncio
import sys
import os
from pathlib import Path
from datetime import datetime
import pandas as pd
import signal

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.orderbook.streamer import BinanceOrderBookStreamer
from src.orderbook.book import OrderBook


class OrderBookDataCollector:
    """
    Collects and saves order book data to CSV files
    """
    
    def __init__(
        self,
        symbol: str,
        output_dir: str = "data/raw",
        snapshot_interval_ms: int = 100,
        max_rows_per_file: int = 100000
    ):
        self.symbol = symbol
        self.output_dir = Path(output_dir)
        self.snapshot_interval_ms = snapshot_interval_ms
        self.max_rows_per_file = max_rows_per_file
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Data storage
        self.snapshots = []
        self.last_snapshot_time = 0
        self.file_counter = 1
        
        # Statistics
        self.total_snapshots = 0
        self.files_written = 0
        
    async def snapshot_callback(self, orderbook: OrderBook, message: dict):
        """
        Callback function that saves orderbook snapshots at regular intervals
        """
        current_time = datetime.now().timestamp() * 1000  # milliseconds
        
        # Check if enough time has passed since last snapshot
        if current_time - self.last_snapshot_time < self.snapshot_interval_ms:
            return
        
        self.last_snapshot_time = current_time
        
        # Extract top levels from orderbook
        bids, asks = orderbook.get_top_levels(20)
        
        # Create snapshot dictionary
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'unix_ms': int(current_time),
            'symbol': self.symbol,
            'mid_price': orderbook.get_mid_price(),
            'spread': orderbook.get_spread()[0],
            'spread_pct': orderbook.get_spread()[1],
            'book_imbalance': orderbook.get_book_imbalance(5),
            'update_id': orderbook.last_update_id
        }
        
        # Add bid levels (best to worst)
        for i, (price, qty) in enumerate(bids):
            snapshot[f'bid_price_{i}'] = price
            snapshot[f'bid_qty_{i}'] = qty
        
        # Add ask levels (best to worst)
        for i, (price, qty) in enumerate(asks):
            snapshot[f'ask_price_{i}'] = price
            snapshot[f'ask_qty_{i}'] = qty
        
        self.snapshots.append(snapshot)
        self.total_snapshots += 1
        
        # Save to file if buffer is full
        if len(self.snapshots) >= self.max_rows_per_file:
            self._save_to_file()
    
    def _save_to_file(self):
        """Save accumulated snapshots to CSV file"""
        if not self.snapshots:
            return
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.symbol}_{timestamp}_part{self.file_counter}.csv"
        filepath = self.output_dir / filename
        
        # Convert to DataFrame and save
        df = pd.DataFrame(self.snapshots)
        df.to_csv(filepath, index=False)
        
        print(f"\n✓ Saved {len(self.snapshots)} snapshots to {filepath}")
        print(f"  File size: {filepath.stat().st_size / 1024 / 1024:.2f} MB")
        
        # Reset buffer
        self.snapshots = []
        self.file_counter += 1
        self.files_written += 1
    
    async def collect(self, duration_seconds: int):
        """
        Start collecting data
        
        Args:
            duration_seconds: How long to collect data (None = infinite)
        """
        print(f"\n{'='*60}")
        print(f"ORDER BOOK DATA COLLECTOR")
        print(f"{'='*60}")
        print(f"Symbol: {self.symbol}")
        print(f"Output: {self.output_dir}")
        print(f"Snapshot Interval: {self.snapshot_interval_ms}ms")
        print(f"Duration: {duration_seconds}s ({duration_seconds/3600:.2f} hours)")
        print(f"{'='*60}\n")
        
        # Create streamer
        streamer = BinanceOrderBookStreamer(
            symbol=self.symbol,
            depth=20,
            update_speed="100ms"
        )
        
        # Setup graceful shutdown
        def signal_handler(sig, frame):
            print("\n\nReceived interrupt signal. Saving data...")
            self._save_to_file()
            print(f"\n{'='*60}")
            print(f"COLLECTION SUMMARY")
            print(f"{'='*60}")
            print(f"Total snapshots: {self.total_snapshots}")
            print(f"Files written: {self.files_written}")
            print(f"{'='*60}\n")
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        
        # Start streaming
        try:
            await streamer.stream(
                callback=self.snapshot_callback,
                duration=duration_seconds
            )
        finally:
            # Save remaining data
            self._save_to_file()
            
            print(f"\n{'='*60}")
            print(f"COLLECTION COMPLETE")
            print(f"{'='*60}")
            print(f"Total snapshots: {self.total_snapshots}")
            print(f"Files written: {self.files_written}")
            print(f"Output directory: {self.output_dir}")
            print(f"{'='*60}\n")


async def main():
    """
    Main entry point for data collection
    """
    # Configuration
    SYMBOL = "BTCUSDT"           # Trading pair
    DURATION_HOURS = 24          # How long to collect (24 hours)
    SNAPSHOT_INTERVAL_MS = 100   # Take snapshot every 100ms
    
    # Create collector
    collector = OrderBookDataCollector(
        symbol=SYMBOL,
        output_dir="data/raw",
        snapshot_interval_ms=SNAPSHOT_INTERVAL_MS,
        max_rows_per_file=100000  # 100k rows per file (~50MB)
    )
    
    # Start collection
    await collector.collect(duration_seconds=DURATION_HOURS * 3600)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("BINANCE ORDER BOOK DATA COLLECTOR")
    print("Press Ctrl+C to stop collection and save data")
    print("="*60 + "\n")
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nCollection stopped by user")