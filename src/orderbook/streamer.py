"""
WebSocket Streamer - Connects to exchange and streams L2 order book data
"""
import asyncio
import websockets
import json
import logging
from typing import Callable, Optional
import aiohttp
from datetime import datetime

from .book import OrderBook

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BinanceOrderBookStreamer:
    """
    Streams real-time order book data from Binance
    Handles connection, reconnection, and snapshot initialization
    """
    
    def __init__(
        self, 
        symbol: str,
        depth: int = 20,
        update_speed: str = "100ms"  # "100ms" or "1000ms"
    ):
        self.symbol = symbol.lower()
        self.depth = depth
        self.update_speed = update_speed
        
        # WebSocket URL
        self.ws_url = f"wss://stream.binance.com:9443/ws/{self.symbol}@depth@{update_speed}"
        
        # REST API for snapshot
        self.rest_url = f"https://api.binance.com/api/v3/depth?symbol={symbol.upper()}&limit={depth}"
        
        self.orderbook = OrderBook(symbol, max_depth=depth)
        self.is_running = False
        self.ws = None
        
        # Statistics
        self.message_count = 0
        self.error_count = 0
        self.last_message_time = None
        
    async def _get_snapshot(self) -> bool:
        """
        Fetch initial order book snapshot via REST API
        Required to initialize the book before processing deltas
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.rest_url) as response:
                    if response.status == 200:
                        data = await response.json()
                        
                        self.orderbook.process_snapshot(
                            bids=data['bids'],
                            asks=data['asks'],
                            update_id=data['lastUpdateId']
                        )
                        
                        logger.info(f"✓ Snapshot loaded: {self.orderbook}")
                        return True
                    else:
                        logger.error(f"Failed to get snapshot: HTTP {response.status}")
                        return False
                        
        except Exception as e:
            logger.error(f"Error fetching snapshot: {e}")
            return False
    
    async def _process_message(self, message: dict, callback: Optional[Callable] = None):
        """
        Process incoming WebSocket message
        
        Args:
            message: Raw WebSocket message
            callback: Optional callback function(orderbook, message)
        """
        try:
            # Binance sends 'u' as final update ID
            if 'u' not in message:
                return
            
            # Apply updates to order book
            self.orderbook.process_update(
                bids=message['b'],
                asks=message['a'],
                update_id=message['u']
            )
            
            self.message_count += 1
            self.last_message_time = datetime.now()
            
            # Validate book state
            if not self.orderbook.is_valid():
                logger.warning(f"Invalid book state detected! Re-fetching snapshot...")
                await self._get_snapshot()
                return
            
            # Call user callback if provided
            if callback:
                await callback(self.orderbook, message)
            
            # Log progress every 1000 messages
            if self.message_count % 1000 == 0:
                logger.info(
                    f"Processed {self.message_count} messages | "
                    f"{self.orderbook} | "
                    f"Errors: {self.error_count}"
                )
                
        except Exception as e:
            self.error_count += 1
            logger.error(f"Error processing message: {e}")
    
    async def stream(self, callback: Optional[Callable] = None, duration: Optional[int] = None):
        """
        Start streaming order book data
        
        Args:
            callback: Async function called on each update: callback(orderbook, message)
            duration: Optional duration in seconds (None = infinite)
        """
        self.is_running = True
        
        # Step 1: Get initial snapshot
        logger.info(f"Fetching initial snapshot for {self.symbol.upper()}...")
        if not await self._get_snapshot():
            logger.error("Failed to initialize order book. Exiting.")
            return
        
        # Step 2: Connect to WebSocket
        logger.info(f"Connecting to WebSocket: {self.ws_url}")
        
        start_time = asyncio.get_event_loop().time()
        
        try:
            async with websockets.connect(self.ws_url) as ws:
                self.ws = ws
                logger.info(f"✓ WebSocket connected! Streaming started...")
                
                async for message in ws:
                    if not self.is_running:
                        break
                    
                    # Check duration limit
                    if duration and (asyncio.get_event_loop().time() - start_time) > duration:
                        logger.info(f"Duration limit ({duration}s) reached. Stopping...")
                        break
                    
                    # Parse and process message
                    try:
                        data = json.loads(message)
                        await self._process_message(data, callback)
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse message: {e}")
                        self.error_count += 1
                        
        except websockets.exceptions.WebSocketException as e:
            logger.error(f"WebSocket error: {e}")
            if self.is_running:
                logger.info("Attempting to reconnect in 5 seconds...")
                await asyncio.sleep(5)
                await self.stream(callback, duration)  # Reconnect
                
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            
        finally:
            self.is_running = False
            logger.info(
                f"Stream ended. Total messages: {self.message_count}, "
                f"Errors: {self.error_count}"
            )
    
    def stop(self):
        """Stop the stream gracefully"""
        logger.info("Stopping stream...")
        self.is_running = False
        if self.ws:
            asyncio.create_task(self.ws.close())
    
    def get_stats(self) -> dict:
        """Get streaming statistics"""
        return {
            'symbol': self.symbol,
            'messages_processed': self.message_count,
            'errors': self.error_count,
            'last_message': self.last_message_time,
            'is_running': self.is_running,
            'orderbook': self.orderbook.get_snapshot_dict()
        }


# Example usage and testing
async def example_callback(orderbook: OrderBook, message: dict):
    """
    Example callback function - customize this for your needs
    """
    # Print every 100 updates
    if orderbook.last_update_id % 100 == 0:
        print(f"\n{orderbook}")
        print(f"Book Imbalance: {orderbook.get_book_imbalance():.4f}")
        
        # Get top 3 levels
        bids, asks = orderbook.get_top_levels(3)
        print("\nTop 3 Bids:")
        for price, qty in bids:
            print(f"  {price:.2f} | {qty:.4f}")
        print("Top 3 Asks:")
        for price, qty in asks:
            print(f"  {price:.2f} | {qty:.4f}")


async def main():
    """Test the streamer"""
    # Create streamer for BTC/USDT
    streamer = BinanceOrderBookStreamer(
        symbol="BTCUSDT",
        depth=20,
        update_speed="100ms"
    )
    
    # Stream for 60 seconds with example callback
    try:
        await streamer.stream(callback=example_callback, duration=60)
    except KeyboardInterrupt:
        streamer.stop()
        print("\nStream stopped by user")


if __name__ == "__main__":
    # Run the example
    asyncio.run(main())