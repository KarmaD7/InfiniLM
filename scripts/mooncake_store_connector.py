"""
Mooncake Store Connector for KV Cache Storage
Provides distributed KV cache storage using Mooncake Store
"""

from mooncake.store import MooncakeDistributedStore
import hashlib
import struct
from typing import Optional, Tuple, List
import threading


class MooncakeKVCacheStore:

    def __init__(
        self,
        node_address: str = "localhost",
        metadata_server: str = "http://localhost:8080/metadata",
        master_service: str = "localhost:50051",
        segment_size: int = 512 * 1024 * 1024,  # 512MB
        local_buffer_size: int = 128 * 1024 * 1024,  # 128MB
        protocol: str = "tcp",  # "tcp" or "rdma"
        rdma_device: str = "",
        key_prefix: str = "kvcache",
    ):
        """
        Initialize Mooncake Store connector.
        
        Args:
            node_address: Current node's network address
            metadata_server: HTTP metadata server URL
            master_service: Master service address
            segment_size: Segment size for storage (bytes)
            local_buffer_size: Local buffer size (bytes)
            protocol: Network protocol ("tcp" or "rdma")
            rdma_device: RDMA device name (empty for auto-detection)
            key_prefix: Prefix for all cache keys
        """
        self.store = MooncakeDistributedStore()
        self.key_prefix = key_prefix
        self._lock = threading.Lock()
        self._initialized = False
        
        # Store configuration
        self.config = {
            "node_address": node_address,
            "metadata_server": metadata_server,
            "master_service": master_service,
            "segment_size": segment_size,
            "local_buffer_size": local_buffer_size,
            "protocol": protocol,
            "rdma_device": rdma_device,
        }
    
    def setup(self):
        """Initialize connection to Mooncake Store"""
        with self._lock:
            if self._initialized:
                return
            
            self.store.setup(
                self.config["node_address"],
                self.config["metadata_server"],
                self.config["segment_size"],
                self.config["local_buffer_size"],
                self.config["protocol"],
                self.config["rdma_device"],
                self.config["master_service"],
            )
            self._initialized = True
            print(f"[INFO] MooncakeKVCacheStore initialized with {self.config['protocol']} protocol")
    
    
    def _generate_cache_key(self, tokens: List[int]) -> str:
        """
        Generate unique cache key from token sequence.
        
        Args:
            tokens: Token sequence
        
        Returns:
            Unique cache key string
        """
        # Create hash from token sequence
        token_bytes = struct.pack(f"{len(tokens)}I", *tokens)
        hash_obj = hashlib.sha256(token_bytes)
        cache_hash = hash_obj.hexdigest()[:16]  # Use first 16 chars

        return f"{self.key_prefix}:{cache_hash}"
    
    def put(
        self,
        tokens: List[int],
        cache_data: bytes
    ) -> str:
        """
        Save KV cache to Mooncake Store.
        
        Args:
            tokens: Token sequence for cache key generation
            cache_data: Serialized cache data (from C++ serialization)
        
        Returns:
            Cache key used for storage
        """
        if not self._initialized:
            self.setup()
        
        # Generate cache key
        cache_key = self._generate_cache_key(tokens)
        
        # Store in Mooncake
        try:
            self.store.put(cache_key, cache_data)
            
            return cache_key
            
        except Exception as e:
            print(f"[ERROR] Failed to save cache to Mooncake: {e}")
            raise
    
    def get(
        self,
        tokens: List[int]
    ) -> Optional[bytes]:
        """
        Load KV cache from Mooncake Store.
        
        Args:
            tokens: Token sequence for cache key lookup
        
        Returns:
            Cache data if found, None otherwise
        """
        if not self._initialized:
            self.setup()
        
        # Generate cache key
        cache_key = self._generate_cache_key(tokens)
        
        try:
            # Retrieve from Mooncake
            cache_data = self.store.get(cache_key)
            
            return cache_data
            
        except Exception as e:
            # Cache miss or error
            return None

    def close(self):
        """Close connection to Mooncake Store"""
        self.store.close()


