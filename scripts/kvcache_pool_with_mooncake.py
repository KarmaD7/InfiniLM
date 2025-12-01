"""
Enhanced KVCache Pool with Mooncake Store Integration
Provides distributed cache storage and retrieval
"""

from kvcache_pool import KVCachePool
from infer_task import KVCache
from mooncake_store_connector import MooncakeKVCacheStore
from typing import Optional, List
import asyncio


class KVCachePoolWithMooncake(KVCachePool):
    """
    Enhanced KVCache Pool with Mooncake distributed storage backend.
    
    Features:
    - Automatic cache persistence to Mooncake Store
    - Cache restoration from distributed storage
    - Prefix matching across cluster
    - Configurable save/load thresholds
    """
    
    def __init__(
        self,
        model,
        max_caches: int = 32,
        mooncake_config: Optional[dict] = None,
    ):
        """
        Initialize enhanced pool with Mooncake Store.
        
        Args:
            model: Model instance
            max_caches: Maximum number of caches in memory pool
            mooncake_config: Mooncake Store configuration dict
        """
        super().__init__(model, max_caches)
        
        # Initialize Mooncake Store
        if mooncake_config is None:
            mooncake_config = {
                "node_address": "localhost",
                "metadata_server": "http://localhost:8080/metadata",
                "master_service": "localhost:50051",
            }
        
        self.mooncake_store = MooncakeKVCacheStore(**mooncake_config)
        self.mooncake_store.setup()
        
        print("[INFO] KVCachePoolWithMooncake initialized")
    
    def acquire_sync(self, infer_task):
        """
        Acquire cache with Mooncake Store integration.
        
        Priority:
        1. Try local pool (fast)
        2. Try Mooncake Store (distributed)
        3. Create new cache
        """
        with self._not_empty:
            while True:
                if self._shutdown:
                    raise RuntimeError(
                        "KVCachePool is shutting down; cannot acquire new cache."
                    )
                
                # First, try local pool
                if len(self._available) > 0:
                    max_match, max_match_index = self.find_most_matching_cache(
                        infer_task.tokens
                    )
                    
                    if max_match > 0:
                        kvcache = self._available.pop(max_match_index)
                        print(
                            f"[INFO] Task {infer_task.id} reused local cache "
                            f"with {max_match} token matches"
                        )
                        return infer_task.bind_kvcache(kvcache, max_match)
                
                # Second, try Mooncake Store
                remote_cache = self._load_from_mooncake(infer_task.tokens)
                if remote_cache is not None:
                    cache_obj, match_len = remote_cache
                    print(
                        f"[INFO] Task {infer_task.id} loaded from Mooncake "
                        f"with {match_len} token matches"
                    )
                    return infer_task.bind_kvcache(cache_obj, match_len)
                
                # Third, create new cache if under limit
                if self.num_caches < self.max_caches:
                    self.num_caches += 1
                    print(f"[INFO] Task {infer_task.id} created new cache")
                    return infer_task.bind_kvcache(KVCache(self.model), 0)
                
                # Wait for cache to be released
                self._not_empty.wait()
    
    def release_sync(self, infer_task):
        """
        Release cache with save to Mooncake Store.
        """
        cache = infer_task.release_kvcache()
        
        # Save to Mooncake Store
        self._save_to_mooncake(cache)
        
        # Return to local pool
        with self._not_empty:
            print(f"[INFO] Task {infer_task.id} returned cache to pool")
            if len(self._available) < self.max_caches:
                self._available.append(cache)
                self._not_empty.notify()
            else:
                # local pool is full, drop the cache
                cache.drop(self.model)
    
    async def acquire(self, infer_task):
        """Asynchronous wrapper for acquire_sync"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.acquire_sync, infer_task)
    
    async def release(self, infer_task):
        """Asynchronous wrapper for release_sync"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.release_sync, infer_task)
    
    def _load_from_mooncake(
        self,
        tokens: List[int],
    ) -> Optional[tuple]:
        """
        Load cache from Mooncake Store with prefix matching.
        
        Args:
            tokens: Token sequence to match
        
        Returns:
            Tuple of (KVCache, match_length) if found, None otherwise
        """
        try:
            # Try exact match first
            cache_data = self.mooncake_store.get(tokens)
            if cache_data is not None and len(cache_data) > 0:
                cache_obj = KVCache.deserialize_from_bytes(
                    self.model, cache_data, len(tokens)
                )
                return cache_obj, len(tokens)
            
            # Try prefix matching (search backwards from full length)
            max_prefix = len(tokens)  # Limit search range
            for prefix_len in range(max_prefix, 0, -1):
                cache_data = self.mooncake_store.get(tokens[:prefix_len])
                if cache_data is not None and len(cache_data) > 0:
                    print(f"[INFO] Found cache in Mooncake: {prefix_len}")
                    cache_obj = KVCache.deserialize_from_bytes(
                        self.model, cache_data, prefix_len
                    )
                    return cache_obj, prefix_len
            
            return None
            
        except Exception as e:
            print(f"[ERROR] Failed to load from Mooncake: {e}")
            return None
    
    def _save_to_mooncake(self, cache: KVCache):
        """
        Save cache to Mooncake Store.
        
        Args:
            cache: KVCache object to save
        """
        try:
            # Serialize cache
            cache_data = cache.serialize_to_bytes()
                        # Save to Mooncake Store
            cache_key = self.mooncake_store.put(
                cache.tokens[:cache.seq_len],
                cache_data
            )
            print(f"[INFO] Saved cache to Mooncake: {cache_key}")
            
        except Exception as e:
            print(f"[ERROR] Failed to save to Mooncake: {e}")
    
    def finalize(self):
        """Cleanup resources"""
        self.mooncake_store.close()
        super().finalize()
        
        print("[INFO] KVCachePoolWithMooncake finalized")

