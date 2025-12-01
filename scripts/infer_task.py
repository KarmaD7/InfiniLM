class InferTask:
    def __init__(self, id, tokens, max_tokens, temperature, topk, topp, end_tokens):
        self.id = id
        self.finish_reason = None
        self.tokens = tokens
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.topk = topk
        self.topp = topp
        self.end_tokens = end_tokens
        self._kv_cache = None
        self.pos = 0

    def bind_kvcache(self, kv_cache, pos=0):
        self._kv_cache = kv_cache
        self.pos = pos
        self.tokens = self.tokens[pos:]

    def release_kvcache(self):
        cache = self._kv_cache
        # Update cache's sequence length before releasing
        if cache is not None:
            cache.seq_len = max(cache.seq_len, self.pos)
        self._kv_cache = None
        return cache

    def kvcache(self):
        return self._kv_cache

    def next(self, out_token):
        self._kv_cache.update_tokens(self.tokens, self.pos)

        self.pos += len(self.tokens)
        if out_token == None or out_token in self.end_tokens:
            self.finish_reason = "stop"
        elif self.pos >= self.max_tokens:
            self.finish_reason = "length"
        else:
            self.tokens = [out_token]


class KVCache:
    def __init__(self, model):
        self._kvcache = model.create_kv_cache()
        self.tokens = [0 for _ in range(model.max_context_len())]
        self.model = model
        self.seq_len = 0  # Track actual used sequence length

    def data(self):
        return self._kvcache

    def drop(self, model):
        model.drop_kv_cache(self._kvcache)

    def update_tokens(self, tokens, pos):
        end = pos + len(tokens)
        max_len = len(self.tokens)

        # If overflow, truncate tokens to fit
        if end > max_len:
            tokens = tokens[: max_len - pos]
            end = max_len

        self.tokens[pos:end] = tokens
        # Update actual sequence length
        self.seq_len = max(self.seq_len, end)
    
    def serialize_to_bytes(self):
        """
        Serialize KV cache to bytes for external storage.
        
        Args:
            seq_len: Optional sequence length to serialize. If None, uses self.seq_len
        
        Returns:
            bytes: Serialized cache data
        """
        seq_len = self.seq_len
        # Don't serialize if seq_len is 0 (empty cache)
        if seq_len == 0:
            return b''
        
        # Call C++ serialization function
        try:
            cache_bytes = self.model.jiuge_model.serialize_kv_cache_to_buffer(
                self._kvcache, seq_len
            )
            return cache_bytes
        except Exception as e:
            print(f"[ERROR] Failed to serialize KV cache: {e}")
            raise

    
    @classmethod
    def deserialize_from_bytes(cls, model, data, seq_len=0):
        """
        Deserialize KV cache from bytes.
        
        Args:
            model: Model instance
            data: Serialized cache data
            seq_len: Actual sequence length (optional)

        Returns:
            KVCache: Deserialized cache object
        """
        try:
            # Call C++ deserialization function
            kvcache_ptr = model.jiuge_model.deserialize_kv_cache_from_buffer(
                data, model.device, model.dev_ids, model.ndev
            )
            
            # Create KVCache object
            cache_obj = cls.__new__(cls)
            cache_obj.model = model
            cache_obj._kvcache = kvcache_ptr
            cache_obj.tokens = [0 for _ in range(model.max_context_len())]
            cache_obj.seq_len = seq_len
            
            return cache_obj
        except Exception as e:
            print(f"[ERROR] Failed to deserialize KV cache: {e}")
            raise
