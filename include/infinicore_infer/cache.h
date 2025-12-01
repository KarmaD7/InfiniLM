#ifndef CACHE_H
#define CACHE_H

#include <infinirt.h>

// Create KV cache
__C __export struct KVCache *createKVCache(
    size_t nlayers,
    size_t max_len,
    size_t nkvh_,
    size_t dk,
    size_t dv,
    infiniDtype_t dtype,
    infiniDevice_t device,
    int *dev_ids,
    size_t ndev);

// Duplicate KV cache
__C __export struct KVCache *duplicateKVCache(
    const KVCache *kv_cache, 
    size_t seq_len);

// Drop KV cache
__C __export void dropKVCache(KVCache *kv_cache);

// Serialize KV cache to memory buffer
__C __export int serializeKVCacheToBuffer(
    const KVCache *kv_cache,
    size_t seq_len,
    void **buffer,
    size_t *buffer_size);

// Deserialize KV cache from memory buffer
__C __export struct KVCache *deserializeKVCacheFromBuffer(
    const void *buffer,
    size_t buffer_size,
    infiniDevice_t device,
    int *dev_ids,
    size_t ndev);

// Free serialized buffer
__C __export void freeSerializedBuffer(void *buffer);

#endif /* CACHE_H */
