#include "../cache.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

// Metadata structure for serialization
struct KVCacheMetadata {
    uint32_t ndev;    // Number of devices
    uint32_t nlayers; // Number of layers
    uint32_t seq_len; // Actual sequence length stored
    uint32_t max_len; // Maximum capacity
    uint32_t nkvh;    // KV heads per device
    uint32_t dk;      // Key dimension
    uint32_t dv;      // Value dimension
    uint32_t dtype;   // Data type (infiniDtype_t)
};

// Serialize to memory buffer
__C int serializeKVCacheToBuffer(
    const KVCache *kv_cache,
    size_t seq_len,
    void **buffer,
    size_t *buffer_size) {

    if (!kv_cache || !buffer || !buffer_size) {
        fprintf(stderr, "Invalid parameters for serializeKVCacheToBuffer\n");
        return -1;
    }

    try {
        auto ndev = kv_cache->k.size();
        if (ndev == 0) {
            fprintf(stderr, "Empty KV cache: ndev=0\n");
            return -1;
        }

        auto nlayers = kv_cache->k[0].size();
        if (nlayers == 0) {
            fprintf(stderr, "Empty KV cache: nlayers=0\n");
            return -1;
        }

        if (!kv_cache->k[0][0] || !kv_cache->v[0][0]) {
            fprintf(stderr, "Null tensor in KV cache\n");
            return -1;
        }

        auto device = kv_cache->k[0][0]->deviceType();
        auto dtype = kv_cache->k[0][0]->dtype();
        auto shape_k = kv_cache->k[0][0]->shape();
        auto shape_v = kv_cache->v[0][0]->shape();

        // Prepare metadata
        KVCacheMetadata meta;
        meta.ndev = ndev;
        meta.nlayers = nlayers;
        meta.seq_len = seq_len;
        meta.max_len = shape_k[0];
        meta.nkvh = shape_k[1];
        meta.dk = shape_k[2];
        meta.dv = shape_v[2];
        meta.dtype = dtype;

        // Validate seq_len
        if (seq_len == 0) {
            fprintf(stderr, "Cannot serialize with seq_len=0\n");
            return -1;
        }

        if (seq_len > meta.max_len) {
            fprintf(stderr, "seq_len (%zu) exceeds max_len (%u)\n", seq_len, meta.max_len);
            return -1;
        }

        // Calculate sizes
        size_t elem_size = dsize(dtype);
        size_t k_size_per_layer = seq_len * meta.nkvh * meta.dk * elem_size;
        size_t v_size_per_layer = seq_len * meta.nkvh * meta.dv * elem_size;
        size_t total_bytes = ndev * nlayers * (k_size_per_layer + v_size_per_layer);

        // Allocate output buffer
        *buffer_size = sizeof(KVCacheMetadata) + total_bytes;
        *buffer = malloc(*buffer_size);
        if (!*buffer) {
            fprintf(stderr, "Failed to allocate buffer of size %zu\n", *buffer_size);
            return -1;
        }

        // Write metadata
        uint8_t *write_ptr = static_cast<uint8_t *>(*buffer);
        memcpy(write_ptr, &meta, sizeof(meta));
        write_ptr += sizeof(meta);

        // Copy data
        for (size_t idev = 0; idev < ndev; idev++) {
            // Set device for this iteration
            auto k_tensor_0 = kv_cache->k[idev][0];
            if (k_tensor_0->deviceType() != INFINI_DEVICE_CPU) {
                RUN_INFINI(infinirtSetDevice(k_tensor_0->deviceType(), k_tensor_0->deviceId()));
            }

            for (size_t layer = 0; layer < nlayers; layer++) {
                // Validate tensors exist
                if (!kv_cache->k[idev][layer] || !kv_cache->v[idev][layer]) {
                    fprintf(stderr, "Null tensor at idev=%zu, layer=%zu\n", idev, layer);
                    free(*buffer);
                    *buffer = nullptr;
                    return -1;
                }

                // Copy K cache
                auto k_tensor = kv_cache->k[idev][layer];
                const void *k_data = k_tensor->data();

                if (!k_data) {
                    fprintf(stderr, "Null K data at idev=%zu, layer=%zu\n", idev, layer);
                    free(*buffer);
                    *buffer = nullptr;
                    return -1;
                }

                if (device == INFINI_DEVICE_CPU) {
                    memcpy(write_ptr, k_data, k_size_per_layer);
                } else {
                    RUN_INFINI(infinirtMemcpy(
                        write_ptr, k_data, k_size_per_layer,
                        INFINIRT_MEMCPY_D2H));
                }
                write_ptr += k_size_per_layer;

                // Copy V cache
                auto v_tensor = kv_cache->v[idev][layer];
                const void *v_data = v_tensor->data();

                if (!v_data) {
                    fprintf(stderr, "Null V data at idev=%zu, layer=%zu\n", idev, layer);
                    free(*buffer);
                    *buffer = nullptr;
                    return -1;
                }

                if (device == INFINI_DEVICE_CPU) {
                    memcpy(write_ptr, v_data, v_size_per_layer);
                } else {
                    RUN_INFINI(infinirtMemcpy(
                        write_ptr, v_data, v_size_per_layer,
                        INFINIRT_MEMCPY_D2H));
                }
                write_ptr += v_size_per_layer;
            }
        }

        return 0;

    } catch (const std::exception &e) {
        fprintf(stderr, "Buffer serialization error: %s\n", e.what());
        if (*buffer) {
            free(*buffer);
            *buffer = nullptr;
        }
        return -1;
    }
}

// Deserialize from memory buffer
__C struct KVCache *deserializeKVCacheFromBuffer(
    const void *buffer,
    size_t buffer_size,
    infiniDevice_t device,
    int *dev_ids,
    size_t ndev) {

    if (!buffer || buffer_size < sizeof(KVCacheMetadata)) {
        fprintf(stderr, "Invalid buffer for deserializeKVCacheFromBuffer\n");
        return nullptr;
    }

    try {
        // Read metadata
        const KVCacheMetadata *meta = static_cast<const KVCacheMetadata *>(buffer);

        // Validate metadata
        if (meta->ndev != ndev) {
            fprintf(stderr, "Device count mismatch: expected %zu, got %u\n",
                    ndev, meta->ndev);
            return nullptr;
        }

        // Create new KVCache
        auto dtype = static_cast<infiniDtype_t>(meta->dtype);
        auto shape_k = std::vector<size_t>{meta->max_len, meta->nkvh, meta->dk};
        auto shape_v = std::vector<size_t>{meta->max_len, meta->nkvh, meta->dv};

        KVCache *cache = new KVCache();

        // Allocate tensors
        for (size_t idev = 0; idev < ndev; idev++) {
            RUN_INFINI(infinirtSetDevice(device, dev_ids[idev]));
            auto kcache = std::vector<std::shared_ptr<Tensor>>();
            auto vcache = std::vector<std::shared_ptr<Tensor>>();
            for (size_t layer = 0; layer < meta->nlayers; layer++) {
                kcache.push_back(std::move(Tensor::buffer(dtype, shape_k)));
                vcache.push_back(std::move(Tensor::buffer(dtype, shape_v)));
            }
            cache->k.push_back(kcache);
            cache->v.push_back(vcache);
        }

        // Read data
        size_t elem_size = dsize(dtype);
        size_t k_size_per_layer = meta->seq_len * meta->nkvh * meta->dk * elem_size;
        size_t v_size_per_layer = meta->seq_len * meta->nkvh * meta->dv * elem_size;

        const uint8_t *read_ptr = static_cast<const uint8_t *>(buffer) + sizeof(KVCacheMetadata);

        std::vector<uint8_t> host_buffer;
        if (device != INFINI_DEVICE_CPU) {
            size_t max_layer_size = std::max(k_size_per_layer, v_size_per_layer);
            host_buffer.resize(max_layer_size);
        }

        for (size_t idev = 0; idev < ndev; idev++) {
            RUN_INFINI(infinirtSetDevice(device, dev_ids[idev]));
            for (size_t layer = 0; layer < meta->nlayers; layer++) {
                // Read K cache
                if (device == INFINI_DEVICE_CPU) {
                    memcpy(cache->k[idev][layer]->data(), read_ptr, k_size_per_layer);
                } else {
                    memcpy(host_buffer.data(), read_ptr, k_size_per_layer);
                    RUN_INFINI(infinirtMemcpy(
                        cache->k[idev][layer]->data(), host_buffer.data(),
                        k_size_per_layer, INFINIRT_MEMCPY_H2D));
                }
                read_ptr += k_size_per_layer;

                // Read V cache
                if (device == INFINI_DEVICE_CPU) {
                    memcpy(cache->v[idev][layer]->data(), read_ptr, v_size_per_layer);
                } else {
                    memcpy(host_buffer.data(), read_ptr, v_size_per_layer);
                    RUN_INFINI(infinirtMemcpy(
                        cache->v[idev][layer]->data(), host_buffer.data(),
                        v_size_per_layer, INFINIRT_MEMCPY_H2D));
                }
                read_ptr += v_size_per_layer;
            }
        }

        return cache;

    } catch (const std::exception &e) {
        fprintf(stderr, "Buffer deserialization error: %s\n", e.what());
        return nullptr;
    }
}

// Free buffer allocated by serializeKVCacheToBuffer
__C void freeSerializedBuffer(void *buffer) {
    if (buffer) {
        free(buffer);
    }
}
