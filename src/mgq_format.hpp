// MGQ4 Binary Weight Container Format (256-byte aligned for native Metal 4 uint4 / NAX loads)
#pragma once

#include <cstdint>
#include <cstring>

namespace mg {

static constexpr uint32_t MGQ_MAGIC   = 0x3451474Du; // "MGQ4"
static constexpr uint32_t MGQ_VERSION = 1u;
static constexpr uint32_t MGQ_ALIGN   = 256u;

enum MgqDtype : uint32_t {
    MGQ_BF16    = 0, // raw bfloat16 [N, K]
    MGQ_Q4_G64  = 1, // affine uint4 [N, K/2] + half2(scale, bias) [N, K/64]
    MGQ_Q8_G64  = 2, // affine uint8 [N, K]   + half2(scale, bias) [N, K/64]
    MGQ_I4_G128 = 3, // HW int4b_format signed [-8..+7] [N, K/2] + half scale [K/128, N] (4.125 bpw, zero-barrier NAX!)
    MGQ_I8_G128 = 4, // HW int8_t signed [-127..+127]   [N, K]   + half scale [K/128, N] (8.125 bpw, zero-barrier NAX!)
    MGQ_I4_G256 = 5, // HW int4b_format signed [-8..+7] [N, K/2] + half scale [K/256, N] (4.0625 bpw, BK=256 Apple M5+ NAX!)
    MGQ_I8_G256 = 6, // HW int8_t signed [-127..+127]   [N, K]   + half scale [K/256, N] (8.0625 bpw, BK=256 Apple M5+ NAX!)
    MGQ_I4_H512 = 7, // Block-512 RHT + Per-Channel HW int4b_format [N, K/2] + float scale [N] (4.000 bpw, 209 TFLOPS M5+ NAX!)
    MGQ_I8_H512 = 8, // Block-512 RHT + Per-Channel HW int8_t       [N, K]   + float scale [N] (8.000 bpw, 209 TFLOPS M5+ NAX!)
};

struct MgqHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint32_t reserved;
};

struct MgqTensorEntry {
    char     name[96];
    uint32_t dtype;
    uint32_t rows;         // N (or 1 for 1D)
    uint32_t cols;         // K (or D for 1D)
    uint32_t group_size;   // 64 for Q4/Q8, 0 for BF16
    uint64_t data_offset;  // 256-byte aligned offset of quantized data (or BF16 data)
    uint64_t data_bytes;
    uint64_t sb_offset;    // 256-byte aligned offset of half2(scale, bias) (0 for BF16)
    uint64_t sb_bytes;
};

inline uint64_t mgq_align_up(uint64_t v) {
    return (v + MGQ_ALIGN - 1u) & ~uint64_t(MGQ_ALIGN - 1u);
}

} // namespace mg
