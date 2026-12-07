#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace qwen4 {

// GGML quantization type IDs (exact wire values from GGUF v3)
enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

struct TypeInfo {
    const char * name;
    uint32_t     block_size; // elements per block
    uint32_t     type_size;  // bytes per block
};

inline TypeInfo ggml_type_info(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return {"F32",     1,   4};
        case GgmlType::F16:    return {"F16",     1,   2};
        case GgmlType::BF16:   return {"BF16",    1,   2};
        case GgmlType::Q4_0:   return {"Q4_0",   32,  18};
        case GgmlType::Q4_1:   return {"Q4_1",   32,  20};
        case GgmlType::Q5_0:   return {"Q5_0",   32,  22};
        case GgmlType::Q5_1:   return {"Q5_1",   32,  24};
        case GgmlType::Q8_0:   return {"Q8_0",   32,  34};
        case GgmlType::Q8_1:   return {"Q8_1",   32,  36};
        case GgmlType::Q2_K:   return {"Q2_K",  256,  84};
        case GgmlType::Q3_K:   return {"Q3_K",  256, 110};
        case GgmlType::Q4_K:   return {"Q4_K",  256, 144};
        case GgmlType::Q5_K:   return {"Q5_K",  256, 176};
        case GgmlType::Q6_K:    return {"Q6_K",   256, 210};
        case GgmlType::Q8_K:    return {"Q8_K",   256, 292};
        case GgmlType::IQ2_XXS: return {"IQ2_XXS",256,  66};
        case GgmlType::IQ2_XS:  return {"IQ2_XS", 256,  74};
        case GgmlType::IQ3_XXS: return {"IQ3_XXS",256,  98};
        case GgmlType::IQ1_S:   return {"IQ1_S",  256,  50};
        case GgmlType::IQ4_NL:  return {"IQ4_NL",  32,  18};
        case GgmlType::IQ3_S:   return {"IQ3_S",  256, 110};
        case GgmlType::IQ2_S:   return {"IQ2_S",  256,  82};
        case GgmlType::IQ4_XS:  return {"IQ4_XS", 256, 136};
        case GgmlType::IQ1_M:   return {"IQ1_M",  256,  56};
        case GgmlType::I32:     return {"I32",      1,   4};
        default:                return {"UNKNOWN",  1,   0};
    }
}

inline size_t ggml_row_bytes(GgmlType t, uint64_t ne0) {
    const auto info = ggml_type_info(t);
    return (size_t)(ne0 / info.block_size) * info.type_size;
}

// ============================================================================
// Exact on-disk GGML block layouts (binary-compatible with llama.cpp GGUF v3)
// ============================================================================

#pragma pack(push, 1)

struct BlockQ4_0 {
    uint16_t d;      // fp16 scale
    uint8_t  qs[16]; // 32 x 4-bit nibbles
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ4_1 {
    uint16_t d;      // fp16 scale
    uint16_t m;      // fp16 min
    uint8_t  qs[16]; // 32 x 4-bit unsigned nibbles
};
static_assert(sizeof(BlockQ4_1) == 20);

struct BlockQ5_0 {
    uint16_t d;      // fp16 scale
    uint8_t  qh[4];  // 32 x 1-bit high bits
    uint8_t  qs[16]; // 32 x 4-bit low nibbles
};
static_assert(sizeof(BlockQ5_0) == 22);

struct BlockQ8_0 {
    uint16_t d;      // fp16 scale
    int8_t   qs[32]; // 32 x int8
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ8_1 {
    uint16_t d;      // fp16 scale
    uint16_t s;      // fp16 d * sum(qs)
    int8_t   qs[32]; // 32 x int8
};
static_assert(sizeof(BlockQ8_1) == 36);

struct BlockQ2_K {
    uint8_t  scales[16]; // 16 x (4-bit scale | 4-bit min)
    uint8_t  qs[64];     // 256 x 2-bit quants
    uint16_t d;          // fp16 super-block scale
    uint16_t dmin;       // fp16 super-block min
};
static_assert(sizeof(BlockQ2_K) == 84);

struct BlockQ3_K {
    uint8_t  hmask[32];  // 256 x 1-bit high bits
    uint8_t  qs[64];     // 256 x 2-bit low bits
    uint8_t  scales[12]; // 16 x 6-bit scales
    uint16_t d;          // fp16 super-block scale
};
static_assert(sizeof(BlockQ3_K) == 110);

struct BlockIQ3_XXS {
    uint16_t d;          // fp16 super-block scale
    uint8_t  qs[96];     // [0..63] grid indices, [64..95] 8 x uint32 (4x7-bit signs + 4-bit scale)
};
static_assert(sizeof(BlockIQ3_XXS) == 98);

struct BlockIQ3_S {
    uint16_t d;          // fp16 super-block scale
    uint8_t  qs[64];     // 64 x 8-bit low grid indices
    uint8_t  qh[8];      // 64 x 1-bit high grid indices
    uint8_t  signs[32];  // 256 x 1-bit signs
    uint8_t  scales[4];  // 8 x 4-bit scales
};
static_assert(sizeof(BlockIQ3_S) == 110);

struct BlockIQ4_NL {
    uint16_t d;      // fp16 scale
    uint8_t  qs[16]; // 32 x 4-bit indices into kvalues_iq4nl[16]
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct BlockIQ4_XS {
    uint16_t d;          // fp16 super-block scale
    uint16_t scales_h;   // 8 x 2-bit high bits of sub-block scales
    uint8_t  scales_l[4];// 8 x 4-bit low bits of sub-block scales
    uint8_t  qs[128];    // 256 x 4-bit indices into kvalues_iq4nl[16]
};
static_assert(sizeof(BlockIQ4_XS) == 136);

struct BlockQ4_K {
    uint16_t d;          // fp16 super-block scale
    uint16_t dmin;       // fp16 super-block min
    uint8_t  scales[12]; // 8 x 6-bit scales + 8 x 6-bit mins
    uint8_t  qs[128];    // 256 x 4-bit quants
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;          // fp16 super-block scale
    uint16_t dmin;       // fp16 super-block min
    uint8_t  scales[12]; // 8 x 6-bit scales + 8 x 6-bit mins
    uint8_t  qh[32];     // 256 x 1-bit high bits
    uint8_t  qs[128];    // 256 x 4-bit low bits
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t  ql[128];    // 256 x 4-bit low bits
    uint8_t  qh[64];     // 256 x 2-bit high bits
    int8_t   scales[16]; // 16 x int8 scales
    uint16_t d;          // fp16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210);

#pragma pack(pop)

// Exact IQ4 non-linear quantization lookup table (from ggml-quants.c)
inline constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Qwen4-35B-A3B architecture hyperparameters (read & verified from GGUF KV)
struct ModelConfig {
    uint32_t n_layer_all       = 41;
    uint32_t n_layer_nextn     = 1;
    uint32_t n_layer_main() const { return n_layer_all - n_layer_nextn; } // 40

    uint32_t n_embd            = 2048;
    uint32_t hc_count          = 4;       // 4-stream hyper-connections (stream dim = 8192)
    uint32_t hc_stream_dim() const { return n_embd * hc_count; } // 8192
    uint32_t hc_lowrank        = 256;

    uint32_t n_vocab           = 248320;
    uint32_t n_ctx_train       = 1048576;

    // Attention (QSA, 10 layers: il % 4 == 3)
    uint32_t n_head            = 16;
    uint32_t n_head_kv         = 2;
    uint32_t head_dim          = 256;
    uint32_t rope_dim          = 64;
    float    rope_freq_base    = 10000000.0f;
    float    rms_norm_eps      = 1e-6f;
    uint32_t rope_sections[4]  = {11, 11, 10, 0};

    // Lightning Indexer (QSA sparse block selection)
    uint32_t idx_n_head        = 4;
    uint32_t idx_head_dim      = 128;
    uint32_t idx_top_k         = 512;

    // Gated DeltaNet (30 layers: il % 4 != 3)
    uint32_t ssm_conv_kernel   = 4;
    uint32_t ssm_state_size    = 128;
    uint32_t ssm_group_count   = 16;
    uint32_t ssm_time_step_rank= 32;
    uint32_t ssm_inner_size    = 4096;

    // MoE
    uint32_t n_expert          = 256;
    uint32_t n_expert_used     = 8;
    uint32_t n_ff_exp          = 512;
    uint32_t n_ff_shexp        = 512;

    // Recurrent layer flags (true = GDN, false = QSA)
    bool     is_recurrent[64]  = {};
};

} // namespace qwen4
