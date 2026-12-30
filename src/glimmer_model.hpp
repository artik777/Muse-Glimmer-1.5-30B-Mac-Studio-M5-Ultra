#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mg {

struct GenStats {
    double load_sec = 0.0;
    double ttft_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int gen_tokens = 0;
    int spec_steps = 0;
    double mean_accept = 0.0;
};

struct BatchStats {
    int concurrency = 0;
    int total_prompt_tokens = 0;
    int total_gen_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_ms = 0.0;
    double agg_decode_tps = 0.0;
    double per_slot_tps = 0.0;
    int spec_steps = 0;
    double mean_accept_per_slot = 0.0;
};

struct SampleParams {
    float temperature = 0.0f; // 0.0 = exact deterministic greedy
    float top_p = 0.95f;
    int top_k = 64;           // clamped to [1, 64]
    uint64_t seed = 42ULL;
};

class GlimmerEngine {
public:
    GlimmerEngine();
    ~GlimmerEngine();

    GlimmerEngine(const GlimmerEngine&) = delete;
    GlimmerEngine& operator=(const GlimmerEngine&) = delete;

    // Load Blackfrost / Meta Muse-Glimmer-1.5-30B (MGQ4 .bin or BF16 safetensors dir)
    bool init(const std::string& model_dir,
              const std::string& shader_dir,
              uint32_t max_ctx = 8192);

    // Optional: load quantized DFlash-2 assistant (.bin) for 16-token speculative decoding
    bool load_drafter(const std::string& drafter_path);

    // Reset KV cache position to 0
    void reset();

    // Forward a batch of tokens starting at cur_pos; returns argmax next token ID
    // If out_logits != nullptr, copies final row's float[MG_VOCAB] logits.
    uint32_t forward_tokens(const std::vector<uint32_t>& tokens,
                            std::vector<float>* out_logits = nullptr);

    // Layer-by-layer BF16 calibration activation collector (for Apple AMX Hessian GPTQ!)
    void collect_bf16_layer_inputs(
        const std::vector<std::vector<uint32_t>>& seqs,
        const std::function<void(uint32_t layer,
                                 const std::vector<uint16_t>& x_attn,
                                 const std::vector<uint16_t>& x_o,
                                 const std::vector<uint16_t>& x_mlp,
                                 const std::vector<uint16_t>& x_down,
                                 uint32_t tot_rows)>& on_layer);

    // Generate max_new_tokens starting from prompt_tokens.
    // - sample.temperature == 0: 100% lossless bit-exact greedy
    // - sample.temperature > 0:  100% mathematically exact lossless speculative tree sampling (exact target distribution!)
    // - reuse_prefix: reuses exact matching KV & DFlash-2 prefix across multi-turn/agentic turns (up to 225x lower TTFT!)
    // - on_tokens: optional live streaming callback fired after each speculative verify step
    std::vector<uint32_t> generate_greedy(
        const std::vector<uint32_t>& prompt_tokens,
        int max_new_tokens,
        GenStats* stats = nullptr,
        bool ignore_eos = false,
        const std::function<void(const uint32_t*, size_t)>& on_tokens = nullptr,
        bool reuse_prefix = false,
        SampleParams sample = {});

    // True Batched Multi-Slot Speculative Generation (C = 2..8 concurrent independent streams!)
    // Shares a single 16.59 GiB weight pass (M = C * 16) across all C streams per verify step!
    std::vector<std::vector<uint32_t>> generate_batch_greedy(
        const std::vector<std::vector<uint32_t>>& prompts,
        int max_new_tokens,
        BatchStats* stats = nullptr,
        bool ignore_eos = false);

    uint32_t current_pos() const;

private:
    struct Impl;
    Impl* impl_;
};

} // namespace mg
