#include "glimmer_model.hpp"
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

static std::vector<uint32_t> parse_ids(const std::string& s) {
    std::vector<uint32_t> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) ids.push_back((uint32_t)std::stoul(item));
    }
    return ids;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin";
    std::string drafter_path = "";
    std::string shader_dir = "shaders";
    std::string ids_str = "200000";
    int max_tokens = 32;
    uint32_t max_ctx = 8192;
    bool ignore_eos = false;
    bool dump_top5 = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--drafter" && i + 1 < argc) drafter_path = argv[++i];
        else if (a == "--shaders" && i + 1 < argc) shader_dir = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_str = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--top5") dump_top5 = true;
    }

    auto prompt = parse_ids(ids_str);
    mg::GlimmerEngine engine;
    if (!engine.init(model_dir, shader_dir, max_ctx)) return 1;
    if (!drafter_path.empty() && !engine.load_drafter(drafter_path)) return 1;

    if (dump_top5) {
        std::vector<float> logits;
        uint32_t top1 = engine.forward_tokens(prompt, &logits);
        printf("Top-1 token: %u (logit=%.5f)\n", top1, logits[top1]);
        // Find top-5
        std::vector<std::pair<float, uint32_t>> best;
        for (uint32_t v = 0; v < (uint32_t)logits.size(); ++v) {
            if (best.size() < 5 || logits[v] > best.back().first) {
                best.push_back({logits[v], v});
                std::sort(best.begin(), best.end(), [](auto& x, auto& y){ return x.first > y.first; });
                if (best.size() > 5) best.pop_back();
            }
        }
        printf("Top-5 logits:\n");
        for (auto& [val, id] : best) printf("  id=%6u  logit=%.6f\n", id, val);
        return 0;
    }

    mg::GenStats st{};
    auto gen = engine.generate_greedy(prompt, max_tokens, &st, ignore_eos);
    printf("\n=== Result ===\n");
    printf("Prompt: %d tok | TTFT: %.1f ms | Prefill: %.1f tok/s | Decode: %.2f tok/s (%d tok | steps=%d | accept=%.2f tok/step)\n",
           st.prompt_tokens, st.ttft_ms, st.prefill_tps, st.decode_tps, st.gen_tokens, st.spec_steps, st.mean_accept);
    printf("Generated IDs:");
    for (uint32_t id : gen) printf(" %u", id);
    printf("\n");
    return 0;
}
