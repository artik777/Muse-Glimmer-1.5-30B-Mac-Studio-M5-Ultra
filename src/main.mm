#include "glimmer_model.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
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

static std::vector<std::vector<uint32_t>> parse_batch_ids(const std::string& s, int repeat_c) {
    std::vector<std::vector<uint32_t>> out;
    std::stringstream ss(s);
    std::string seg;
    while (std::getline(ss, seg, ';')) {
        if (!seg.empty()) out.push_back(parse_ids(seg));
    }
    if (out.size() == 1 && repeat_c > 1) {
        auto first = out[0];
        for (int i = 1; i < repeat_c; ++i) out.push_back(first);
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin";
    std::string drafter_path = "";
    std::string shader_dir = "shaders";
    std::string ids_str = "200000";
    int max_tokens = 32;
    int batch_c = 1;
    uint32_t max_ctx = 8192;
    bool ignore_eos = false;
    bool dump_top5 = false;
    bool worker_mode = false;
    mg::SampleParams sample{};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--drafter" && i + 1 < argc) drafter_path = argv[++i];
        else if (a == "--shaders" && i + 1 < argc) shader_dir = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_str = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_c = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) sample.temperature = std::strtof(argv[++i], nullptr);
        else if (a == "--top-p" && i + 1 < argc) sample.top_p = std::strtof(argv[++i], nullptr);
        else if (a == "--top-k" && i + 1 < argc) sample.top_k = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) sample.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--top5") dump_top5 = true;
        else if (a == "--worker") worker_mode = true;
    }

    mg::GlimmerEngine engine;
    if (!engine.init(model_dir, shader_dir, max_ctx)) return 1;
    if (!drafter_path.empty() && !engine.load_drafter(drafter_path)) return 1;

    // Persistent worker mode for zero-cold-start OpenAI HTTP/SSE server (tools/glimmer_server.py)
    // Protocol:
    //   C=1:    "<max_tokens> <ignore_eos:0|1> <id0,id1,...>"  (automatically reuses matching KV prefix!)
    //           -> "RESULT <ttft_ms> <decode_tps> <accept> <cached_toks> <out_id0,out_id1,...>"
    //   Stream: "STREAM <max_tokens> <ignore_eos:0|1> <id0,id1,...>" (live token chunks every ~31 ms!)
    //           -> "CHUNK <id0,id1,...>" (repeated) then "DONE <ttft_ms> <decode_tps> <accept> <cached_toks>"
    //   Batch:  "BATCH <max_tokens> <ignore_eos:0|1> <p0_csv>;<p1_csv>;..."
    //           -> "BATCH_RESULT <C> <prefill_ms> <agg_tps> <slot_tps> <accept> <o0_csv>;<o1_csv>;..."
    if (worker_mode) {
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string first;
            if (!(iss >> first)) { printf("ERROR bad_request\n"); fflush(stdout); continue; }
            if (first == "BATCH") {
                int mt = 256, ie = 0;
                std::string semi_csv;
                if (!(iss >> mt >> ie >> semi_csv)) { printf("ERROR bad_batch_request\n"); fflush(stdout); continue; }
                auto prompts = parse_batch_ids(semi_csv, 1);
                if (prompts.empty()) { printf("ERROR empty_batch\n"); fflush(stdout); continue; }
                engine.reset();
                mg::BatchStats bs{};
                auto outs = engine.generate_batch_greedy(prompts, mt, &bs, ie != 0);
                printf("BATCH_RESULT %d %.2f %.2f %.2f %.2f ",
                       bs.concurrency, bs.prefill_ms, bs.agg_decode_tps, bs.per_slot_tps, bs.mean_accept_per_slot);
                for (size_t s = 0; s < outs.size(); ++s) {
                    if (s) printf(";");
                    for (size_t i = 0; i < outs[s].size(); ++i) printf("%s%u", i ? "," : "", outs[s][i]);
                }
                printf("\n");
                fflush(stdout);
            } else if (first == "STREAM") {
                int mt = 256, ie = 0;
                std::string csv;
                if (!(iss >> mt >> ie >> csv)) { printf("ERROR bad_stream_request\n"); fflush(stdout); continue; }
                auto p = parse_ids(csv);
                mg::GenStats st{};
                auto cb = [](const uint32_t* toks, size_t n) {
                    printf("CHUNK ");
                    for (size_t i = 0; i < n; ++i) printf("%s%u", i ? "," : "", toks[i]);
                    printf("\n");
                    fflush(stdout);
                };
                engine.generate_greedy(p, mt, &st, ie != 0, cb, /*reuse_prefix=*/true);
                printf("DONE %.2f %.2f %.2f %d\n", st.ttft_ms, st.decode_tps, st.mean_accept, st.cached_prefix_tokens);
                fflush(stdout);
            } else {
                int mt = std::atoi(first.c_str());
                int ie = 0;
                std::string csv;
                if (!(iss >> ie >> csv)) { printf("ERROR bad_request\n"); fflush(stdout); continue; }
                auto p = parse_ids(csv);
                mg::GenStats st{};
                auto gen = engine.generate_greedy(p, mt, &st, ie != 0, nullptr, /*reuse_prefix=*/true);
                printf("RESULT %.2f %.2f %.2f %d ", st.ttft_ms, st.decode_tps, st.mean_accept, st.cached_prefix_tokens);
                for (size_t i = 0; i < gen.size(); ++i) printf("%s%u", i ? "," : "", gen[i]);
                printf("\n");
                fflush(stdout);
            }
        }
        return 0;
    }

    if (batch_c > 1 || ids_str.find(';') != std::string::npos) {
        auto prompts = parse_batch_ids(ids_str, batch_c);
        mg::BatchStats bs{};
        auto outs = engine.generate_batch_greedy(prompts, max_tokens, &bs, ignore_eos);
        printf("\n=== Batch Result (C=%d) ===\n", bs.concurrency);
        printf("Prompts: %d tot tok | Prefill: %.1f ms (%.1f tok/s) | Agg Decode: %.2f tok/s (%.2f tok/s/slot | %d tok | steps=%d | accept=%.2f/slot)\n",
               bs.total_prompt_tokens, bs.prefill_ms, bs.prefill_tps, bs.agg_decode_tps, bs.per_slot_tps,
               bs.total_gen_tokens, bs.spec_steps, bs.mean_accept_per_slot);
        for (int s = 0; s < (int)outs.size(); ++s) {
            printf("Slot %d IDs:", s);
            for (uint32_t id : outs[s]) printf(" %u", id);
            printf("\n");
        }
        return 0;
    }

    auto prompt = parse_ids(ids_str);
    if (dump_top5) {
        std::vector<float> logits;
        uint32_t top1 = engine.forward_tokens(prompt, &logits);
        printf("Top-1 token: %u (logit=%.5f)\n", top1, logits[top1]);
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
    auto gen = engine.generate_greedy(prompt, max_tokens, &st, ignore_eos, nullptr, false, sample);
    printf("\n=== Result ===\n");
    printf("Prompt: %d tok | TTFT: %.1f ms | Prefill: %.1f tok/s | Decode: %.2f tok/s (%d tok | steps=%d | accept=%.2f tok/step)\n",
           st.prompt_tokens, st.ttft_ms, st.prefill_tps, st.decode_tps, st.gen_tokens, st.spec_steps, st.mean_accept);
    printf("Generated IDs:");
    for (uint32_t id : gen) printf(" %u", id);
    printf("\n");
    return 0;
}
