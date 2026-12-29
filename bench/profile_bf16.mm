#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/glimmer_model.hpp"
#include <chrono>
#include <cstdio>

int main() {
    mg::GlimmerEngine eng;
    std::string home = getenv("HOME") ? getenv("HOME") : ".";
    if (!eng.init(home + "/models/Muse-Glimmer-1.5-30B-DERISKED", "shaders", 4096)) return 1;

    std::vector<uint32_t> prompt(128, 1000);
    prompt[0] = 200000;
    for (int round = 1; round <= 3; ++round) {
        eng.reset();
        mg::GenStats st{};
        eng.generate_greedy(prompt, 16, &st, true);
        printf("Round %d: TTFT=%.1f ms (Prefill=%.1f tok/s) | Decode=%.2f tok/s\n",
               round, st.ttft_ms, st.prefill_tps, st.decode_tps);
    }
    return 0;
}
