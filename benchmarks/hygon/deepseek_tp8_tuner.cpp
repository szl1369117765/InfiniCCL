#include <rccl/rccl.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {
// RCCL v3 tuner ABI. Limit the policy to the rank-local decode collectives
// used by the single-node DeepSeek TP8 configuration.
using Logger = void (*)(int, unsigned long, const char*, int, const char*, ...);
enum Collective : int { AllReduce = 4 };
struct TunerV3 {
    const char* name;
    ncclResult_t (*init)(size_t, size_t, Logger, void**);
    ncclResult_t (*select)(void*, Collective, size_t, int, float**, int, int, int*);
    ncclResult_t (*destroy)(void*);
};

int supported_context;
std::atomic<unsigned> selections{0};

ncclResult_t init(size_t ranks, size_t nodes, Logger, void** context) {
    *context = ranks == 8 && nodes == 1 ? &supported_context : nullptr;
    return ncclSuccess;
}

ncclResult_t select(void* context, Collective collective, size_t bytes, int,
                    float** table, int algorithms, int protocols, int*) {
    const char* enabled = std::getenv("DSV4_TP_TREE_SMALL");
    if (!context || !enabled || enabled[0] != '1' || enabled[1] != '\0' ||
        collective != AllReduce || bytes < 32 * 1024 || bytes > 128 * 1024 ||
        !table || algorithms <= 0 || protocols <= 0) return ncclSuccess;
    // Tree and LL are the first entries of the row-major cost table.
    auto* costs = reinterpret_cast<float*>(table);
    if (!std::isfinite(costs[0]) || costs[0] < 0.0f) return ncclSuccess;
    costs[0] = 0.0f;
    if (selections.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "MODULE70_TUNER_SELECTED bytes=%zu\n", bytes);
    return ncclSuccess;
}

ncclResult_t destroy(void*) { return ncclSuccess; }
} // namespace

extern "C" {
TunerV3 ncclTunerPlugin_v3 = {"dsv4-module70-small-tree", init, select, destroy};
}
