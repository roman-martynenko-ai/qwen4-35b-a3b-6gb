#include "qf-fixed-hot-plan.h"
#include <cassert>
#include <sstream>
#include <cstdio>

int main() {
    std::istringstream sample("12 3\n# profile\n1 255\n12 1 # another slot\n");
    const auto plan = qf_fixed_hot_read(sample, 40, 256);
    assert(plan.size() == 2 && plan.at(12) == std::vector<int>({3,1}));
    std::vector<int32_t> hot, cold;
    qf_fixed_hot_maps(256, plan.at(12), hot, cold);
    for (int e = 0; e < 256; ++e) {
        assert((hot[e] >= 0) != (cold[e] >= 0));
        if (hot[e] >= 0) {
            assert(plan.at(12)[hot[e]] == e);
        } else {
            assert(cold[e] == e);
        }
    }
    for (const auto * invalid : {"0 1\n0 1", "40 3", "4 -1", "4 256", "4 5 junk", "\n # empty", "a 3", ""}) {
        std::istringstream in(invalid);
        try {
            (void)qf_fixed_hot_read(in, 40, 256);
            return 2;
        } catch (const std::runtime_error &) {}
    }
    std::puts("PASS: fixed plan bounds, duplicate/invalid rows, disjoint maps, stable slot order");
}
