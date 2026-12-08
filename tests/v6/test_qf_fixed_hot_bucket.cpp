#include "llama-graph.h"
#include "qf-fixed-hot-plan.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <limits>

int main(int argc, char ** argv) {
    using b = qf_fixed_hot_bucket;
    assert(qf_fixed_hot_parse_max_short(nullptr) == 4096);
    assert(qf_fixed_hot_parse_max_short("1048576") == 1048576);
    for (const char * bad : {"0", "", " 4096", "-1", "1048577", "1x", "9999999999999999999"}) {
        bool rejected = false;
        try { (void) qf_fixed_hot_parse_max_short(bad); } catch (const std::runtime_error &) { rejected = true; }
        assert(rejected);
    }
    const int32_t pos0 = 0, pos_hi = 4095, pos_after = 4096, pos_bad = -1;
    const int32_t pos_max = std::numeric_limits<int32_t>::max();
    assert(qf_fixed_hot_select_bucket(0, false, 512, 0, 0, nullptr) == b::normal);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 1, &pos0) == b::short_context);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 1, &pos_hi) == b::short_context);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 1, &pos_after) == b::normal);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 1, &pos_max) == b::normal);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 1, &pos_bad) == b::stock);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 1, nullptr) == b::stock);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 2, 1, &pos0) == b::stock);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 3, &pos0) == b::stock);
    // The actual Qwen4Exp model uses IMRoPE, i.e. four positions per text token.
    const int32_t imrope_short[4] = {4095, 99999, 4, 18};
    const int32_t imrope_long[4] = {4096, 0, 0, 0};
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 4, imrope_short) == b::short_context);
    assert(qf_fixed_hot_select_bucket(4096, true, 1, 1, 4, imrope_long) == b::normal);
    assert(qf_fixed_hot_select_bucket(4096, true, 512, 1, 1, &pos0) == b::stock);
    assert(qf_fixed_hot_select_bucket(4096, false, 1, 1, 1, &pos0) == b::stock);

    // Exercise the actual graph cache predicate, not a duplicate in the test.
    llm_graph_params a{}, z{};
    a.ubatch.n_tokens = z.ubatch.n_tokens = 1;
    a.fixed_hot_bucket = b::short_context;
    z.fixed_hot_bucket = b::short_context;
    assert(a.allow_reuse(z));
    z.fixed_hot_bucket = b::normal;
    assert(!a.allow_reuse(z));
    z.fixed_hot_bucket = b::stock;
    assert(!a.allow_reuse(z));

    // Deliberately reversed short-plan order and partial/no intersection.
    const qf_fixed_hot_slots resident{{0,{7,1,2}},{1,{3}}};
    const qf_fixed_hot_slots requested{{0,{2,7,6}},{1,{4}},{2,{1}}};
    size_t mapped, missing;
    const auto m = qf_fixed_hot_build_short_maps(8, resident, requested, mapped, missing);
    assert(mapped == 2 && missing == 3 && m.size() == 1);
    assert(m.at(0).hot[7] == 0 && m.at(0).hot[2] == 2);
    assert(m.at(0).hot[1] == -1 && m.at(0).cold[1] == 1);
    assert(m.at(0).cold[7] == -1 && m.at(0).cold[2] == -1);
    // Route sequence does not change. Each original ID is served once,
    // with cold using the original ID and hot using a stable bank index.
    for (int e : {2, 6, 1, 7, 4, 3, 0, 5}) {
        const auto & l = m.at(0);
        assert((l.hot[e] < 0) != (l.cold[e] < 0));
        assert(l.hot[e] < 0 ? l.cold[e] == e : resident.at(0).at(l.hot[e]) == e);
    }
    if (argc == 3) {
        std::ifstream long_file(argv[1]), short_file(argv[2]);
        const auto full = qf_fixed_hot_read(long_file, 40, 256);
        const auto short_plan = qf_fixed_hot_read(short_file, 40, 256);
        const auto maps = qf_fixed_hot_build_short_maps(256, full, short_plan, mapped, missing);
        assert(mapped == 702 && missing == 0 && maps.size() == 40);
        for (const auto & entry : full) {
            const auto & l = maps.at(entry.first);
            for (int e = 0; e < 256; ++e) {
                assert((l.hot[e] < 0) != (l.cold[e] < 0));
                assert(l.hot[e] < 0 ? l.cold[e] == e : entry.second.at(l.hot[e]) == e);
            }
        }
    }
    std::puts("PASS: context boundary, graph-reuse key, immutable route slots and packaged subset");
}
