#include "qf-fixed-hot-reserve.h"
#include <cassert>
#include <iostream>

int main() {
    using namespace qf_hot_reserve;
    const std::string key = fingerprint({"file", "size", "6143", "131072"});
    const std::string profile(64, 'a');
    const std::string prefix = "QF_HOT_RESERVE_V1\nkey " + key + "\nprofile " + profile + "\n";
    assert(key.size() == 16 && key != fingerprint({"files", "ize", "6143", "131072"}));
    const auto test = [&](const std::string & data, bool lower = false, unsigned budget = 1400) {
        return pick(data, key, profile, 6143, 131072, budget, lower);
    };
    auto parse = [&](unsigned growth, unsigned depth, const std::string & id, unsigned bank, unsigned low) {
        const auto start = low + growth + bank;
        return "run " + id + " " + std::to_string(start) + " " + std::to_string(low) + " " +
            std::to_string(depth) + " 64 " + std::to_string(bank) + "\n";
    };
    const auto baselines = [&](unsigned growth, unsigned depth) {
        return parse(growth, depth, "b1", 0, 1550) + parse(growth - 5, depth, "b2", 0, 1600) +
            parse(growth - 12, depth, "b3", 0, 1700);
    };
    const auto b = baselines(240, 131008);
    const auto h = parse(220, 131008, "h1", 1392, 700) + parse(210, 131008, "h2", 1392, 710) +
        parse(270, 131008, "h3", 1392, 720);

    // Non-decreasing reserves and the cold stock fallback.
    auto d = test(prefix + baselines(850, 131008));
    assert(d.measured && d.reserve_mib == 1490);
    assert(!test(prefix + b).measured);
    assert(!test(prefix + b, true).measured);
    assert(!test(prefix + b + parse(220, 131008, "h1", 1392, 700), true).measured);
    assert(!test(prefix + b + h).measured);
    d = test(prefix + b + h, true);
    assert(d.measured && d.reserve_mib == 910);
    assert(!test(prefix + b + h, true, 1434).measured);  // allocation coverage missing
    assert(!test(prefix + baselines(1100, 12000) + h, true).measured);
    assert(!test(prefix + baselines(1100, 12000)).measured);
    assert(!test(prefix + baselines(1100, 122355)).measured);  // 122K is not 128K
    assert(!test(prefix + baselines(1100, 130900)).measured);  // did not reach full occupancy

    assert(!test("").measured);
    assert(!test(std::string(max_file_bytes + 1, 'x')).measured);
    assert(!test(prefix + b + parse(240, 131008, "b1", 0, 1550), true).measured); // duplicate
    assert(!test(prefix + b + "run bad 8000 5200 131008 64 0\n").measured);
    assert(!test(prefix + b + "run bad 2000 2200 131008 64 0\n").measured);
    assert(!test(prefix + b + "run bad 2000 1700 131008 64 900\n").measured);
    assert(!test(prefix + b + "run bad 2000 1700 131008 64 -1\n").measured);
    assert(!test(prefix + b + "run bad 2000 1700 131008 64 0 trailing\n").measured);
    assert(!pick(prefix + b + h, key, std::string(64, 'b'), 6143, 131072, 1400, true).measured);
    assert(!pick(prefix + b + h, key, profile, 6143, 262144, 1400, true).measured);
    assert(!pick(prefix + b + h, "", profile, 6143, 131072, 1400, true).measured);
    assert(!pick(prefix + b + h, key, profile, 6143, 131072, 1500, true).measured);
    auto crlf = prefix + b + h;
    for (size_t i = 0; (i = crlf.find('\n', i)) != std::string::npos; i += 2) crlf.insert(i, 1, '\r');
    assert(test(crlf, true).reserve_mib == 910);
    std::cout << "PASS: exact profile, guarded lowering, short/missing/duplicate/corrupt fallback and CRLF\n";
}
