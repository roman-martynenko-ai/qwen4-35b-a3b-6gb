#include "qf-request-bank.h"

#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <vector>

int main() {
    using b = qf_request_bank;
    using r = qf_request_bank_result;
    assert(qf_request_bank_parse(nullptr, 4096, 1, 1048576) == 4096);
    assert(qf_request_bank_parse("1048576", 0, 1, 1048576) == 1048576);
    for (auto bad : {"0","-4","", " 850","850 ", "1048577","99999999999999999999"}) {
        assert(qf_request_bank_parse(bad, 0, 1, 1048576) == 0);
    }
    assert(qf_request_bank_parse("850", 0, 640, 6144) == 850);
    assert(qf_request_bank_pick(2048, 512, 4096) == b::short_plan);
    assert(qf_request_bank_pick(3584, 512, 4096) == b::short_plan);
    assert(qf_request_bank_pick(3585, 512, 4096) == b::long_plan);
    assert(qf_request_bank_pick(2048, -1, 4096) == b::short_plan);
    assert(qf_request_bank_pick(8192, -1, 4096) == b::long_plan);
    assert(qf_request_bank_pick(std::numeric_limits<uint32_t>::max(),
                std::numeric_limits<int32_t>::max(), 4096) == b::long_plan);

    // -1 is drain/invalidate/release; no install can run while an old bank or
    // failed attempt is resident, including failure during reservation.
    auto check = [](b before, b requested, std::vector<bool> drain_ok,
                    std::vector<bool> install_ok, r expected, std::initializer_list<int> sequence) {
        std::vector<int> actions;
        size_t nd = 0, ni = 0;
        bool live = before != b::stock;
        auto discard = [&]() {
            actions.push_back(-1);
            const bool ok = drain_ok.at(nd++);
            if (ok) live = false;
            return ok;
        };
        auto install = [&](b mode) {
            assert(!live);
            actions.push_back(int(mode));
            live = true; // even reserve failure may leave allocated/captured resources
            return install_ok.at(ni++);
        };
        assert(qf_request_bank_transition(before, requested, discard, install) == expected);
        assert(actions == std::vector<int>(sequence));
        assert(nd == drain_ok.size() && ni == install_ok.size());
    };
    check(b::short_plan,b::long_plan,{true},{true},r::active,{-1,1});
    check(b::long_plan,b::short_plan,{true},{true},r::active,{-1,0});
    check(b::short_plan,b::long_plan,{true,true},{false,true},r::rolled_back,{-1,1,-1,0});
    check(b::long_plan,b::short_plan,{true,true,true},{false,false,true},r::stock,{-1,0,-1,1,-1,2});
    check(b::stock,b::long_plan,{true,true},{false,true},r::stock,{-1,1,-1,2});
    check(b::short_plan,b::long_plan,{false},{},r::failed,{-1});
    check(b::short_plan,b::long_plan,{true,false},{false},r::failed,{-1,1,-1});
    check(b::stock,b::long_plan,{true,true},{false,false},r::failed,{-1,1,-1,2});
    std::puts("PASS: request extent, demotion and no-double-bank rollback/fail-closed order");
}
