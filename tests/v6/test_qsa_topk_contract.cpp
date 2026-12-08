#include "qsa_topk_contract.h"
#include <cstdio>
int main() {
    const float neginf = -std::numeric_limits<float>::infinity();
    const std::vector<float> v{neginf,9,8,8,8,7,6};
    size_t ties = 0;
    if (!qf_qsa_topk_contract(v,{3,1,2},&ties) || ties!=3 ||
        !qf_qsa_topk_contract(v,{1,4,3}) ||
        qf_qsa_topk_contract(v,{1,1,4}) || qf_qsa_topk_contract(v,{3,2,4}) ||
        qf_qsa_topk_contract(v,{1,4,5}) || qf_qsa_topk_contract(v,{1,4,0}) ||
        qf_qsa_topk_contract(v,{1,4,99}) || qf_qsa_topk_contract(v,{1,4,-1}) ||
        qf_qsa_topk_contract(v,{}) ||
        qf_qsa_topk_contract({1, std::numeric_limits<float>::quiet_NaN()}, {0})) return 1;
    std::puts("QSA_TOPK_CONTRACT_OK");
}
