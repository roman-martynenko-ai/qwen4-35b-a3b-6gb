#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// CUDA top-k need not order the returned IDs or break cutoff ties identically.
// Enforce membership relative to the actual sorted scores, including every
// strict winner. This does not permit approximate scores or duplicate IDs.
inline bool qf_qsa_topk_contract(const std::vector<float>& scores,
        const std::vector<int32_t>& keys, size_t * cutoff_ties = nullptr) {
    const auto k = keys.size();
    if (!k || k > scores.size()) return false;
    for (float x : scores) if (std::isnan(x) || x == std::numeric_limits<float>::infinity()) return false;
    std::vector<float> order(scores);
    std::nth_element(order.begin(), order.begin() + (k-1), order.end(), [](float lhs,float rhs){return lhs > rhs;});
    const float cutoff = order[k-1];
    if (!std::isfinite(cutoff)) return false;  // fixture provides > k unmasked candidates
    if (cutoff_ties) *cutoff_ties = size_t(std::count(scores.begin(), scores.end(), cutoff));
    std::vector<bool> seen(scores.size());
    for (auto i : keys) {
        if (i < 0 || size_t(i) >= scores.size() || seen[i] || scores[i] < cutoff) return false;
        seen[i] = true;
    }
    for (size_t i = 0; i < scores.size(); i++) if (!seen[i] && scores[i] > cutoff) return false;
    return true;
}
