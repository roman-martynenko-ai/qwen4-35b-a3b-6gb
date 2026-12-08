// Host state-machine test; no CUDA driver or device needed.
#include "qf-v4-transition.cuh"
#include <array>
#include <cassert>
#include <cstdio>
namespace {
std::array<cudaError_t,16> answers;
unsigned at, sync_called;
cudaError_t sync_answer;
void configure(cudaError_t f, cudaError_t s, cudaError_t b) {
    answers.fill(cudaErrorNotReady);
    answers[0] = f;
    answers[1] = s;
    at = sync_called = 0;
    sync_answer = b;
}
}
extern "C" cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t) {
    assert(at < answers.size());
    return answers[at++];
}
extern "C" cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t) {
    ++sync_called;
    return sync_answer;
}
int main() {
    using route=qf_v4_transition::route;
    using qf_v4_transition::wait_event;
    configure(cudaSuccess,cudaErrorNotReady,cudaErrorNotReady);
    auto r=wait_event(nullptr,1000000,4);
    assert(r.status==cudaSuccess&&r.path==route::ready&&r.queries==1&&sync_called==0);
    configure(cudaErrorNotReady,cudaSuccess,cudaErrorNotReady);
    r=wait_event(nullptr,1000000,4);
    assert(r.status==cudaSuccess&&r.path==route::polled&&r.queries==2&&sync_called==0);
    configure(cudaErrorNotReady,cudaErrorNotReady,cudaSuccess);
    r=wait_event(nullptr,1000000,4);
    assert(r.status==cudaSuccess&&r.path==route::blocked&&r.queries==4&&sync_called==1);
    configure(cudaErrorInvalidResourceHandle,cudaSuccess,cudaSuccess);
    r=wait_event(nullptr,1000000,4);
    assert(r.status==cudaErrorInvalidResourceHandle&&r.queries==1&&sync_called==0);
    configure(cudaErrorNotReady,cudaErrorNotReady,cudaErrorLaunchFailure);
    r=wait_event(nullptr,1000000,1);
    assert(r.status==cudaErrorLaunchFailure&&r.path==route::blocked&&r.queries==1&&sync_called==1);
    configure(cudaErrorNotReady,cudaErrorNotReady,cudaSuccess);
    r=wait_event(nullptr,0,0);
    assert(r.status==cudaSuccess&&r.path==route::blocked&&r.queries==0&&sync_called==1&&at==0);
    std::puts("PASS ready, polled, budget fallback, query and wait errors, stock switch");
}
