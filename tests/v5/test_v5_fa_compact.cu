#include "qf-v5-fa-compact.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <vector>

// Standalone probe, no import of CUDA backend's private symbols.
bool ggml_cuda_kernel_can_use_pdl(const void *) { return false; }
void ggml_cuda_error(const char * expr, const char *, const char * file, int line, const char * msg) {
    std::fprintf(stderr, "%s:%d %s: %s\n", file, line, expr, msg);
    std::exit(2);
}

static void field(int n, int cap) {
    const int tiles = (n + QF_V5_FA_TILE - 1) / QF_V5_FA_TILE;
    half * mask = nullptr;
    int * buf = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaMalloc(&mask, n*sizeof(half)));
    CUDA_CHECK(cudaMalloc(&buf, (tiles*(QF_V5_FA_TILE+1) + cap + 1)*sizeof(int)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    qf_v5_fa_compact_launch(mask,n,cap,buf,buf+cap,buf+cap+1,stream);
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> values(n, -inf);
    std::vector<half> data(n);
    std::vector<int> out(cap+1);
    for (int trial=0; trial<9; ++trial) {
        std::fill(values.begin(), values.end(), -inf);
        if (trial == 1 || trial == 2 || trial == 3 || trial == 4) {
            const int picks = trial == 2 ? cap : trial == 3 ? cap+1 : trial == 4 ? n : 1509;
            for (int k=0;k<picks;++k) {
                const int i = int((int64_t(k)*n)/picks);
                values[(i + (trial==1 ? 11 : 0)) % n] = k%2 ? 0.0f : -0.125f;
            }
        } else if (trial == 5) {
            values[n-1] = nan;
        } else if (trial == 6) {
            values[0] = inf; values[n/3] = 0.0f;
        } else if (trial == 7) {
            values[4095] = 0.0f; values[4096] = -0.0f; values[n-1] = 65504.0f;
        } else if (trial == 8) {
            values[n-2] = 0.0000000596046448f;
        }
        bool invalid = false;
        std::vector<int> ref;
        for (int i=0;i<n;++i) {
            data[i] = __float2half(values[i]);
            const float value = __half2float(data[i]);
            if (std::isfinite(value)) ref.push_back(i);
            else invalid |= value != -inf;
        }
        const int count = invalid || ref.size() > size_t(cap) ? -1 : int(ref.size());
        CUDA_CHECK(cudaMemcpyAsync(mask,data.data(),n*sizeof(half),cudaMemcpyHostToDevice,stream));
        CUDA_CHECK(cudaGraphLaunch(exec,stream));
        CUDA_CHECK(cudaMemcpyAsync(out.data(),buf,(cap+1)*sizeof(int),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_ASSERT(out[cap]==count);
        for (int i=0;i<cap;++i) GGML_ASSERT(out[i] == (i<count ? ref[i] : -1));
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(mask));
    CUDA_CHECK(cudaFree(buf));
}
int main() {
    field(65536,4096); field(122825,4096); field(131072,2048);
    std::puts("PASS tiled V5 mask compaction: 27 graph replay cases, ordered rows and dense fallback");
}
