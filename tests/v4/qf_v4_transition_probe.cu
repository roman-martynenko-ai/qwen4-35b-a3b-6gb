#include "qf-v4-transition.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(expr) do { auto e = (expr); if (e != cudaSuccess) { \
    fprintf(stderr,"%s: %s\n", #expr, cudaGetErrorString(e)); exit(2); } } while (0)

using clock_cpu = std::chrono::steady_clock;

// Fixed, terminating arithmetic; does not wait for any flag or host action.
__global__ void queued_work(unsigned * sink, int rounds) {
    unsigned x = threadIdx.x + 33u*blockIdx.x;
    for (int i = 0; i < rounds; ++i) {
        x = (x ^ (x >> 9))*747796405u + 2891336453u;
    }
    sink[blockIdx.x*blockDim.x + threadIdx.x] = x;
}

struct samples {
    std::vector<double> enqueue, wait, host_total, gpu_pre, gpu_d2h;
    unsigned ready = 0, polled = 0, blocked = 0, query_count = 0;
};
double delta(clock_cpu::time_point a, clock_cpu::time_point b) {
    return std::chrono::duration<double,std::micro>(b-a).count();
}
void report(const char * key, std::vector<double> & x) {
    std::sort(x.begin(),x.end());
    printf(" %s_us_p50=%.3f %s_us_p95=%.3f",key,x[x.size()/2],key,x[(x.size()*95)/100]);
}

int main(int argc, char ** argv) {
    const int batches = argc == 2 ? std::atoi(argv[1]) : 20;
    if (batches < 1 || batches > 1000 || argc > 2) {
        fprintf(stderr,"usage: %s [batches; 40 transitions per batch]\n",argv[0]); return 2;
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop,0));
    if (prop.major != 8 || prop.minor != 6) {
        fprintf(stderr,"SM86 needed; detected %d.%d\n",prop.major,prop.minor); return 2;
    }
    CK(cudaSetDevice(0));
    CK(cudaFree(nullptr)); // exclude CUDA context startup
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t start, before_copy, after_copy, fence;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&before_copy)); CK(cudaEventCreate(&after_copy));
    CK(cudaEventCreateWithFlags(&fence,cudaEventDisableTiming));
    unsigned * dev = nullptr, * host = nullptr, * scratch = nullptr;
    constexpr int payload_words = 2048, id_words = 8, words = payload_words + id_words;
    CK(cudaMalloc(&dev,words*sizeof(unsigned)));
    CK(cudaMalloc(&scratch,32*128*sizeof(unsigned)));
    CK(cudaMallocHost(&host,words*sizeof(unsigned)));
    CK(cudaMemsetAsync(dev,0x53,words*sizeof(unsigned),stream));
    CK(cudaStreamSynchronize(stream));
    printf("dev=%s sm=%d.%d transitions/mode=%d activation_D2H_B=%zu ids_D2H_B=%zu\n",
        prop.name,prop.major,prop.minor,batches*40,payload_words*sizeof(unsigned),id_words*sizeof(unsigned));

    enum class regime { ready, d2h, queued_short, queued_long };
    for (auto reg : {regime::ready, regime::d2h, regime::queued_short, regime::queued_long}) {
        for (bool timing : {false,true}) {
            if (timing && reg == regime::ready) continue;
            samples out[2];
            for (int batch = -1; batch < batches; ++batch) {
                for (int turns = 0; turns < 40; ++turns) {
                    for (int phase = 0; phase < 2; ++phase) {
                        const int mode = (phase ^ (turns & 1));
                        host[0]=host[payload_words-1]=host[payload_words]=host[words-1]=0;
                        if (reg == regime::ready) {
                            CK(cudaEventRecord(fence,stream));
                            CK(cudaEventSynchronize(fence));
                        }
                        const auto t0=clock_cpu::now();
                        if (reg != regime::ready) {
                            if (timing) CK(cudaEventRecord(start,stream));
                            if (reg == regime::queued_short || reg == regime::queued_long) {
                                queued_work<<<32,128,0,stream>>>(scratch,reg == regime::queued_short ? 96 : 2048);
                                CK(cudaGetLastError());
                            }
                            if (timing) CK(cudaEventRecord(before_copy,stream));
                            CK(cudaMemcpyAsync(host,dev,payload_words*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
                            CK(cudaMemcpyAsync(host+payload_words,dev+payload_words,id_words*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
                            if (timing) CK(cudaEventRecord(after_copy,stream));
                            CK(cudaEventRecord(fence,stream));
                        }
                        const auto t1=clock_cpu::now();
                        const auto r=mode ? qf_v4_transition::wait_event(fence) : qf_v4_transition::wait_event(fence,0,0);
                        const auto t2=clock_cpu::now();
                        CK(r.status);
                        if (reg != regime::ready && (host[0] != 0x53535353u || host[payload_words-1] != 0x53535353u ||
                                host[payload_words] != 0x53535353u || host[words-1] != 0x53535353u)) {
                            fprintf(stderr,"completion fence returned before payload was visible\n"); return 1;
                        }
                        if (batch < 0) continue;
                        auto & x=out[mode];
                        x.enqueue.push_back(delta(t0,t1));
                        x.wait.push_back(delta(t1,t2));
                        x.host_total.push_back(delta(t0,t2));
                        x.ready += r.path == qf_v4_transition::route::ready;
                        x.polled += r.path == qf_v4_transition::route::polled;
                        x.blocked += r.path == qf_v4_transition::route::blocked;
                        x.query_count += r.queries;
                        if (timing) {
                            float pre_ms=0.0f, copy_ms=0.0f;
                            CK(cudaEventElapsedTime(&pre_ms,start,before_copy));
                            CK(cudaEventElapsedTime(&copy_ms,before_copy,after_copy));
                            x.gpu_pre.push_back(pre_ms*1000.0);
                            x.gpu_d2h.push_back(copy_ms*1000.0);
                        }
                    }
                }
            }
            const char * names[]{"idle_ready","D2H_only","queued_short","queued_long"};
            for (int mode=0; mode<2; ++mode) {
                auto & x=out[mode];
                printf("%s mode=%s instrumented=%d",names[static_cast<int>(reg)],mode?"bounded_poll":"stock_sync",timing);
                report("enqueue_host",x.enqueue); report("wait_host",x.wait); report("total_host",x.host_total);
                if (timing) { report("pre_window_gpu",x.gpu_pre); report("copy_window_gpu",x.gpu_d2h); }
                printf(" ready=%u polled=%u sync_api_calls=%u mean_queries=%.2f\n",
                    x.ready,x.polled,x.blocked,double(x.query_count)/x.wait.size());
            }
        }
    }
    CK(cudaEventDestroy(fence)); CK(cudaEventDestroy(after_copy));
    CK(cudaEventDestroy(before_copy)); CK(cudaEventDestroy(start));
    CK(cudaStreamDestroy(stream)); CK(cudaFreeHost(host)); CK(cudaFree(scratch)); CK(cudaFree(dev));
    return 0;
}
