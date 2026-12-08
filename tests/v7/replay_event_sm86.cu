// CUDA runtime smoke for timing-enabled external event nodes, not model evidence.
#include <cuda_runtime.h>
#include <cstdio>
#define CK(x) do { cudaError_t e=(x); if (e != cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e)); return 1; } } while(0)
__global__ void advance(unsigned * count, unsigned delta) {
    unsigned long long t=clock64();
    while (clock64()-t < 100000) {}
    *count += delta;
}
int main() {
    int devices=0;
    auto find = cudaGetDeviceCount(&devices);
    if (find!=cudaSuccess || devices<1) {
        std::fprintf(stderr,"SKIP: no usable CUDA device (%s)\n",cudaGetErrorString(find)); return 77;
    }
    cudaStream_t s;
    cudaEvent_t g0,g1,s0,s1,tail;
    cudaGraph_t g;
    cudaGraphExec_t exec;
    unsigned * count, n=0;
    CK(cudaStreamCreate(&s));
    CK(cudaMalloc(&count,sizeof(*count)));
    CK(cudaMemsetAsync(count,0,sizeof(*count),s));
    CK(cudaEventCreate(&g0)); CK(cudaEventCreate(&g1));
    CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1));
    CK(cudaEventCreateWithFlags(&tail,cudaEventDisableTiming));
    CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeRelaxed));
    CK(cudaEventRecordWithFlags(s0,s,cudaEventRecordExternal));
    advance<<<1,1,0,s>>>(count,1);
    CK(cudaEventRecordWithFlags(g0,s,cudaEventRecordExternal));
    advance<<<1,1,0,s>>>(count,2);
    CK(cudaEventRecordWithFlags(g1,s,cudaEventRecordExternal));
    advance<<<1,1,0,s>>>(count,4);
    CK(cudaEventRecordWithFlags(s1,s,cudaEventRecordExternal));
    CK(cudaStreamEndCapture(s,&g));
    CK(cudaGraphInstantiate(&exec,g,nullptr,nullptr,0));
    CK(cudaGraphDestroy(g));
    for (unsigned i=1;i<=8;++i) {
        CK(cudaGraphLaunch(exec,s));
        CK(cudaEventRecord(tail,s));
        CK(cudaEventSynchronize(tail));
        float op,split,prefix,suffix;
        CK(cudaEventElapsedTime(&op,g0,g1)); CK(cudaEventElapsedTime(&split,s0,s1));
        CK(cudaMemcpy(&n,count,sizeof(n),cudaMemcpyDeviceToHost));
        CK(cudaEventElapsedTime(&prefix,s0,g0)); CK(cudaEventElapsedTime(&suffix,g1,s1));
        const float error = split-(prefix+op+suffix);
        if (n!=7*i || !(op>0 && prefix>0 && suffix>0 && error>-0.003f && error<0.003f)) return 2;
        std::printf("replay=%u split_gpu_us=%.3f prefix_mixed_us=%.3f op_gpu_us=%.3f suffix_mixed_us=%.3f\n",i,1000*split,1000*prefix,1000*op,1000*suffix);
    }
    CK(cudaStreamDestroy(s));
    CK(cudaEventSynchronize(tail));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaEventDestroy(g0)); CK(cudaEventDestroy(g1));
    CK(cudaEventDestroy(tail)); CK(cudaEventDestroy(s0)); CK(cudaEventDestroy(s1)); CK(cudaFree(count)); return 0;
}
