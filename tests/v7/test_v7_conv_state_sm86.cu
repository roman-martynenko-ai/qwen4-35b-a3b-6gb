#include "qf-v7-gdn-conv-state.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(e) do { const auto r=(e); if(r!=cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#e,cudaGetErrorString(r)); std::exit(2); } } while(0)
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
    if (p.major!=8 || p.minor!=6) { std::fprintf(stderr,"SM86 required\n"); return 2; }
    constexpr int C=8192;
    using U=std::uint32_t;
    std::mt19937 rng(12345);
    std::vector<U> h(3*C), v(C), expected_h(3*C), expected_w(4*C), actual_h(3*C), actual_w(4*C);
    for(auto & x:h) x=rng();
    for(auto & x:v) x=rng();
    h[0]=0x80000000u; h[1]=0x7fc12345u; v[0]=0x7f800000u;
    for(int i=0;i<C;++i) {
        expected_w[4*i]=h[3*i]; expected_w[4*i+1]=h[3*i+1];
        expected_w[4*i+2]=h[3*i+2]; expected_w[4*i+3]=v[i];
        expected_h[3*i]=h[3*i+1]; expected_h[3*i+1]=h[3*i+2]; expected_h[3*i+2]=v[i];
    }
    U * dh=nullptr, * dv=nullptr, * dw=nullptr, * dc=nullptr;
    CK(cudaMalloc(&dh,3*C*sizeof(U))); CK(cudaMalloc(&dv,C*sizeof(U)));
    CK(cudaMalloc(&dw,4*C*sizeof(U))); CK(cudaMalloc(&dc,3*C*sizeof(U)));
    CK(cudaMemcpy(dv,v.data(),C*sizeof(U),cudaMemcpyHostToDevice));
    for (bool in_place:{false,true}) {
        auto * dst=in_place?dh:dc;
        CK(cudaMemcpy(dh,h.data(),3*C*sizeof(U),cudaMemcpyHostToDevice));
        qf_v7_gdn_conv_state<<<32,256>>>(dh,dv,reinterpret_cast<uint4 *>(dw),dst);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(actual_h.data(),dst,3*C*sizeof(U),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(actual_w.data(),dw,4*C*sizeof(U),cudaMemcpyDeviceToHost));
        if(actual_h!=expected_h || actual_w!=expected_w) return 1;
        std::printf("bit exact both outputs: %s\n",in_place?"in-place":"disjoint");
    }
    CK(cudaFree(dh)); CK(cudaFree(dv)); CK(cudaFree(dw)); CK(cudaFree(dc));
}
