// The exact V5 dispatcher is reached via the CUDA GGML backend. Run twice in
// fresh processes (V5 disabled/enabled), compare emitted raw F32 snapshots.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define REQ(expr) do { if (!(expr)) { fprintf(stderr,"failed: %s\n",#expr); exit(1); } } while(0)

// Probe links only the common GGML libraries; use CUDA from the fresh bundle.
static ggml_backend_t load_cuda() {
#ifdef _WIN32
    const char * module = "./ggml-cuda.dll";
#else
    const char * module = "./libggml-cuda.so";
#endif
    if (!ggml_backend_load(module)) return nullptr;
    return ggml_backend_init_by_name("CUDA0", nullptr);
}

int main(int argc,char ** argv) {
    REQ(argc==2);
    auto be=load_cuda(); REQ(be);
    constexpr int D=128,H=32,QH=16,N=D*H,S=D*D*H,STEPS=16;
    auto * ctx=ggml_init({1024*1024,nullptr,true}); REQ(ctx);
    auto f32=[&](int a,int b=1) { return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,a,b,1,1); };
    auto * q=f32(D,QH), *k=f32(D,QH), *v=f32(D,H), *gate=f32(1,H), *beta=f32(1,H);
    auto * backing=f32(S);
    auto * state=ggml_view_4d(ctx,backing,D,D,H,1,D*4,D*D*4,S*4,0);
    auto * st=ggml_view_2d(ctx,backing,S,1,S*4,0);
    auto * zbase=f32(N,2);
    auto * z=ggml_view_4d(ctx,zbase,D,H,1,1,D*4,N*4,N*4,0);
    auto * w=f32(D);
    auto * out=ggml_gated_delta_net_ext(ctx,q,k,v,gate,beta,state,nullptr,nullptr,nullptr,nullptr,false);
    auto * raw=ggml_view_4d(ctx,out,D,H,1,1,D*4,N*4,N*4,0);
    auto * snap=ggml_view_4d(ctx,out,D,D,H,1,D*4,D*D*4,N*4,N*4);
    auto * cpy=ggml_cpy(ctx,snap,st);
    auto * y=ggml_mul(ctx,ggml_mul(ctx,ggml_rms_norm(ctx,raw,1e-5f),w),ggml_sigmoid(ctx,z));
    ggml_set_name(out,"test-v5-gdn");
    auto * gf=ggml_new_graph(ctx);
    ggml_build_forward_expand(gf,cpy);
    ggml_build_forward_expand(gf,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,be); REQ(buf);
    std::mt19937 rng(183235u);
    std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    auto set=[&](ggml_tensor * t,float center,float radius) {
        std::vector<float> data(ggml_nelements(t));
        for (float & x:data) x=center+radius*dist(rng);
        ggml_backend_tensor_set(t,data.data(),0,data.size()*sizeof(float));
    };
    set(backing,0.0f,0.02f); set(w,1.0f,0.2f);
    auto * file=fopen(argv[1],"wb"); REQ(file);
    std::vector<float> att(N), cache(S);
    for(int step=0;step<STEPS;++step) {
        set(q,0,0.09f); set(k,0,0.09f); set(v,0,0.14f);
        set(gate,-0.06f,0.03f); set(beta,0.45f,0.07f); set(zbase,0,0.8f);
        REQ(ggml_backend_graph_compute(be,gf)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y,att.data(),0,N*sizeof(float));
        ggml_backend_tensor_get(backing,cache.data(),0,S*sizeof(float));
        REQ(fwrite(att.data(),sizeof(float),N,file)==N);
        REQ(fwrite(cache.data(),sizeof(float),S,file)==S);
    }
    REQ(fclose(file)==0);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
}
