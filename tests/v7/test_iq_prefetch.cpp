#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <algorithm>
#include <utility>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool x, const char * reason) { if (!x) { std::fprintf(stderr, "FAIL %s\n", reason); std::exit(1); } }
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define DECL_FN(name) static decltype(&name) use_##name
DECL_FN(ggml_graph_plan);
DECL_FN(ggml_graph_compute);
DECL_FN(ggml_threadpool_new);
DECL_FN(ggml_threadpool_free);
DECL_FN(ggml_cpu_has_avx512);
DECL_FN(ggml_cpu_init);
static void load_cpu_module() {
    const char * dll = std::getenv("QF_CPU_FIXTURE_DLL");
    auto mod = LoadLibraryA(dll ? dll : "ggml-cpu.dll");
    require(mod != nullptr, "load QF_CPU_FIXTURE_DLL");
#define LOAD_FN(name) use_##name = reinterpret_cast<decltype(&name)>(GetProcAddress(mod, #name)); require(use_##name != nullptr, #name)
    LOAD_FN(ggml_graph_plan);
    LOAD_FN(ggml_graph_compute);
    LOAD_FN(ggml_threadpool_new);
    LOAD_FN(ggml_threadpool_free);
    LOAD_FN(ggml_cpu_has_avx512);
    LOAD_FN(ggml_cpu_init);
#undef LOAD_FN
}
#define CPU_(name) use_##name
#else
static void load_cpu_module() {}
#define CPU_(name) name
#endif

static int rng(uint32_t & s) { s ^= s<<13; s ^= s>>17; s ^= s<<5; return int(s & 2047)-1024; }
static FILE * dump;
static void dump_data(const std::vector<float> & data) {
    if (dump) require(fwrite(data.data(), sizeof(float), data.size(), dump) == data.size(), "write outputs");
}

static uint64_t hash(uint64_t h, const void * p, size_t n) {
    auto * b = static_cast<const unsigned char *>(p);
    for (size_t i=0;i<n;++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static void one(const char * name, ggml_type ty, int k, int m, int cols, int threads, int iter, bool no_cache, bool dup, bool scaled, bool ref, int tokens = 1) {
    const char * only = std::getenv("QF_CPU_FIXTURE_CASE");
    if (only && std::strcmp(only, name) != 0) return;
    auto * c = ggml_init({ ggml_tensor_overhead()*13 + ggml_graph_overhead_custom(16, false), nullptr, true });
    auto * w = ggml_new_tensor_3d(c, ty, k, m, 256);
    auto * a = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, cols, tokens);
    auto * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 8, tokens);
    auto * scale = scaled ? ggml_new_tensor_1d(c, GGML_TYPE_F32, 1) : nullptr;
    auto * y = scaled ? ggml_mul_mat_id_ext(c,w,a,ids,scale,nullptr) : ggml_mul_mat_id(c,w,a,ids);
    auto * g = ggml_new_graph_custom(c, 16, false);
    ggml_build_forward_expand(g, y);
    const char * bank_arg = std::getenv("QF_CPU_FIXTURE_BANKS");
    const int banks = bank_arg ? std::atoi(bank_arg) : 1;
    require(banks > 0 && banks <= 24, "banks 1..24");
    const size_t bank_bytes = ggml_nbytes(w);
    std::vector<uint8_t> wd(bank_bytes * banks);
    std::vector<float> xd(k*cols*tokens), yd(m*8*tokens), src(k*16), imat(k, 1.0f);
    int32_t id[16] = {5,31,77,103,115,179,212,253, 115,179,212,253,5,31,77,103};
    if (no_cache) { id[1] = -1; id[5] = -1; }
    if (dup) { id[5] = id[2]; }
    float sc = -0.75f;
    w->data=wd.data(); a->data=xd.data(); ids->data=id; y->data=yd.data(); if (scale) scale->data=&sc;
    uint32_t r = 91723;
    for (auto & x : xd) x=float(rng(r))/512;
    for (int ii=0;ii<8;++ii) {
        if (id[ii] < 0) continue;
        for (auto & x : src) x=float(rng(r))/2048;
        auto * plane = wd.data()+id[ii]*w->nb[2];
        const auto n=ggml_quantize_chunk(ty,src.data(),plane,0,16,k,imat.data());
        require(n == 16*w->nb[1], "weight bytes");
        for (int row=16; row<m; row+=16) std::memcpy(plane + row*w->nb[1],plane,std::min<size_t>(n,(m-row)*w->nb[1]));
    }
    if (banks > 1) {
        // Physically distinct memory, representative route geometry, synthetic weights.
        // Copy one quantized plane into every untouched expert, then spread banks.
        const auto * template_plane = wd.data() + id[0]*w->nb[2];
        for (int expert=0; expert<256; ++expert) {
            if (std::find(id, id+8, expert) == id+8) {
                std::memcpy(wd.data()+expert*w->nb[2], template_plane, w->nb[2]);
            }
        }
        for (int bank=1; bank<banks; ++bank) {
            std::memcpy(wd.data()+bank*bank_bytes, wd.data(), bank_bytes);
        }
    }
    auto pp = ggml_threadpool_params_default(threads);
    auto * tp = CPU_(ggml_threadpool_new)(&pp);
    auto plan = CPU_(ggml_graph_plan)(g,threads,tp);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data=scratch.data(); plan.use_ref=ref;
    for (int j=0;j<10;++j) require(CPU_(ggml_graph_compute)(g,&plan) == GGML_STATUS_SUCCESS,"warmup");
    const uint64_t expected = hash(1469598103934665603ull,yd.data(),yd.size()*sizeof(float));
    if (no_cache) {
        for (int ri : {1,5}) for(int rj=0;rj<m;++rj) require(yd[ri*m+rj] == 0.0f,"skipped expert zero");
    }
    int32_t original_ids[16];
    std::memcpy(original_ids, id, sizeof(id));
    uint64_t rotated_digest = 1469598103934665603ull;
    const auto t0=std::chrono::steady_clock::now();
    for (int j=0;j<iter;++j) {
        if (banks > 1) {
            w->data=wd.data()+(j % banks)*bank_bytes;
            // Per bank, all 32 disjoint eight-expert groups (full pass = 32*banks).
            const int group = ((j / banks) * 13 + (j % banks) * 7) & 31;
            for (int x=0; x<8; ++x) id[x] = 8*group + x;
        }
        require(CPU_(ggml_graph_compute)(g,&plan) == GGML_STATUS_SUCCESS,"run");
        if (dump && banks > 1) rotated_digest = hash(rotated_digest,yd.data(),yd.size()*sizeof(float));
    }
    const auto t1=std::chrono::steady_clock::now();
    if (banks > 1) {
        if (dump) require(fwrite(&rotated_digest,sizeof(rotated_digest),1,dump)==1,"write rotated digest");
        std::memcpy(id, original_ids, sizeof(id));
        w->data=wd.data();
        require(CPU_(ggml_graph_compute)(g,&plan) == GGML_STATUS_SUCCESS,"restore bank/IDs");
    }
    require(expected == hash(1469598103934665603ull,yd.data(),yd.size()*sizeof(float)), "repeatable output");
    dump_data(yd);
    std::swap(id[0], id[2]);
    require(CPU_(ggml_graph_compute)(g,&plan) == GGML_STATUS_SUCCESS,"changed IDs");
    require(expected != hash(1469598103934665603ull,yd.data(),yd.size()*sizeof(float)), "new IDs must change output");
    dump_data(yd);
    std::swap(id[0], id[2]);
    require(CPU_(ggml_graph_compute)(g,&plan) == GGML_STATUS_SUCCESS,"restored IDs");
    require(expected == hash(1469598103934665603ull,yd.data(),yd.size()*sizeof(float)), "restored output");
    const double us = std::chrono::duration<double,std::micro>(t1-t0).count()/iter;
    std::printf("case=%s threads=%d avx512=%d banks=%d footprint_MiB=%.1f digest=%016llx us=%.3f payload_GBs=%.3f\n",
        name,threads,CPU_(ggml_cpu_has_avx512)(),banks,double(wd.size())/(1<<20),(unsigned long long)expected,us,
        8.0*w->nb[2]/us/1000);
    CPU_(ggml_threadpool_free)(tp);
    ggml_free(c);
}
int main(int argc, char ** argv) {
    const int threads=argc>1?atoi(argv[1]):12;
    const int iter=argc>2?atoi(argv[2]):150;
    require(threads>0 && iter>0,"arguments");
    if (const char * file = std::getenv("QF_CPU_FIXTURE_DUMP")) {
        dump=fopen(file,"wb");
        require(dump != nullptr,"open output dump");
    }
    load_cpu_module();
    CPU_(ggml_cpu_init)();
    one("up_iq3xxs",GGML_TYPE_IQ3_XXS,2048,512,1,threads,iter,false,false,false,false);
    one("down_iq3xxs",GGML_TYPE_IQ3_XXS,512,2048,8,threads,iter,false,false,false,false);
    one("up_iq2s",GGML_TYPE_IQ2_S,2048,512,1,threads,iter,false,false,false,false);
    one("down_iq2s",GGML_TYPE_IQ2_S,512,2048,8,threads,iter,false,false,false,false);
    if (!std::getenv("QF_CPU_FIXTURE_BANKS")) {
        one("negative",GGML_TYPE_IQ3_XXS,512,2048,8,threads,iter,true,false,false,false);
        one("duplicate",GGML_TYPE_IQ2_S,512,2048,8,threads,iter,false,true,false,false);
        one("scaled",GGML_TYPE_IQ3_XXS,512,2048,8,threads,iter,false,false,true,false);
        one("reference",GGML_TYPE_IQ2_S,512,2048,8,threads,iter,false,false,false,true);
        one("prefill",GGML_TYPE_IQ2_S,512,128,8,threads,iter,false,false,false,false,2);
    }
    if (dump) require(fclose(dump) == 0, "close outputs");
}
