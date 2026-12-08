// Build against the V4 ggml-base and ggml-cuda. Run QF_QSA_GATHER_SCORE off/on.
// For deterministic strict comparison save stdout for each process and diff it.
#include "ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static float dot(const float * q, const float * k) {
    float lane[32]{};
    for (int i=0;i<32;++i) for(int j=0;j<4;++j) lane[i]=std::fma(q[4*i+j],k[4*i+j],lane[i]);
    for(int step=16;step;step/=2) {
        float next[32];
        for(int i=0;i<32;++i) next[i]=lane[i]+lane[i^step];
        std::memcpy(lane,next,sizeof(next));
    }
    return lane[0];
}

int main() {
#ifdef _WIN32
    if(!ggml_backend_load("./ggml-cuda.dll")) return 2;
#else
    if(!ggml_backend_load("./libggml-cuda.so")) return 2;
#endif
    auto dev=ggml_backend_dev_by_name("CUDA0");
    ggml_backend_t cuda=dev ? ggml_backend_dev_init(dev,nullptr) : nullptr;
    if(!cuda) return 2;
    constexpr int D=128,H=4;
    for(int n : {8191,8192,30721}) {
        const int rows=n+27;
        ggml_context * c=ggml_init({1u<<20,nullptr,true});
        ggml_tensor * raw=ggml_new_tensor_2d(c,GGML_TYPE_F32,2*D,rows);
        ggml_tensor * pooled=ggml_view_2d(c,raw,D,rows,raw->nb[1],D*sizeof(float));
        ggml_tensor * ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
        ggml_tensor * mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,n,1);
        ggml_tensor * q=ggml_new_tensor_3d(c,GGML_TYPE_F32,D,H,1);
        ggml_tensor * gather=ggml_get_rows(c,pooled,ids);
        ggml_tensor * k=ggml_reshape_3d(c,gather,D,1,n);
        constexpr float weight=0.088388346135616302f;
        ggml_tensor * w=ggml_fill(c,ggml_new_tensor_2d(c,GGML_TYPE_F32,H,1),weight);
        ggml_tensor * score=ggml_lightning_indexer(c,q,k,w,mask);
        ggml_cgraph * g=ggml_new_graph(c);
        ggml_build_forward_expand(g,score);
        g->uid=0xa100+n;
        ggml_backend_buffer_t buf=ggml_backend_alloc_ctx_tensors(c,cuda);
        if(!buf) return 2;
        std::vector<float> data(2*D*rows), query(D*H), scores(n);
        std::vector<int32_t> index(n);
        std::vector<ggml_fp16_t> bytes(n,0);
        for(size_t i=0;i<data.size();++i) data[i]=float(int((i*13+(i/256)*19)%83)-41)/64.f;
        for(size_t i=0;i<query.size();++i) query[i]=float(int(i*5%29)-14)/16.f;
        for(int i=0;i<n;++i) {
            index[i]=(i*941LL+7)%rows;
            if (i%25==0) bytes[i]=0xfc00;   // -INF sentinel
            if (i%107==0) bytes[i]=0x3400;  // positive fractional additive mask
        }
        ggml_backend_tensor_set(raw,data.data(),0,data.size()*sizeof(float));
        ggml_backend_tensor_set(q,query.data(),0,query.size()*sizeof(float));
        ggml_backend_tensor_set(ids,index.data(),0,index.size()*sizeof(int32_t));
        ggml_backend_tensor_set(mask,bytes.data(),0,bytes.size()*sizeof(ggml_fp16_t));
        // Exercise eager, capture and replay with the same binding (graphs when enabled).
        for(int rep=0;rep<4;++rep) {
            if(ggml_backend_graph_compute(cuda,g)!=GGML_STATUS_SUCCESS) return 2;
        }
        ggml_backend_tensor_get(score,scores.data(),0,scores.size()*sizeof(float));
        uint64_t hash=1469598103934665603ull;
        float max_abs=0.f;
        for(int i=0;i<n;++i) {
            float expected=0;
            const float * row=data.data()+(2*D)*index[i]+D;
            for(int h=0;h<H;++h) expected=std::fma(std::max(0.f,dot(query.data()+D*h,row)),weight,expected);
            expected+=bytes[i]==0xfc00 ? -std::numeric_limits<float>::infinity() : bytes[i]==0x3400 ? 0.25f : 0.f;
            if (!std::isfinite(expected)) {
                if (scores[i]!=expected) return 1;
            } else {
                if (!std::isfinite(scores[i])) return 1;
                max_abs=std::max(max_abs,std::fabs(scores[i]-expected));
            }
            uint32_t bits; std::memcpy(&bits,&scores[i],sizeof(bits)); hash=(hash^bits)*1099511628211ull;
        }
        std::printf("pools=%d hash=%016llx cpu_max_abs=%.8g\n",n,static_cast<unsigned long long>(hash),max_abs);
        if(max_abs>1e-5f) return 1;
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    ggml_backend_free(cuda);
}
