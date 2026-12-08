// Build against the V4 ggml-base and ggml-cuda. Run QF_QSA_GATHER_SCORE off/on.
// Compare score hashes exactly across arms; top-k membership is validated per arm (ties allowed).
#include "ggml-impl.h"
#include "qsa_topk_contract.h"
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

int main() {
    ggml_backend_t cuda=load_cuda();
    if(!cuda) return 2;
    constexpr int D=128,H=4;
    for(ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0}) for(int n : {8191,8192,30721}) {
        const int rows=n+27;
        ggml_context * c=ggml_init({1u<<20,nullptr,true});
        ggml_tensor * raw=ggml_new_tensor_2d(c,type,2*D,rows);
        ggml_tensor * pooled=ggml_view_2d(c,raw,D,rows,raw->nb[1],ggml_row_size(type,D));
        ggml_tensor * ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
        ggml_tensor * mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,n,1);
        ggml_tensor * q=ggml_new_tensor_3d(c,GGML_TYPE_F32,D,H,1);
        ggml_tensor * gather=ggml_get_rows(c,pooled,ids);
        ggml_tensor * k=ggml_reshape_3d(c,gather,D,1,n);
        constexpr float weight=0.088388346135616302f;
        ggml_tensor * w=ggml_fill(c,ggml_new_tensor_2d(c,GGML_TYPE_F32,H,1),weight);
        ggml_tensor * score=ggml_lightning_indexer(c,q,k,w,mask);
        ggml_set_output(score);
        ggml_tensor * top=ggml_top_k(c,score,512);
        ggml_cgraph * g=ggml_new_graph(c);
        ggml_build_forward_expand(g,top);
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
        if (type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(raw,data.data(),0,data.size()*sizeof(float));
        } else {
            const size_t row_bytes = ggml_row_size(type,2*D);
            std::vector<uint8_t> packed(row_bytes * rows);
            for(int row=0;row<rows;++row) {
                for(int block=0;block<2*D/32;++block) {
                    uint8_t * p=packed.data()+row*row_bytes+18*block;
                    // Exact dyadic FP16 scales with both signs, including 0.
                    const uint16_t scales[]={0x3400,0xb000,0x2000,0};
                    const float decoded[]={0.25f,-0.125f,1.0f/128,0.f};
                    const int scale=(row+block)%4;
                    std::memcpy(p,&scales[scale],sizeof(uint16_t));
                    for(int j=0;j<16;++j) {
                        const int low=(row*7+block*3+j*11)%16;
                        const int high=(row*11+block*9+j*7)%16;
                        p[2+j]=uint8_t(low|(high<<4));
                        const size_t base=size_t(row)*(2*D)+32*block;
                        data[base+j]=(low-8)*decoded[scale];
                        data[base+j+16]=(high-8)*decoded[scale];
                    }
                }
            }
            ggml_backend_tensor_set(raw,packed.data(),0,packed.size());
        }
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
        std::vector<int32_t> selected(512);
        ggml_backend_tensor_get(top,selected.data(),0,selected.size()*sizeof(int32_t));
        size_t cutoff_ties = 0;
        if (!qf_qsa_topk_contract(scores, selected, &cutoff_ties)) {
            std::fprintf(stderr, "TOPK_CONTRACT_FAIL pool_type=%s pools=%d\n", ggml_type_name(type), n);
            return 1;
        }
        std::printf("pool_type=%s pools=%d score_hash=%016llx topk=PASS cutoff_ties=%zu cpu_max_abs=%.8g\n",
                    ggml_type_name(type),n,static_cast<unsigned long long>(hash),cutoff_ties,max_abs);
        if(max_abs>1e-5f) return 1;
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    ggml_backend_free(cuda);
}
