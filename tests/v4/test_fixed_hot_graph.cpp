// Test the real GET_ROWS -> signed ID -> MUL_MAT_ID -> add used by fixed cache.
// Use QF_FIXED_PROBE_BACKEND=CUDA for same-backend validation of CUDA -1 handling.
#include "qf-fixed-hot-plan.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#ifdef QF_PROBE_STATIC_CPU
#include "ggml-cpu.h"
#endif
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define OK(e) do { if (!(e)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #e); return 2; } } while (0)

int main() {
    const char * mode = std::getenv("QF_FIXED_PROBE_BACKEND");
    const bool cuda = mode && std::strcmp(mode, "CUDA") == 0;
#ifdef QF_PROBE_STATIC_CPU
    OK(!cuda);
    const auto be = ggml_backend_cpu_init();
#else
    const char * module = std::getenv("QF_FIXED_PROBE_DLL");
#ifdef _WIN32
    if (!module) module = cuda ? "./ggml-cuda.dll" : "./ggml-cpu.dll";
#else
    if (!module) module = cuda ? "./libggml-cuda.so" : "./libggml-cpu.so";
#endif
    OK(ggml_backend_load(module));
    const auto dev = ggml_backend_dev_by_name(cuda ? "CUDA0" : "CPU");
    OK(dev);
    const auto be = ggml_backend_dev_init(dev,nullptr);
#endif
    OK(be);
    auto * ctx=ggml_init({1u << 20, nullptr, true});
    OK(ctx);
    constexpr int K=256, M=32, N=8, NSEL=3;
    auto * full=ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K,K,M,N);
    auto * bank=ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K,K,M,NSEL);
    auto * hot=ggml_new_tensor_2d(ctx, GGML_TYPE_I32,1,N);
    auto * cold=ggml_new_tensor_2d(ctx, GGML_TYPE_I32,1,N);
    auto * ids=ggml_new_tensor_2d(ctx, GGML_TYPE_I32,N,1);
    auto * x=ggml_new_tensor_3d(ctx, GGML_TYPE_F32,K,1,1);
    auto * baseline=ggml_mul_mat_id(ctx,full,x,ids);
    auto * idh=ggml_reshape_2d(ctx,ggml_get_rows(ctx,hot,ids),N,1);
    auto * idc=ggml_reshape_2d(ctx,ggml_get_rows(ctx,cold,ids),N,1);
    auto * out=ggml_add(ctx,ggml_mul_mat_id(ctx,bank,x,idh),ggml_mul_mat_id(ctx,full,x,idc));
    auto * g=ggml_new_graph(ctx);
    ggml_set_output(baseline);
    ggml_set_output(out);
    ggml_build_forward_expand(g,baseline);
    ggml_build_forward_expand(g,out);
    OK(ggml_backend_supports_op(be, idh->view_src) && ggml_backend_supports_op(be, out->src[0]));
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
    OK(buf);
    std::vector<float> src(K*M*N);
    std::vector<uint8_t> quant(ggml_nbytes(full));
    for (size_t i=0;i<src.size();++i) src[i]=float(int((i*17+i/633)%161)-80)/88.f;
    OK(ggml_quantize_chunk(full->type,src.data(),quant.data(),0,M*N,K,nullptr)==quant.size());
    ggml_backend_tensor_set(full,quant.data(),0,quant.size());
    const std::vector<int> configured{3,6,0};
    for (size_t i=0;i<configured.size();++i) {
        ggml_backend_tensor_set(bank,quant.data()+configured[i]*full->nb[2],i*bank->nb[2],bank->nb[2]);
    }
    std::vector<int32_t> h,c;
    qf_fixed_hot_maps(N,configured,h,c);
    ggml_backend_tensor_set(hot,h.data(),0,h.size()*sizeof(h[0]));
    ggml_backend_tensor_set(cold,c.data(),0,c.size()*sizeof(c[0]));
    std::array<float,K> xv;
    std::array<float,N*M> a,b;
    std::array<int32_t,N> sel{5,0,2,3,7,1,4,6};
    for (int t=0;t<5;++t) {
        for (int i=0;i<K;++i) xv[i]=float((i*113+t*19)%341-170)/65.f;
        std::rotate(sel.begin(),sel.begin()+1,sel.end());
        ggml_backend_tensor_set(x,xv.data(),0,sizeof(xv));
        ggml_backend_tensor_set(ids,sel.data(),0,sizeof(sel));
        OK(ggml_backend_graph_compute(be,g)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(baseline,a.data(),0,sizeof(a));
        ggml_backend_tensor_get(out,b.data(),0,sizeof(b));
        for (int i=0;i<N*M;++i) OK(std::isfinite(a[i]) && std::isfinite(b[i]) && a[i]==b[i]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    std::printf("PASS: %s masked cached/cold sum exactly preserves route order and output\n",cuda?"CUDA":"CPU");
}
