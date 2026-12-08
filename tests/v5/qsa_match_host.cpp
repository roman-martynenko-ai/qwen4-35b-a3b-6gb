// C++17+; include ggml/include, ggml/src, ggml/src/ggml-cuda; link ggml-base.
#include "qf-qsa-gather-match.cuh"
#include <cassert>
#include <cstdio>
#include <cstring>

static void fixture(ggml_type type) {
    ggml_context * c=ggml_init({1u<<20,nullptr,true});
    const int n=30721;
    ggml_tensor * storage=ggml_new_tensor_2d(c,type,256,n+11);
    ggml_tensor * pooled=ggml_view_2d(c,storage,128,n+11,storage->nb[1],ggml_row_size(type,128));
    ggml_tensor * ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
    ggml_tensor * q=ggml_new_tensor_3d(c,GGML_TYPE_F32,128,4,1);
    ggml_tensor * mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,n,1);
    ggml_tensor * gathered=ggml_get_rows(c,pooled,ids);
    ggml_tensor * alias=ggml_reshape_3d(c,gathered,128,1,n);
    ggml_tensor * w=ggml_fill(c,ggml_new_tensor_2d(c,GGML_TYPE_F32,4,1),0.125f);
    ggml_tensor * s=ggml_lightning_indexer(c,q,alias,w,mask);
    ggml_cgraph * g=ggml_new_graph(c);
    ggml_build_forward_expand(g,s);
    uintptr_t loc=0x20000000;
    for(auto *t:{storage,ids,q,mask,gathered,w,s}) {
        t->data=reinterpret_cast<void *>(loc);
        loc+=64u<<20;
    }
    pooled->data=reinterpret_cast<char *>(storage->data)+pooled->view_offs;
    alias->data=gathered->data;
    int i=0;
    for(;i<g->n_nodes&&g->nodes[i]!=gathered;++i) {}
    assert(i+3<g->n_nodes && g->nodes[i+1]==alias && g->nodes[i+2]==w && g->nodes[i+3]==s);
    const auto m=qf_qsa_match_gather_score(g,i);
    assert(m.dst==s && m.q==q && m.ids==ids && m.pooled==pooled && m.mask==mask && m.weight==0.125f);
    const auto p=s->data;
    s->data=pooled->data;
    assert(!qf_qsa_match_gather_score(g,i).dst);
    s->data=p;
    s->data=ids->data;
    assert(!qf_qsa_match_gather_score(g,i).dst);
    s->data=p;
    const size_t nb=pooled->nb[1];
    pooled->nb[1]+=4;
    assert(!qf_qsa_match_gather_score(g,i).dst);
    pooled->nb[1]=nb;
    s->src[1]=gathered;
    assert(!qf_qsa_match_gather_score(g,i).dst);
    s->src[1]=alias;
    ggml_set_output(gathered);
    assert(!qf_qsa_match_gather_score(g,i).dst);
    gathered->flags&=~GGML_TENSOR_FLAG_OUTPUT;
    s->ne[0]=8191;
    assert(!qf_qsa_match_gather_score(g,i).dst);
    s->ne[0]=n;
    assert(qf_qsa_match_gather_score(g,i).dst==s);
    const char * reason=nullptr;
    pooled->type=GGML_TYPE_Q8_0;
    assert(!qf_qsa_match_gather_score(g,i,&reason).dst && std::strcmp(reason,"pool-type")==0);
    ggml_free(c);
    std::printf("PASS %s actual graph order + use counts; score/ID alias, stride, escaped output, edges, threshold, and type rejects.\n", ggml_type_name(type));
}

int main() {
    fixture(GGML_TYPE_F32);
    fixture(GGML_TYPE_Q4_0);
}
