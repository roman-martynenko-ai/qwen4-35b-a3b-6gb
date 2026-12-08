#include "qf-v5-gdn-match.cuh"
#include "qf-v6-gdn-region.cuh"
#include <map>
#include <cassert>
#include <cstdio>

void inspect(int variation) {
    constexpr int D=128,H=32,QH=16,N=D*H,S=D*D*H;
    auto * ctx=ggml_init({16*1024*1024,nullptr,false});
    auto f32=[&](int a,int b=1,int c=1) { return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,a,b,c,1); };
    auto * q=f32(D,QH), *k=f32(D,QH), *v=f32(D,H), *gate=f32(1,H), *beta=f32(1,H);
    auto * backing=f32(S,2);
    auto * state=ggml_view_4d(ctx,backing,D,D,H,1,D*4,D*D*4,S*4,0);
    auto * st=ggml_view_2d(ctx,backing,S,1,S*4,variation==1?S*4:0);
    if (variation==2) st=ggml_view_2d(ctx,backing,S,1,S*4,4); // partial state overlap
    auto * zbase=f32(N,2);
    auto * z=ggml_view_4d(ctx,zbase,D,H,1,1,D*4,N*4,N*4,0);
    auto * w=f32(D);
    auto * out=ggml_gated_delta_net_ext(ctx,q,k,v,gate,beta,state,nullptr,nullptr,nullptr,nullptr,false);
    auto * raw=ggml_view_4d(ctx,out,D,H,1,1,D*4,N*4,N*4,0);
    auto * snap=ggml_view_4d(ctx,out,D,D,H,1,D*4,D*D*4,N*4,N*4);
    auto * cpy=ggml_cpy(ctx,snap,st);
    auto * weighted=ggml_mul(ctx,ggml_rms_norm(ctx,raw,1e-5f),w);
    auto * y=ggml_mul(ctx,weighted,ggml_sigmoid(ctx,z));
    auto * gf=ggml_new_graph(ctx);
    ggml_build_forward_expand(gf,cpy);
    ggml_build_forward_expand(gf,y);
    if(variation==3) ggml_build_forward_expand(gf,ggml_dup(ctx,raw));
    if(variation==4) ggml_build_forward_expand(gf,ggml_dup(ctx,snap));
    if(variation==5) y->data=q->data;
    if(variation==6) ggml_set_output(out);
    if(variation==7) ggml_set_output(cpy);
    int i=0, j=0;
    while(gf->nodes[i]!=out) ++i;
    while(gf->nodes[j]!=cpy) ++j;
    qf_v6_gdn_reason why=qf_v6_gdn_reason::index;
    const auto m=qf_v5_gdn_post_match(gf,i,j-i,st->data,&why);
    const int planned=qf_v6_gdn_alloc_output(gf,i);
    if (variation==6 || variation==7) assert(planned<0);
    else assert(planned>=0 && gf->nodes[planned]==y);
    if (variation==2) assert(why==qf_v6_gdn_reason::state_overlap);
    if (variation==3 || variation==4) assert(why==qf_v6_gdn_reason::graph_closure);
    if (variation==5) assert(why==qf_v6_gdn_reason::recurrence_output_overlap);
    if (variation==6) assert(why==qf_v6_gdn_reason::recurrence_contract);
    // Live cpy output is mathematically produced by the new kernel, but
    // stock pre-matcher will reject it. The direct matcher can allow it.
    const bool expected=variation<=1||variation==7;
    printf("fixture %d: %s\n",variation,m.skip?"eligible":"fallback"); fflush(stdout);
    assert(bool(m.skip)==expected);
    if(expected) assert(m.y==y && m.cache==st && m.z==z && m.w==w);
    ggml_free(ctx);
}
static void regions() {
    struct event { const int * join_node; std::map<const int *, int> stream_mapping; };
    int a[14]={};
    const auto node_at=[&](int i) { return &a[i]; };
    std::map<const int *,event> r;
    auto safe=[&](int l,int h,unsigned stream=0){return qf_v6_gdn_outside_regions(10,l,h,stream,node_at,r);};
    assert(safe(2,5)); assert(!safe(2,5,1)); assert(!safe(-1,2));
    r[&a[6]]={&a[9],{{&a[7],1},{&a[8],2}}};
    assert(safe(2,5)); assert(!safe(2,6)); assert(!safe(7,8)); assert(!safe(9,9));
    r.clear();
    r[&a[1]]={&a[4],{{&a[2],1},{&a[3],2}}};
    assert(safe(5,9)); assert(!safe(4,9));
    r[&a[10]]={&a[13],{{&a[11],1},{&a[12],2}}}; // another split
    assert(safe(5,9));
    r[&a[10]].stream_mapping[&a[0]]=1; assert(!safe(5,9)); // partial region
    r.erase(&a[10]);
    r[&a[1]].stream_mapping.erase(&a[3]); assert(!safe(5,9)); // interior gap
    puts("PASS stream 0 / disjoint / boundary / wrong stream / stale foreign / partial / gap");
}
int main() { for(int i=0;i<8;++i) inspect(i); regions(); }
