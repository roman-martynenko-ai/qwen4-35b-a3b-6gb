#include "qf-v5-gdn-match.cuh"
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
    const auto m=qf_v5_gdn_post_match(gf,i,j-i,st->data);
    // Live cpy output is mathematically produced by the new kernel, but
    // stock pre-matcher will reject it. The direct matcher can allow it.
    const bool expected=variation<=1||variation==7;
    printf("fixture %d: %s\n",variation,m.skip?"eligible":"fallback"); fflush(stdout);
    assert(bool(m.skip)==expected);
    if(expected) assert(m.y==y && m.cache==st && m.z==z && m.w==w);
    ggml_free(ctx);
}
int main() { for(int i=0;i<8;++i) inspect(i); }
