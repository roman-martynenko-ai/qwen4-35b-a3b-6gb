#include "qf-v7-gdn-conv-state-match.cuh"
#include <cassert>
#include <cstdio>

int main() {
    constexpr int C=8192;
    for (int which=0;which<9;++which) {
        auto * ctx=ggml_init({4*1024*1024,nullptr,false});
        auto ft=[&](int a,int b=1){return ggml_new_tensor_2d(ctx,GGML_TYPE_F32,a,b);};
        auto * cache=ft(3*C,2);
        auto * hist=(which==1||which==2)?ggml_view_2d(ctx,cache,3,C,12,0):ft(3,C);
        ggml_set_name(hist,which==5?"another-history":"conv_state_at-0");
        auto * v=ft(C,1);
        auto * concat=ggml_concat(ctx,hist,ggml_transpose(ctx,v),0);
        auto * tail=ggml_view_3d(ctx,concat,3,C,1,16,16*C,which==3?0:4);
        auto * out=ggml_view_2d(ctx,cache,3*C,1,12*C,which==2?4:0);
        ggml_set_name(out,"cache_r_l0 (view)");
        auto * cpy=ggml_cpy(ctx,tail,out);
        if (which==4) ggml_set_output(cpy);
        auto * conv=ggml_ssm_conv(ctx,which==6?ft(4,C):concat,ft(4,C));
        auto * g=ggml_new_graph(ctx);
        ggml_build_forward_expand(g,cpy);
        if (which==7) ggml_build_forward_expand(g,ggml_dup(ctx,concat));
        ggml_build_forward_expand(g,conv);
        if (which==8) concat->data=hist->data;
        int i=0; while (g->nodes[i]!=concat) ++i;
        const auto m=qf_v7_gdn_conv_state_find(g,i);
        assert(bool(m.skip)==(which==0||which==1||which==7));
        if(m.skip) assert(m.hist==hist&&m.dest==out&&m.input->src[0]==v&&g->nodes[i+m.skip]==cpy);
        printf("graph %d eligible=%d\n",which,bool(m.skip));
        ggml_free(ctx);
    }
}
