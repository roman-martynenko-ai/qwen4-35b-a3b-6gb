// Teacher-forced long-context decode gate (harness only, no kernel code).
// Usage: tf_gate <llama-perplexity style args incl. -m -f -c ...>
// env: TF_MODE=record|compare  TF_FILE=<logits file>  TF_PREFIX=<prefill tokens>  TF_N=<forced 1-token decodes>
// Prefills TF_PREFIX tokens of the text (normal batches), then feeds the next TF_N text tokens one at a time
// (n_tokens=1 -> the single-token decode path). record: streams raw float logits per step to TF_FILE.
// compare: reads TF_FILE step by step and reports top-1 agreement, PPL(base/test), KLD(base||test), max|dlogprob|.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

static void log_softmax(const float * x, int n, std::vector<double> & out) {
    double mx = -INFINITY;
    for (int i = 0; i < n; ++i) mx = std::max(mx, (double) x[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp((double) x[i] - mx);
    const double l = mx + std::log(s);
    out.resize(n);
    for (int i = 0; i < n; ++i) out[i] = (double) x[i] - l;
}

static int cmp_files(const char * fb, const char * ft, int nf) {
    if (!fb || !ft) { fprintf(stderr, "cmpfiles needs TF_FILE and TF_FILE2\n"); return 1; }
    FILE * a = fopen(fb, "rb"); FILE * b = fopen(ft, "rb");
    FILE * g = fopen((std::string(fb) + ".tgt").c_str(), "rb");
    FILE * g2 = fopen((std::string(ft) + ".tgt").c_str(), "rb");
    if (!a || !b || !g || !g2) { fprintf(stderr, "cannot open inputs\n"); return 1; }
    std::vector<int> tg(nf), tg2(nf);
    if (fread(tg.data(), sizeof(int), nf, g) != (size_t) nf || fread(tg2.data(), sizeof(int), nf, g2) != (size_t) nf) { fprintf(stderr, "tgt short\n"); return 1; }
    if (tg != tg2) { fprintf(stderr, "target token streams differ\n"); return 1; }
    _fseeki64(a, 0, SEEK_END); const long long sz = _ftelli64(a); _fseeki64(a, 0, SEEK_SET);
    const int nv = int(sz / (4LL * nf));
    std::vector<float> xa(nv), xb(nv);
    std::vector<double> la, lb, klds;
    double nll_a = 0, nll_b = 0, ksum = 0, kmax = 0, dlp = 0, dtg = 0; int same = 0, worst = -1;
    std::vector<int> idx(nv);
    for (int s = 0; s < nf; ++s) {
        if (fread(xa.data(), 4, nv, a) != (size_t) nv || fread(xb.data(), 4, nv, b) != (size_t) nv) { fprintf(stderr, "short read %d\n", s); return 1; }
        log_softmax(xa.data(), nv, la); log_softmax(xb.data(), nv, lb);
        int ia = 0, ib = 0;
        for (int i = 1; i < nv; ++i) { if (la[i] > la[ia]) ia = i; if (lb[i] > lb[ib]) ib = i; }
        same += ia == ib;
        double k = 0;
        for (int i = 0; i < nv; ++i) k += std::exp(la[i]) * (la[i] - lb[i]);
        k = std::max(0.0, k); ksum += k; if (k > kmax) { kmax = k; worst = s; } klds.push_back(k);
        for (int i = 0; i < nv; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int p, int q) { return la[p] > la[q]; });
        for (int j = 0; j < 10; ++j) dlp = std::max(dlp, std::fabs(la[idx[j]] - lb[idx[j]]));
        dtg = std::max(dtg, std::fabs(la[tg[s]] - lb[tg[s]]));
        nll_a -= la[tg[s]]; nll_b -= lb[tg[s]];
    }
    std::sort(klds.begin(), klds.end());
    printf("COMPARE steps=%d n_vocab=%d same_top1=%.3f%% PPL_base=%.5f PPL_test=%.5f dPPL=%+.5f meanKLD=%.3g p99KLD=%.3g p999KLD=%.3g maxKLD=%.3g(step %d) "
           "max|dlogprob|top10=%.3g max|dlogprob|target=%.3g\n", nf, nv, 100.0 * same / nf, std::exp(nll_a / nf), std::exp(nll_b / nf),
           std::exp(nll_b / nf) - std::exp(nll_a / nf), ksum / nf, klds[size_t(0.99 * (nf - 1))], klds[size_t(0.999 * (nf - 1))], kmax, worst, dlp, dtg);
    return 0;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) return 1;
    const char * mode = getenv("TF_MODE");
    const char * file = getenv("TF_FILE");
    const int prefix = getenv("TF_PREFIX") ? atoi(getenv("TF_PREFIX")) : 30000;
    const int nf     = getenv("TF_N") ? atoi(getenv("TF_N")) : 2048;
    if (!mode || !file) { fprintf(stderr, "set TF_MODE and TF_FILE\n"); return 1; }
    if (strcmp(mode, "cmpfiles") == 0) return cmp_files(file, getenv("TF_FILE2"), nf);
    const bool rec = strcmp(mode, "record") == 0;
    if (params.n_ctx < prefix + nf + 8) { fprintf(stderr, "-c too small\n"); return 1; }

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tok = common_tokenize(ctx, params.prompt, true);
    fprintf(stderr, "tf_gate: text tokens=%zu prefix=%d forced=%d n_vocab=%d mode=%s\n", tok.size(), prefix, nf, nv, mode);
    if ((int) tok.size() < prefix + nf + 1) { fprintf(stderr, "text too short\n"); return 1; }

    // prefill
    const int nb = params.n_batch;
    for (int i = 0; i < prefix; i += nb) {
        const int n = std::min(nb, prefix - i);
        llama_batch b = llama_batch_get_one(tok.data() + i, n);
        if (llama_decode(ctx, b)) { fprintf(stderr, "prefill decode failed at %d\n", i); return 1; }
    }
    fprintf(stderr, "tf_gate: prefill done\n");

    FILE * f = fopen(file, rec ? "wb" : "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", file); return 1; }
    std::vector<float> base(nv);
    std::vector<double> lt, lb;
    double nll_t = 0, nll_b = 0, kld_sum = 0, kld_max = 0, dlp_max = 0, dtgt_max = 0;
    std::vector<double> klds;
    std::vector<int> tgts;
    int same = 0;
    const int64_t t0 = ggml_time_us();
    for (int s = 0; s < nf; ++s) {
        llama_token t = tok[prefix + s];
        llama_batch b = llama_batch_get_one(&t, 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at step %d\n", s); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        const llama_token tgt = tok[prefix + s + 1];
        if (rec) {
            if (fwrite(lg, sizeof(float), nv, f) != (size_t) nv) { fprintf(stderr, "write failed\n"); return 1; }
            tgts.push_back(tgt);
            log_softmax(lg, nv, lt);
            nll_t -= lt[tgt];
            continue;
        }
        if (fread(base.data(), sizeof(float), nv, f) != (size_t) nv) { fprintf(stderr, "read failed at %d\n", s); return 1; }
        log_softmax(lg, nv, lt);
        log_softmax(base.data(), nv, lb);
        int at = 0, ab = 0;
        for (int i = 1; i < nv; ++i) { if (lt[i] > lt[at]) at = i; if (lb[i] > lb[ab]) ab = i; }
        same += at == ab;
        double k = 0;
        for (int i = 0; i < nv; ++i) { const double p = std::exp(lb[i]); if (p > 0) k += p * (lb[i] - lt[i]); }
        k = std::max(0.0, k);
        kld_sum += k; kld_max = std::max(kld_max, k); klds.push_back(k);
        // max |dlogprob| over base top-10
        std::vector<int> idx(nv); for (int i = 0; i < nv; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int c) { return lb[a] > lb[c]; });
        for (int j = 0; j < 10; ++j) dlp_max = std::max(dlp_max, std::fabs(lb[idx[j]] - lt[idx[j]]));
        dtgt_max = std::max(dtgt_max, std::fabs(lb[tgt] - lt[tgt]));
        nll_t -= lt[tgt]; nll_b -= lb[tgt];
    }
    fclose(f);
    if (rec) { FILE * g = fopen((std::string(file) + ".tgt").c_str(), "wb"); fwrite(tgts.data(), sizeof(int), tgts.size(), g); fclose(g); }
    const double secs = (ggml_time_us() - t0) / 1e6;
    if (rec) {
        printf("RECORD steps=%d PPL=%.5f decode_tps=%.2f\n", nf, std::exp(nll_t / nf), nf / secs);
    } else {
        std::sort(klds.begin(), klds.end());
        printf("COMPARE steps=%d same_top1=%.3f%% PPL_base=%.5f PPL_test=%.5f dPPL=%+.5f meanKLD=%.3g p99KLD=%.3g p999KLD=%.3g maxKLD=%.3g "
               "max|dlogprob|top10=%.3g max|dlogprob|target=%.3g decode_tps=%.2f\n",
               nf, 100.0 * same / nf, std::exp(nll_b / nf), std::exp(nll_t / nf), std::exp(nll_t / nf) - std::exp(nll_b / nf),
               kld_sum / nf, klds[size_t(0.99 * (nf - 1))], klds[size_t(0.999 * (nf - 1))], kld_max, dlp_max, dtgt_max, nf / secs);
    }
    llama_backend_free();
    return 0;
}
