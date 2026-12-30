// Heat-bath annealing over keys. Energy: 1/2 (aW-W0)'H(aW-W0) + lam * mean_c mean_b max(0, 1 - m_cb/t_cb)^2,
// m_cb = A_cc - A_bc, A = a W'mu; t_cb: the teacher's margin. H = G + S; the stiff part S is switched on gradually
// (beta: beta0 -> 1), as in exp01/engine.cpp. Every candidate is judged at its own best scale
// for the quadratic part, a = b/q (the margins use that scale too).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
constexpr int K = 10;
extern "C" double margin_search(int d, int M, const float* C, const float* HG, const float* HS, const float* W0, const float* mu, const float* it, const float* pr,
                                double lam, int sweeps, double T0, double T1, double beta0, uint64_t seed, int* x, double* scale) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> U(0, 1);
    const int n = d * K;
    std::vector<float> gG(n), gS(n), hG(n), hS(n), A(K * K), e(M);
    std::vector<double> p(M);
    std::vector<int> order(d), keep(x, x + d);
    for (int j = 0; j < d; j++) order[j] = j;
    double cG = 0, cS = 0, BG, BS, QG, QS, a = *scale, low = 1e9, abest = a;
    for (int i = 0; i < n; i++) { double s = 0, t = 0; for (int l = 0; l < n; l++) s += double(HG[i * n + l]) * W0[l], t += double(HS[i * n + l]) * W0[l]; hG[i] = s; hS[i] = t; cG += s * W0[i]; cS += t * W0[i]; }
    auto pen = [&](const float* A, float a) { float s = 0;
        for (int c = 0; c < K; c++) { float q = 0; for (int b = 0; b < K; b++) { float v = 1 - a * (A[c * K + c] - A[c * K + b]) * it[c * K + b]; v = b == c || v < 0 ? 0 : v; q += v * v; } s += pr[c] * q / 9; }
        return s; };
    auto sums = [&] { BG = BS = QG = QS = 0; for (int j = 0; j < d; j++) for (int b = 0; b < K; b++) { double w = C[(size_t(j) * M + x[j]) * K + b]; int i = j * K + b; BG += w * hG[i]; BS += w * hS[i]; QG += w * gG[i]; QS += w * gS[i]; } };
    auto rebuild = [&] {
        std::fill(gG.begin(), gG.end(), 0.f); std::fill(gS.begin(), gS.end(), 0.f); std::fill(A.begin(), A.end(), 0.f);
        for (int j = 0; j < d; j++) for (int b = 0; b < K; b++) { float w = C[(size_t(j) * M + x[j]) * K + b]; const float *h = HG + size_t(j * K + b) * n, *s = HS + size_t(j * K + b) * n;
            for (int l = 0; l < n; l++) gG[l] += h[l] * w, gS[l] += s[l] * w;
            for (int c = 0; c < K; c++) A[c * K + b] += w * mu[j * K + c]; }
        sums(); };
    auto energy = [&](double a, double beta) { return 0.5 * (cG + beta * cS - 2 * a * (BG + beta * BS) + a * a * (QG + beta * QS)) + (lam > 0 ? lam * pen(A.data(), a) : 0); };
    auto rescale = [&](double beta) { double q = QG + beta * QS; a = q > 0 ? std::max(0., (BG + beta * BS) / q) : 0; };
    rebuild();
    for (int s = 0; s <= sweeps; s++) {
        double f = double(s) / sweeps, T = f > .97 ? 0 : cG * T0 * std::pow(T1 / T0, f / .97), beta = std::min(1.0, beta0 * std::pow(1 / beta0, std::max(0., (f - .3) * 2)));
        if (s % 50 == 0) rebuild();
        if (beta >= 1) { rescale(1); double v = energy(a, 1); if (v < low) low = v, abest = a, std::copy(x, x + d, keep.begin()); }
        if (s == sweeps) break;
        std::shuffle(order.begin(), order.end(), g);
        for (int j : order) {
            const float *old = C + (size_t(j) * M + x[j]) * K, *m = mu + j * K;
            const double B0 = BG + beta * BS, Q0 = QG + beta * QS;
            float lin[K], lb[K], hh[K * K], lo = 1e30f;
            for (int b = 0; b < K; b++) { int i = j * K + b; lb[b] = hG[i] + beta * hS[i]; lin[b] = 2 * (gG[i] + beta * gS[i]); for (int l = 0; l < K; l++) hh[b * K + l] = HG[size_t(i) * n + j * K + l] + beta * HS[size_t(i) * n + j * K + l]; }
            for (int i = 0; i < M; i++) {
                const float* c = C + (size_t(j) * M + i) * K;
                float dl[K], v = 0, w = 0;
                for (int b = 0; b < K; b++) dl[b] = c[b] - old[b];
                for (int b = 0; b < K; b++) { float q = 0; for (int l = 0; l < K; l++) q += hh[b * K + l] * dl[l]; v += dl[b] * (lin[b] + q); w += dl[b] * lb[b]; }
                float Bn = std::max(0., B0 + w), Qn = std::max(1e-12, Q0 + v), an = Bn / Qn, en = -0.5f * Bn * an;
                if (lam > 0) { float B[K * K]; for (int c1 = 0; c1 < K; c1++) for (int b = 0; b < K; b++) B[c1 * K + b] = A[c1 * K + b] + dl[b] * m[c1]; en += lam * pen(B, an); }
                e[i] = en; lo = std::min(lo, en);
            }
            double z = 0;
            for (int i = 0; i < M; i++) z += p[i] = T > 0 ? std::exp(-(e[i] - lo) / T) : 0;
            double u = U(g) * z; int k = 0;
            if (T <= 0) k = std::min_element(e.begin(), e.end()) - e.begin();
            else while (k < M - 1 && (u -= p[k]) > 0) k++;
            if (k == x[j]) continue;
            const float* c = C + (size_t(j) * M + k) * K;
            for (int pass = 0; pass < 2; pass++) {  // Q changes by d'(g_old + g_new)
                for (int b = 0; b < K; b++) { double t = c[b] - old[b]; int i = j * K + b; QG += t * gG[i]; QS += t * gS[i]; if (!pass) BG += t * hG[i], BS += t * hS[i]; }
                if (pass) break;
                for (int b = 0; b < K; b++) { float t = c[b] - old[b]; const float *h = HG + size_t(j * K + b) * n, *q = HS + size_t(j * K + b) * n; for (int l = 0; l < n; l++) gG[l] += h[l] * t, gS[l] += q[l] * t; for (int c1 = 0; c1 < K; c1++) A[c1 * K + b] += t * m[c1]; }
            }
            x[j] = k;
        }
    }
    std::copy(keep.begin(), keep.end(), x);
    *scale = abest;
    return low;
}
