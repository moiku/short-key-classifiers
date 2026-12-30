// Pick one of M candidate K-vectors for each of d columns.
//  anneal_quad: Gibbs annealing on D = 1/2 (a*w - w0)' H (a*w - w0)
//  Curvature is passed as H = G + S. S is the part explained by a uniform shift of the class scores: it is
//  much stiffer and freezes single-column moves, so it is switched on gradually (beta: beta0 -> 1).
//  The idea of splitting and ramping comes from ajanraj/mnist and paul-tian/mnist-154 (MIT); this is a new
//  implementation. All reported errors use the full H.
//  refine     : block moves proposed by a local quadratic model, accepted on the true cross entropy
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using std::vector;
typedef std::mt19937_64 Rng;
static float unif(Rng &r) { return std::uniform_real_distribution<float>(0.f, 1.f)(r); }

// exp for x <= 0, simple enough for the compiler to vectorise (relative error < 2e-4).
static inline float fexp(float x) {
    x = std::max(-60.f, x) * 1.44269504f;
    float k = std::floor(x), f = x - k;
    union { int32_t i; float v; } u;
    u.i = (int32_t(k) + 127) << 23;
    return u.v * (1 + f * (.6931472f + f * (.2402265f + f * (.0555041f + f * (.0096181f + f * .0013334f)))));
}

// Draw (or, if T<=0, take the best) index from energies e[0..M).
static int draw(const float *e, int M, float T, Rng &r, vector<float> &p) {
    int b = int(std::min_element(e, e + M) - e);
    if (T <= 0) return b;
    float s = 0, lo = e[b];
    for (int a = 0; a < M; a++) s += (p[a] = fexp((lo - e[a]) / T));
    float u = unif(r) * s;
    for (int a = 0; a < M; a++)
        if ((u -= p[a]) <= 0) return a;
    return b;
}

// q[k*M+a] = 1/2 c' H_kk c
static vector<float> self_energy(int d, int M, int K, const float *C, const float *H) {
    int D = d * K;
    vector<float> q(size_t(d) * M);
    for (int k = 0; k < d; k++)
        for (int a = 0; a < M; a++) {
            const float *c = C + (size_t(k) * M + a) * K;
            float s = 0;
            for (int i = 0; i < K; i++)
                for (int j = 0; j < K; j++) s += c[i] * c[j] * H[size_t(k * K + i) * D + k * K + j];
            q[size_t(k) * M + a] = .5f * s;
        }
    return q;
}

// The scale is profiled out: every move is judged by min_a D(a) = const - b^2 / 2q, with b = w'H w0, q = w'H w.
extern "C" double anneal_quad(int d, int M, int K, const float *C, const float *G, const float *S, const float *w0,
                              int sweeps, float T0, float T1, float beta0, float pairs, uint64_t seed, int *x, float *alpha) {
    int D = d * K;
    Rng r(seed);
    vector<float> qG = self_energy(d, M, K, C, G), qS = self_energy(d, M, K, C, S);
    vector<float> gG(D), gS(D), hG(D), hS(D), e(M), p(M), v(K), bG(size_t(d) * M), bS(size_t(d) * M);
    vector<int> ord(d), best(d);
    std::iota(ord.begin(), ord.end(), 0);
    for (int k = 0; k < d; k++) x[k] = int(r() % M);
    double cG = 0, cS = 0;
    for (int i = 0; i < D; i++) {
        double t = 0, u = 0;
        for (int j = 0; j < D; j++) t += double(G[size_t(i) * D + j]) * w0[j], u += double(S[size_t(i) * D + j]) * w0[j];
        hG[i] = float(t), hS[i] = float(u);
        cG += t * w0[i], cS += u * w0[i];
    }
    auto cand = [&](int k, int a) { return C + (size_t(k) * M + a) * K; };
    for (int k = 0; k < d; k++)
        for (int m = 0; m < M; m++)
            for (int i = 0; i < K; i++) {
                bG[size_t(k) * M + m] += cand(k, m)[i] * hG[k * K + i];
                bS[size_t(k) * M + m] += cand(k, m)[i] * hS[k * K + i];
            }
    double BG, BS, QG, QS;  // b and q, split by curvature part
    auto rebuild = [&] {    // gG = G w, gS = S w from scratch
        std::fill(gG.begin(), gG.end(), 0.f);
        std::fill(gS.begin(), gS.end(), 0.f);
        BG = BS = QG = QS = 0;
        for (int l = 0; l < d; l++) {
            BG += bG[size_t(l) * M + x[l]], BS += bS[size_t(l) * M + x[l]];
            for (int j = 0; j < K; j++) {
                float t = cand(l, x[l])[j];
                const float *g = G + size_t(l * K + j) * D, *h = S + size_t(l * K + j) * D;
                for (int i = 0; i < D; i++) gG[i] += t * g[i], gS[i] += t * h[i];
            }
        }
        for (int l = 0; l < d; l++)
            for (int j = 0; j < K; j++) QG += cand(l, x[l])[j] * gG[l * K + j], QS += cand(l, x[l])[j] * gS[l * K + j];
    };
    double bestD = 1e300, bestA = 1;
    auto keep = [&] {
        double B = std::max(0., BG + BS), Q = QG + QS, val = .5 * (cG + cS - (Q > 0 ? B * B / Q : 0));
        if (val < bestD) bestD = val, bestA = Q > 0 ? B / Q : 0, std::copy(x, x + d, best.begin());
    };
    float qmin = 1e-6f * float(cG) + 1e-20f;
    // Replace columns k and l jointly; all L x L combinations are scored, where L = M unless M > LMAX, in which
    // case each side is shortlisted by its single-column energy. Returns whether anything changed.
    const int LMAX = 128, L = std::min(M, LMAX);
    vector<float> e2(size_t(L) * L), p2(e2.size()), lin[2] = {vector<float>(M), vector<float>(M)}, HC(size_t(K) * L), sc(M);
    vector<int> sl[2] = {vector<int>(M), vector<int>(M)};
    auto apply = [&](int k, int m) {  // set column k to candidate m, updating every running quantity
        const float *c0 = cand(k, x[k]), *c1 = cand(k, m);
        double lG = 0, lS = 0;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < K; j++) {
                float t = c1[j] - c0[j];
                lG += t * gG[k * K + j], lS += t * gS[k * K + j];
            }
            if (pass) break;
            for (int j = 0; j < K; j++) {
                float t = c1[j] - c0[j];
                const float *g = G + size_t(k * K + j) * D, *h = S + size_t(k * K + j) * D;
                for (int i = 0; i < D; i++) gG[i] += t * g[i], gS[i] += t * h[i];
            }
        }
        QG += lG, QS += lS;
        BG += bG[size_t(k) * M + m] - bG[size_t(k) * M + x[k]], BS += bS[size_t(k) * M + m] - bS[size_t(k) * M + x[k]];
        x[k] = m;
    };
    auto pairmove = [&](int k, int l, float beta, float T) {
        int c[2] = {k, l};
        float Q0 = float(QG + beta * QS), B0 = float(BG + beta * BS);
        for (int s = 0; s < 2; s++) {
            int a = c[s], b = c[1 - s];
            const float *ca = cand(a, x[a]), *cb = cand(b, x[b]);
            size_t o = size_t(a) * M + x[a];
            for (int i = 0; i < K; i++) {
                const float *g = G + size_t(a * K + i) * D, *h = S + size_t(a * K + i) * D;
                float t = gG[a * K + i] + beta * gS[a * K + i], z = 0;
                Q0 -= 2 * ca[i] * t;
                for (int j = 0; j < K; j++) {
                    z += cb[j] * (g[b * K + j] + beta * h[b * K + j]);
                    t -= ca[j] * (g[a * K + j] + beta * h[a * K + j]);
                }
                v[i] = t - z;
                Q0 += ca[i] * z;  // added once from each side: + 2 ca' H cb
            }
            Q0 += 2 * (qG[o] + beta * qS[o]);
            B0 -= bG[o] + beta * bS[o];
            for (int m = 0; m < M; m++) {
                const float *w = cand(a, m);
                float t = 0;
                for (int i = 0; i < K; i++) t += v[i] * w[i];
                lin[s][m] = 2 * (t + qG[size_t(a) * M + m] + beta * qS[size_t(a) * M + m]);
            }
        }
        for (int s = 0; s < 2; s++) {
            std::iota(sl[s].begin(), sl[s].end(), 0);
            if (M <= LMAX) continue;
            int a = c[s], b = c[1 - s];  // shortlist with the other column left as it is
            float Qb = Q0 + lin[1 - s][x[b]], Bb = B0 + bG[size_t(b) * M + x[b]] + beta * bS[size_t(b) * M + x[b]];
            const float *cb = cand(b, x[b]);
            for (int i = 0; i < K; i++) {
                v[i] = 0;
                for (int j = 0; j < K; j++) v[i] += cb[j] * (G[size_t(a * K + i) * D + b * K + j] + beta * S[size_t(a * K + i) * D + b * K + j]);
            }
            for (int m = 0; m < M; m++) {
                float t = 0;
                for (int i = 0; i < K; i++) t += v[i] * cand(a, m)[i];
                float B = std::max(0.f, Bb + bG[size_t(a) * M + m] + beta * bS[size_t(a) * M + m]);
                sc[m] = m == x[a] ? -1e30f : -B * B / std::max(qmin, Qb + lin[s][m] + 2 * t);
            }
            std::nth_element(sl[s].begin(), sl[s].begin() + L, sl[s].end(), [&](int p, int q) { return sc[p] < sc[q]; });
        }
        for (int i = 0; i < K; i++)  // HC = H_kl C_l, stored class-major
            for (int n = 0; n < L; n++) {
                const float *w = cand(l, sl[1][n]);
                float t = 0;
                for (int j = 0; j < K; j++) t += w[j] * (G[size_t(k * K + i) * D + l * K + j] + beta * S[size_t(k * K + i) * D + l * K + j]);
                HC[size_t(i) * L + n] = 2 * t;
            }
        vector<float> &ln = sc, &bn = p;  // compact copies for the inner loop
        for (int n = 0; n < L; n++) ln[n] = lin[1][sl[1][n]], bn[n] = bG[size_t(l) * M + sl[1][n]] + beta * bS[size_t(l) * M + sl[1][n]];
        for (int m = 0; m < L; m++) {
            float *r2 = &e2[size_t(m) * L];
            const float *w = cand(k, sl[0][m]);
            float Qm = Q0 + lin[0][sl[0][m]], Bm = B0 + bG[size_t(k) * M + sl[0][m]] + beta * bS[size_t(k) * M + sl[0][m]];
            for (int n = 0; n < L; n++) r2[n] = Qm + ln[n];
            for (int i = 0; i < K; i++)
                for (int n = 0; n < L; n++) r2[n] += w[i] * HC[size_t(i) * L + n];
            for (int n = 0; n < L; n++) {
                float B = std::max(0.f, Bm + bn[n]);
                r2[n] = -.5f * B * B / std::max(qmin, r2[n]);
            }
        }
        int z = draw(e2.data(), L * L, T, r, p2), m = sl[0][z / L], n = sl[1][z % L];
        bool changed = false;
        if (m != x[k]) apply(k, m), changed = true;
        if (n != x[l]) apply(l, n), changed = true;
        return changed;
    };
    for (int s = 0; s < sweeps; s++) {
        float u = float(s) / std::max(1, sweeps - 1);
        float T = u > .97f ? 0.f : float(cG) * T0 * std::pow(T1 / T0, u / .97f);
        float beta = beta0 * std::pow(1 / beta0, std::min(1.f, std::max(0.f, (u - .3f) * 2)));
        if (s % 20 == 0 || T == 0) {
            rebuild();
            if (beta >= .999f) keep();
        }
        std::shuffle(ord.begin(), ord.end(), r);
        if (d > 1 && unif(r) < pairs) {
            for (int i = 0; i + 1 < d; i += 2) pairmove(ord[i], ord[i + 1], beta, T);
            continue;
        }
        for (int k : ord) {
            const float *c0 = cand(k, x[k]);
            size_t k0 = size_t(k) * M, o = k0 + x[k];
            float self = 0;  // c0' H_k. w
            for (int i = 0; i < K; i++) {
                const float *g = G + size_t(k * K + i) * D + k * K, *h = S + size_t(k * K + i) * D + k * K;
                float t = gG[k * K + i] + beta * gS[k * K + i];
                self += c0[i] * t;
                for (int j = 0; j < K; j++) t -= c0[j] * (g[j] + beta * h[j]);
                v[i] = t;  // H_k. w without column k
            }
            float o2 = 2 * (qG[o] + beta * qS[o]);
            float Q0 = float(QG + beta * QS) - 2 * self + o2, B0 = float(BG + beta * BS) - bG[o] - beta * bS[o];
            for (int m = 0; m < M; m++) {
                const float *c = cand(k, m);
                float t = 0;
                for (int i = 0; i < K; i++) t += v[i] * c[i];
                float B = std::max(0.f, B0 + bG[k0 + m] + beta * bS[k0 + m]);
                float Q = std::max(qmin, Q0 + 2 * t + 2 * (qG[k0 + m] + beta * qS[k0 + m]));
                e[m] = -.5f * B * B / Q;
            }
            int m = draw(e.data(), M, T, r, p);
            if (m == x[k]) continue;
            const float *c1 = cand(k, m);
            double lG = 0, lS = 0;
            for (int j = 0; j < K; j++) {
                float t = c1[j] - c0[j];
                lG += t * gG[k * K + j], lS += t * gS[k * K + j];
            }
            for (int j = 0; j < K; j++) {
                float t = c1[j] - c0[j];
                const float *g = G + size_t(k * K + j) * D, *h = S + size_t(k * K + j) * D;
                for (int i = 0; i < D; i++) gG[i] += t * g[i], gS[i] += t * h[i];
            }
            for (int j = 0; j < K; j++) {
                float t = c1[j] - c0[j];
                lG += t * gG[k * K + j], lS += t * gS[k * K + j];
            }
            QG += lG, QS += lS;  // (w+t)'H(w+t) - w'Hw = t'Hw + t'H(w+t)
            BG += bG[k0 + m] - bG[o], BS += bS[k0 + m] - bS[o];
            x[k] = m;
        }
    }
    rebuild();
    keep();
    std::copy(best.begin(), best.end(), x);
    // Finish at a point where no change of one or two columns helps.
    if (pairs > 0)
        for (int it = 0; it < 50; it++) {
            rebuild();
            double before = bestD;
            for (int k = 0; k < d; k++)
                for (int l = 0; l < k; l++) pairmove(k, l, 1.f, 0.f);
            rebuild();
            keep();
            if (bestD >= before * (1 - 1e-6)) break;
        }
    std::copy(best.begin(), best.end(), x);
    *alpha = float(bestA);
    return bestD;
}

// Mean cross entropy; z is N*K logits. If g, writes (softmax - onehot).
static double ce(int N, int K, const float *z, const int *y, float a, float *g) {
    double L = 0;
    for (int n = 0; n < N; n++) {
        const float *t = z + size_t(n) * K;
        float hi = *std::max_element(t, t + K), s = 0, p[64];
        for (int j = 0; j < K; j++) s += (p[j] = std::exp(a * (t[j] - hi)));
        L += std::log(s) - a * (t[y[n]] - hi);
        if (g) {
            for (int j = 0; j < K; j++) g[size_t(n) * K + j] = p[j] / s;
            g[size_t(n) * K + y[n]] -= 1;
        }
    }
    return L / N;
}

// X is N*d row-major. Returns full-data cross entropy of the best checkpoint.
extern "C" double refine(int d, int M, int K, int N, const float *C, const float *GG, const float *S,
                         const float *RR, const float *X, const int *y,
                         int rounds, int steps, int batch, float T0, float T1, int maxblock, uint64_t seed, int *x,
                         float *alpha, int *accepted) {
    int D = d * K;
    Rng r(seed);
    vector<float> qG = self_energy(d, M, K, C, GG), qS = self_energy(d, M, K, C, S), e(M), p(M), v(K), g1(D), g2(D),
                  gl(D), bias(K);
    vector<int> ord(d), nx(d), best(x, x + d), idx(N), yb(batch), cur(x, x + d);
    std::iota(ord.begin(), ord.end(), 0);
    std::iota(idx.begin(), idx.end(), 0);
    batch = std::min(batch, N);
    vector<float> Xb(size_t(batch) * d), z(size_t(batch) * K), z2(z.size()), R(z.size());
    vector<float> zf(size_t(N) * K);
    auto cand = [&](int k, int a) { return C + (size_t(k) * M + a) * K; };
    auto logits = [&](const float *A, int n, const int *s, float *out) {
        std::fill(out, out + size_t(n) * K, 0.f);
        for (int i = 0; i < n; i++)
            for (int k = 0; k < d; k++) {
                float t = A[size_t(i) * d + k];
                const float *c = cand(k, s[k]);
                for (int j = 0; j < K; j++) out[size_t(i) * K + j] += t * c[j];
            }
    };
    float a = *alpha;
    auto full = [&](const int *s, float &aa) {  // true loss with the scale re-optimised
        logits(X, N, s, zf.data());
        // The loss is convex in the scale: bracket the minimum on a log grid, then golden-section it.
        auto f = [&](double la) { return ce(N, K, zf.data(), y, float(std::exp(la)), nullptr); };
        double m = std::log(std::min(1e3f, std::max(1e-2f, aa))), h = .1, fm = f(m), l = m - h, u = m + h;
        double fl = f(l), fu = f(u);
        while (fl < fm && l > -12) u = m, m = l, fm = fl, h *= 2, l = m - h, fl = f(l);
        while (fu < fm && u < 12) l = m, m = u, fm = fu, h *= 2, u = m + h, fu = f(u);
        const double gr = .6180339887498949;
        double c = u - gr * (u - l), e2 = l + gr * (u - l), fc = f(c), fe = f(e2);
        while (u - l > 2e-3) {
            if (fc < fe) u = e2, e2 = c, fe = fc, c = u - gr * (u - l), fc = f(c);
            else l = c, c = e2, fc = fe, e2 = l + gr * (u - l), fe = f(e2);
        }
        aa = float(std::exp(fc < fe ? c : e2));
        double L = std::min(fc, fe);
        return L;
    };
    float ba = a;
    double bestL = full(x, ba);
    a = ba;
    *accepted = 0;
    T0 *= float(bestL), T1 *= float(bestL);  // temperatures are relative to the starting loss
    for (int rd = 0; rd < rounds; rd++) {
        for (int i = 0; i < batch; i++) {
            std::swap(idx[i], idx[i + r() % (N - i)]);
            std::copy(X + size_t(idx[i]) * d, X + size_t(idx[i] + 1) * d, Xb.begin() + size_t(i) * d);
            yb[i] = y[idx[i]];
        }
        float T = T0 * std::pow(T1 / T0, rounds > 1 ? float(rd) / (rounds - 1) : 1.f);
        logits(Xb.data(), batch, cur.data(), z.data());
        double L = ce(batch, K, z.data(), yb.data(), a, R.data());
        bool fresh = true;
        for (int st = 0; st < steps; st++) {
            if (fresh) {
                std::fill(g1.begin(), g1.end(), 0.f);
                std::fill(bias.begin(), bias.end(), 0.f);
                for (int n = 0; n < batch; n++)
                    for (int k = 0; k < d; k++) {
                        float t = Xb[size_t(n) * d + k];
                        for (int j = 0; j < K; j++) g1[k * K + j] += t * R[size_t(n) * K + j];
                    }
                for (int n = 0; n < batch; n++)
                    for (int j = 0; j < K; j++) bias[j] += R[size_t(n) * K + j] / batch;
                // Same split as the curvature: g2 is the part explained by the class-score shift.
                for (int i = 0; i < D; i++) {
                    g2[i] = 0;
                    for (int j = 0; j < K; j++) g2[i] += RR[size_t(i) * K + j] * bias[j];
                    g1[i] = g1[i] / batch - g2[i];
                }
                fresh = false;
            }
            // Local model: G.delta + lam/2 delta' H delta, delta = a (w - w_cur)
            float beta = std::exp(-5.f * unif(r));
            float lam = .7f * std::pow(6.f, unif(r));
            int size = 1 + int(maxblock * unif(r) * unif(r));
            int sweeps = 2 + int(r() % 8);
            float Tp = T * std::pow(10.f, 1.5f * unif(r) - .5f);
            std::shuffle(ord.begin(), ord.end(), r);
            std::copy(cur.begin(), cur.end(), nx.begin());
            for (int i = 0; i < D; i++) gl[i] = g1[i] + beta * g2[i];
            size = std::min(size, d);
            for (int s = 0; s < sweeps; s++)
                for (int o = 0; o < size; o++) {
                    int k = ord[o];
                    const float *c0 = cand(k, nx[k]);
                    for (int i = 0; i < K; i++) {
                        v[i] = gl[k * K + i];
                        for (int j = 0; j < K; j++) {
                            size_t ij = size_t(k * K + i) * D + k * K + j;
                            v[i] -= lam * a * c0[j] * (GG[ij] + beta * S[ij]);
                        }
                    }
                    for (int m = 0; m < M; m++) {
                        const float *c = cand(k, m);
                        float t = 0;
                        for (int i = 0; i < K; i++) t += v[i] * c[i];
                        e[m] = a * t + lam * a * a * (qG[size_t(k) * M + m] + beta * qS[size_t(k) * M + m]);
                    }
                    int m = draw(e.data(), M, s == sweeps - 1 ? 0.f : Tp, r, p);
                    if (m == nx[k]) continue;
                    const float *c1 = cand(k, m);
                    for (int j = 0; j < K; j++) {
                        float t = lam * a * (c1[j] - c0[j]);
                        const float *g = GG + size_t(k * K + j) * D, *h = S + size_t(k * K + j) * D;
                        for (int i = 0; i < D; i++) gl[i] += t * (g[i] + beta * h[i]);
                    }
                    nx[k] = m;
                }
            // A greedy proposal from an already-greedy state is a no-op: force one random change.
            if (nx == cur) nx[ord[0]] = int(r() % M);
            z2 = z;
            for (int k = 0; k < d; k++) {
                if (nx[k] == cur[k]) continue;
                float dc[64];
                for (int j = 0; j < K; j++) dc[j] = cand(k, nx[k])[j] - cand(k, cur[k])[j];
                for (int n = 0; n < batch; n++) {
                    float t = Xb[size_t(n) * d + k];
                    for (int j = 0; j < K; j++) z2[size_t(n) * K + j] += t * dc[j];
                }
            }
            double L2 = ce(batch, K, z2.data(), yb.data(), a, nullptr);
            if (L2 < L || unif(r) < std::exp((L - L2) / T)) {
                cur = nx;
                z.swap(z2);
                L = ce(batch, K, z.data(), yb.data(), a, R.data());
                fresh = true;
                ++*accepted;
            }
        }
        float fa = a;
        double F = full(cur.data(), fa);
        a = fa;
        if (F < bestL) bestL = F, ba = fa, best = cur;
    }
    std::copy(best.begin(), best.end(), x);
    *alpha = ba;
    return bestL;
}
