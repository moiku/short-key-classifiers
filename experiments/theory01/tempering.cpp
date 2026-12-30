// Replica exchange over keys at fixed candidate scale. Energy 1/2 (w-c)'J(w-c), w_j = T[x_j] (k numbers per column, shared table T).
// J = J0 + J1; rung t has weight exp(-beta[t] (E0 + lam[t] E1)), so the stiff part J1 can be switched on along the ladder.
// Records E0 and E1 of every rung after every sweep.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
struct Part {  // one quadratic form with the gradient of every replica
    int n, k, M, N; const double *J, *c, *T; std::vector<float> Jf, q; std::vector<std::vector<float>> G; std::vector<double> en;
    Part(int n, int k, int M, int R, const double* J, const double* c, const double* T) : n(n), k(k), M(M), N(n * k), J(J), c(c), T(T), Jf(J, J + size_t(n * k) * (n * k)), q(size_t(n) * M), G(R, std::vector<float>(n * k)), en(R) {
        for (int j = 0; j < n; j++) for (int i = 0; i < M; i++) { double s = 0; for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) s += T[i * k + a] * J[size_t(j * k + a) * N + j * k + b] * T[i * k + b]; q[size_t(j) * M + i] = 0.5 * s; } }
    void rebuild(int r, const int* y) {
        std::vector<double> d(N), gr(N, 0.0);
        for (int j = 0; j < n; j++) for (int a = 0; a < k; a++) d[j * k + a] = T[y[j] * k + a] - c[j * k + a];
        for (int i = 0; i < N; i++) for (int l = 0; l < N; l++) gr[l] += J[size_t(i) * N + l] * d[i];
        double s = 0; for (int i = 0; i < N; i++) s += d[i] * gr[i], G[r][i] = gr[i];
        en[r] = 0.5 * s; }
    void candidates(int r, int j, const float* w, const float* Tf, float* e) const {  // energies of all candidates of column j, up to a constant
        const float* gr = G[r].data();
        for (int i = 0; i < M; i++) e[i] = q[size_t(j) * M + i];
        for (int a = 0; a < k; a++) { float h = gr[j * k + a]; for (int b = 0; b < k; b++) h -= Jf[size_t(j * k + a) * N + j * k + b] * w[b]; const float* ta = Tf + a * M; for (int i = 0; i < M; i++) e[i] += h * ta[i]; } }
    void move(int r, int j, const float* w, const float* Tf, int i, double de) {
        en[r] += de; float* gr = G[r].data();
        for (int a = 0; a < k; a++) { float dl = Tf[a * M + i] - w[a]; const float* row = &Jf[size_t(j * k + a) * N]; for (int l = 0; l < N; l++) gr[l] += dl * row[l]; } }
};
extern "C" void temper(int n, int k, int M, int R, const double* J0, const double* J1, const double* c, const double* T, const double* beta, const double* lam, int sweeps, uint64_t seed, int* x, double* E, double* swaps) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<float> Tf(k * M), e0(M), e1(M), e(M), p(M);
    for (int i = 0; i < M; i++) for (int a = 0; a < k; a++) Tf[a * M + i] = T[i * k + a];
    Part A(n, k, M, R, J0, c, T), B(n, k, M, R, J1, c, T);
    std::vector<int> at(R);  // rung -> replica
    for (int r = 0; r < R; r++) at[r] = r;
    std::fill(swaps, swaps + R - 1, 0.0);
    for (int s = 0; s < sweeps; s++) {
        for (int t = 0; t < R; t++) {
            int r = at[t], *y = x + r * n; const float bt = beta[t], la = lam[t];
            if (s % 50 == 0) A.rebuild(r, y), B.rebuild(r, y);
            for (int z = 0; z < n; z++) {
                int j = int(U(g) * n); float w[64];
                for (int a = 0; a < k; a++) w[a] = Tf[a * M + y[j]];
                A.candidates(r, j, w, Tf.data(), e0.data()); B.candidates(r, j, w, Tf.data(), e1.data());
                float lo = 1e30f; for (int i = 0; i < M; i++) e[i] = e0[i] + la * e1[i], lo = std::min(lo, e[i]);
                float tot = 0; for (int i = 0; i < M; i++) { p[i] = std::exp(-bt * (e[i] - lo)); tot += p[i]; }
                float u = U(g) * tot; int i = 0; while (i < M - 1 && (u -= p[i]) > 0) i++;
                if (i == y[j]) continue;
                A.move(r, j, w, Tf.data(), i, e0[i] - e0[y[j]]); B.move(r, j, w, Tf.data(), i, e1[i] - e1[y[j]]);
                y[j] = i;
            }
        }
        for (int t = s % 2; t + 1 < R; t += 2) {
            int r = at[t], q = at[t + 1]; auto f = [&](int t, int r) { return beta[t] * (A.en[r] + lam[t] * B.en[r]); };
            if (std::log(U(g)) < f(t, r) + f(t + 1, q) - f(t, q) - f(t + 1, r)) std::swap(at[t], at[t + 1]), swaps[t] += 2.0 / sweeps; }
        for (int t = 0; t < R; t++) E[2 * (size_t(s) * R + t)] = A.en[at[t]], E[2 * (size_t(s) * R + t) + 1] = B.en[at[t]];
    }
}
