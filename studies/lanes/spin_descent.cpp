// Deterministic multistart energy minimization. Each proposed change
// updates all bilinear fields using the old spin and one matrix column.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>

extern "C" int refine(int n, int p, int rows, int iterations, const float* j,
                     const uint32_t* inputs, uint32_t* states, double* values) {
    if (n < 1 || n > 32 || p < 1 || p > 64 || rows < 1 || iterations < 0) return -1;
    std::vector<double> v(p * n), e(p);
    double s[32];
    int moves = 0;
    for (int r = 0; r != rows; ++r) {
        uint32_t z = inputs[r];
        for (int a = 0; a < n; ++a) s[a] = z >> a & 1 ? -1.0 : 1.0;
        for (int t = 0; t < p; ++t) {
            double f = 0.0;
            for (int a = 0; a < n; ++a) {
                double y = 0.0;
                const float *k = j + (t * n + a) * n;
                for (int b = 0; b < n; ++b) y += s[b] * k[b];
                v[t * n + a] = y;
                f += y * s[a];
            }
            e[t] = 0.5 * f;
        }
        int count = 0;
        for (; count != iterations; ++count) {
            double best = -1e-10;
            int chosen = -1;
            for (int a = 0; a < n; ++a) {
                double change = -2.0 * v[a] * s[a];
                for (int t = 1; t < p; ++t) {
                    double d = -2.0 * v[t * n + a] * s[a];
                    change += (t % 2 ? d : -d) * (2.0 * e[t] + d);
                }
                if (change < best) best = change, chosen = a;
            }
            if (chosen < 0) break;
            ++moves;
            z ^= uint32_t(1) << chosen;
            const double ds = -2.0 * s[chosen];
            s[chosen] *= -1.;
            for (int t = 0; t < p; ++t) {
                e[t] += ds * v[t * n + chosen];
                const float *k = j + (t * n + chosen) * n;
                for (int a = 0; a < n; ++a) v[t * n + a] += ds * k[a];
            }
        }
        if (z & 1) z ^= (~uint32_t(0)) >> (32 - n);
        states[r] = z;
        double cost = e[0];
        for (int t = 1; t < p; ++t) cost += (t % 2 ? 1 : -1) * e[t] * e[t];
        if (!std::isfinite(cost)) return -2;
        values[r] = cost;
    }
    return moves;
}
