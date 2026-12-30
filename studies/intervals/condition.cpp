// Exact conditional-expectation rounding for interval menus.
// One price vector per batch. The timing price and proposal vary by row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int condition(int n, int r, int m, int k, int separate, double beta,
    const int64_t *route, const int64_t *demand, const double *unit,
    const double *payment, const double *fixed, const double *through,
    const double *local, const double *tail, const double *initial,
    const double *fee, double *all, double *history) {
    if (n < 2 || n > 64 || r < 1 || r > n*n || k < 1 || m < 0 || !(beta>0)) return 1;
    const int nn = n*n, nr = n*r;
    for (int e=0; e<m; ++e) {
        if (route[e]<0 || route[e]>=nn || demand[e]<0 || demand[e]>=nr
            || route[e]/n != demand[e]%n) return 2;
    }
    std::vector<double> prop(nn), ready(nn), suffix(n+1), arrival(n+1),
        reverse(n+1), grad(nn), absent(nr), prefix(nr);
    std::vector<int> free(n);
    for (int l=0; l<nn; ++l) {
        prop[l] = std::exp(beta*through[l]);
        ready[l] = std::exp(beta*local[l]);
    }
    for (int j=0; j<=n; ++j) suffix[j] = std::exp(beta*tail[j]);
    arrival[0] = std::exp(beta*(*initial));
    for (int b=0; b<k; ++b) {
        if (!(fee[b]>=0.)) return 3;
        double *p = all+b*nn;
        double *cost = history+b*(n+1);
        for (int j=0; j<n; ++j) {
            int nz=0;
            for (int i=0; i<=j; ++i) nz += p[j*n+i]>0.;
            free[j] = nz>1;
        }
        for (int step=0; step<=n; ++step) {
            double area = *fixed;
            std::copy(payment, payment+nn, grad.begin());
            for (int l=0; l<nn; ++l) area += p[l]*payment[l];
            if (separate) {
                for (int e=0; e<m; ++e) {
                    const double u=unit[demand[e]/n];
                    grad[route[e]] += u;
                    area += u*p[route[e]];
                }
            } else {
                // Resource occupancy. Form each edge's leave-one-output-out
                // probability with prefix and suffix products, avoiding a
                // division by zero on definite demands.
                std::fill(absent.begin(), absent.end(), 0.);
                for (int e=0; e<m; ++e) absent[demand[e]] += p[route[e]];
                for (int a=0; a<r; ++a) {
                    double u=1., v=1.;
                    const int base=a*n;
                    for (int j=0; j<n; ++j) {
                        prefix[base+j] = u;
                        u *= 1.-absent[base+j];
                    }
                    area += unit[a]*(1.-u);
                    v = unit[a];
                    for (int j=n-1; j>=0; --j) {
                        prefix[base+j] *= v;
                        v *= 1.-absent[base+j];
                    }
                }
                for (int e=0; e<m; ++e) grad[route[e]] += prefix[demand[e]];
            }
            // Expected exponential path sum through all prefix decisions.
            double paths=suffix[0]*arrival[0];
            for (int j=0; j<n; ++j) {
                double a=0.;
                for (int i=0; i<=j; ++i) {
                    int l=j*n+i;
                    a += p[l]*(ready[l]+prop[l]*arrival[i]);
                }
                arrival[j+1]=a;
                paths += suffix[j+1]*a;
            }
            cost[step]=area+(fee[b]/beta)*std::log(paths);
            if (!std::isfinite(cost[step])) return 4;
            if (step>0 && cost[step]>cost[step-1]+1.e-7) return 5;
            reverse=suffix;
            for (int j=n-1; j>=0; --j) {
                const double back=reverse[j+1];
                const double weight=(fee[b]/beta)*back/paths;
                for (int i=0; i<=j; ++i) {
                    const int l=j*n+i;
                    grad[l] += weight*(ready[l]+prop[l]*arrival[i]);
                    reverse[i] += back*(prop[l]*p[l]);
                }
            }
            // The scalarized cost is concave on a single output row.
            // Choose the legal vertex with largest tangent decrease.
            int row=-1, edge=-1;
            double drop=std::numeric_limits<double>::infinity();
            for (int j=0; j<n; ++j) if (free[j]) {
                double avg=0.;
                int best=j*n;
                for (int i=0; i<=j; ++i) {
                    int l=j*n+i;
                    if (!std::isfinite(grad[l])) return 6;
                    avg += p[l]*grad[l];
                    if (grad[l] < grad[best]) best=l;
                }
                double diff=grad[best]-avg;
                if (diff < drop) { drop=diff; row=j; edge=best; }
            }
            if (row<0) {
                std::fill(cost+step+1, cost+n+1, cost[step]);
                break;
            }
            if (step>=n || !(drop<=1.e-7)) return 7;
            std::fill(p+row*n, p+(row+1)*n, 0.);
            p[edge]=1.;
            free[row]=0;
        }
    }
    return 0;
}
