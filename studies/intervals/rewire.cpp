// Improve a complete predecessor assignment by exact discrete moves.
// Every successor of the current assignment is independently re-priced.
// No mapped label, graph cache or learned parameter enters this kernel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int rewire(int n, int nr, int routes, int count, int rounds,
    int joint, double beta, const int64_t *route, const int64_t *demand,
    const double *unit, const double *payment, const double *fixed,
    const double *through, const double *local, const double *tail,
    const double *initial, const double *fee, const int64_t *start,
    int64_t *programs, double *bills, int64_t *events) {
    if (n < 2 || n > 31 || nr < 1 || nr > n*n || routes < 0 ||
        count < 1 || count > 64 || rounds < 1 || rounds > 10 ||
        (joint != 0 && joint != 1) || !(beta > 0.)) return 1;
    std::vector<std::vector<int>> uses(n*n);
    for (int k=0; k<routes; ++k) {
        const int64_t e=route[k], v=demand[k];
        if (e < 0 || e >= n*n || v < 0 || v >= nr*n || e/n != v%n) return 2;
        uses[e].push_back(int(v/n));
    }
    std::vector<double> pass(n*n), source(n*n), sink(n+1), arrival(n+1);
    for (int e=0; e<n*n; ++e) {
        pass[e]=std::exp(beta*through[e]);
        source[e]=std::exp(beta*local[e]);
    }
    for (int j=0; j<=n; ++j) sink[j]=std::exp(beta*tail[j]);
    arrival[0]=std::exp(beta*initial[0]);
    std::vector<int> seen(nr);
    int checked=0;
    auto measure = [&](const std::vector<int> &p, double *bill) {
        ++checked;
        double area=fixed[0], paths=sink[0]*arrival[0];
        for (int j=0; j<n; ++j) {
            const int e=j*n+p[j];
            area+=payment[e];
            for (int r:uses[e]) {
                if (seen[r] != checked) {
                    seen[r]=checked;
                    area+=unit[r];
                }
            }
            arrival[j+1]=source[e]+pass[e]*arrival[p[j]];
            paths+=sink[j+1]*arrival[j+1];
        }
        bill[0]=area;
        bill[1]=std::log(paths)/beta;
    };
    constexpr double tol=1.e-9;
    std::vector<int> p(n), q(n), chosen(n);
    for (int index=0; index<count; ++index) {
        if (!std::isfinite(fee[index]) || fee[index]<0.) return 3;
        for (int j=0; j<n; ++j) {
            const int64_t i=start[index*n+j];
            if (i<0 || i>j) return 4;
            p[j]=int(i);
        }
        auto cost = [&](const double *bill) { return bill[0]+fee[index]*bill[1]; };
        bool done=false, invalid=false;
        for (int step=0; step<=rounds; ++step) {
            const int pos=index*(rounds+1)+step;
            std::copy(p.begin(),p.end(),programs+pos*n);
            double *bill=bills+2*pos;
            measure(p,bill);
            if (!std::isfinite(cost(bill))) return 5;
            if (step==rounds) break;
            int64_t *event=events+4*(index*rounds+step);
            std::fill(event,event+4,0);
            if (done) continue;
            chosen=p;
            double best=cost(bill);
            auto propose = [&](int tag) {
                if (q==p) return;
                double next[2];
                measure(q,next);
                event[3]+=1;
                const double value=cost(next);
                if (!std::isfinite(value)) invalid=true;
                if (value+tol<best) {
                    best=value;
                    chosen=q;
                    event[0]=tag;
                }
            };
            // All legal single-output replacements, across any block boundary.
            q=p;
            for (int j=1; j<n; ++j) {
                for (int i=0; i<=j; ++i) {
                    q[j]=i;
                    propose(1);
                }
                q[j]=p[j];
            }
            if (joint) {
                // Reroute each existing fanout to another common predecessor.
                // Consumers too early to use the new input stay unchanged.
                for (int old=0; old<n; ++old) {
                    if (std::count(p.begin(),p.end(),old)<2) continue;
                    for (int dest=0; dest<n; ++dest) if (dest!=old) {
                        q=p;
                        for (int j=dest; j<n; ++j) if (p[j]==old) q[j]=dest;
                        propose(2);
                    }
                }
                // Create a new contiguous fanout with arbitrary origin and end.
                for (int base=0; base<n-1; ++base) {
                    q=p;
                    for (int j=base; j<n; ++j) {
                        q[j]=base;
                        if (j>base) propose(3);
                    }
                }
            }
            if (invalid) return 6;
            if (chosen==p) {
                done=true;
                continue;
            }
            // Count changed consumers and those costly in isolation.
            q=p;
            for (int j=0; j<n; ++j) if (chosen[j]!=p[j]) {
                ++event[1];
                q[j]=chosen[j];
                double isolated[2];
                measure(q,isolated);
                event[2]+=int(cost(isolated)>cost(bill)+tol);
                q[j]=p[j];
            }
            p=chosen;
        }
    }
    return 0;
}
