// Smooth reachability cost and its reverse-mode derivative. A consumer
// makes one categorical choice. Combine alternatives BEFORE multiplying
// the no-request probabilities of different consumers. Track positive,
// negative and unsigned demand separately. Exact for one-hot choices.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
void ensure(bool x) { if (!x) throw std::invalid_argument("bad cost graph"); }
struct Use {
    int event;
    double q = 0;
    double prior = 0;
    double deriv = 0;
};
struct Incidence { int action, use; };
struct Consumer {
    int use_end = 0, inc_end = 0;
};
}

// np.int32 edge format (polarity, area, arity, pins[6])
extern "C" int demand(int n, int m, const int* start, const int* actions, int inv,
                      int nr, const int* roots, const double* prob, double *cost,
                      double* live, double* gradient) {
  try {
    ensure(2 <= n && n <= 200000 && 0 < m && m <= 16000000 && inv > 0 && nr > 0);
    ensure(start[0] == 0 && start[1] == 0 && start[n] == m);
    // For each signal i, events 3i,3i+1,3i+2 request +,-,either.
    std::vector<double> missing(n*3,1.), adj(n*3,0.);
    for (int j=0; j<nr; ++j) {
        int k=roots[j];
        ensure(0<=k && k<2*n);
        if (k<2) continue;
        missing[3*(k>>1)+(k&1)] = 0.;
        missing[3*(k>>1)+2] = 0.;
    }
    std::vector<Consumer> ends(n+1);
    std::vector<Use> uses;
    std::vector<Incidence> incidence;
    std::vector<int> index(n*3,-1), seen(n*3,-1);
    double total=0;
    for (int i=n-1; i>=1; --i) {
        const int b=3*i, first=static_cast<int>(uses.size());
        for (int j=b; j<b+3; ++j) live[j] = 1.-missing[j];
        ensure(0<=start[i] && start[i]<start[i+1] && start[i+1]<=m);
        double sum=0.;
        for (int k=start[i]; k<start[i+1]; ++k) {
            const int *row=actions+9*k;
            int phase=row[0], area=row[1], count=row[2];
            ensure((phase==0 || phase==1) && 0<=area && area<10000 && 0<=count && count<=6);
            double p=prob[k];
            ensure(std::isfinite(p) && p>=0. && p<=1.);
            sum+=p;
            int other=b+1-phase;
            gradient[k] = area*live[b+2]+inv*live[other];
            total+=p*gradient[k];
            adj[b+2]+=p*area;
            adj[other]+=p*inv;
            for (int t=0;t<count;++t) {
                const int pin=row[3+t];
                ensure(0<=pin && pin<2*i);
                if (pin<2) continue;
                const int e=3*(pin>>1);
                for (int event:{e+(pin&1),e+2}) {
                    // Repeated pins carry a single request. Opposite
                    // polarities share one underlying unsigned signal.
                    if (seen[event]==k) continue;
                    seen[event]=k;
                    if (index[event]<first) {
                        index[event]=static_cast<int>(uses.size());
                        uses.push_back({event});
                    }
                    const int u=index[event];
                    uses[u].q+=p;
                    incidence.push_back({k,u});
                }
            }
        }
        ensure(std::abs(sum-1.)<1.e-8);
        for (int u=first; u<static_cast<int>(uses.size()); ++u) {
            auto &r=uses[u];
            r.prior=missing[r.event];
            missing[r.event]*=1.-live[b+2]*r.q;
        }
        ends[i]={static_cast<int>(uses.size()),static_cast<int>(incidence.size())};
    }
    // Reverse order. The saved prefix times a running suffix avoids
    // division by zero when some consumers are certain to demand a pin.
    std::vector<double> suffix(3*n,1.);
    for (int i=1; i<n; ++i) {
        int d=3*i+2;
        for (int u=ends[i+1].use_end; u<ends[i].use_end; ++u) {
            auto &r=uses[u];
            const int e=r.event;
            double weight=adj[e]*r.prior*suffix[e];
            adj[d]+=weight*r.q;
            r.deriv=weight*live[d];
            suffix[e]*=1.-live[d]*r.q;
        }
        for (int j=ends[i+1].inc_end;j<ends[i].inc_end;++j) {
            const auto &item=incidence[j];
            gradient[item.action]+=uses[item.use].deriv;
        }
    }
    live[0]=live[1]=live[2]=0.;
    *cost=total;
    return std::isfinite(total);
  } catch (...) { return 0; }
}
