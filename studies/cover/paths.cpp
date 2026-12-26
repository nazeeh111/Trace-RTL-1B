// Exact integral of reachable cell cost along a circular sweep of
// categorical inverse CDFs. Uses the identical physical price to refine().
#include "reprice.cpp"

namespace {
struct Switch {
    double t;
    int node, action;
    bool operator<(const Switch &other) const {
        return t<other.t || (t==other.t && action<other.action);
    }
};
}

extern "C" int integrate(int n, int m, const int *start, const int* raw, int inv,
                         int nr, const int* out, const double *p, const double *shift,
                         double *area, double *gradient, int *winner, int *price) {
  try {
    need(n>=2 && n<=200000 && m>0 && m<=16000000 && inv>0 && inv<=1000 && nr>0);
    need(start[0]==0 && start[1]==0 && start[n]==m);
    auto edges=reinterpret_cast<const Edge*>(raw);
    vector<Switch> events;
    events.reserve(m);
    vector<int> plan(n);
    for (int i=1;i<n;++i) {
        int first=start[i],end=start[i+1];
        need(0<=first && first<end && end<=m);
        need(shift[i]>=0. && shift[i]<1.);
        double sum=0.;
        int selected=-1;
        for(int k=first;k<end;++k) {
            const auto &e=edges[k];
            need(e.n>=0 && e.n<=6 && e.price>=0 && e.price<=1000 && (e.phase==0 || e.phase==1));
            for(int j=0;j<e.n;++j)need(e.pin[j]>=0 && e.pin[j]<2*i);
            need(p[k]>0. && p[k]<=1.);
            sum+=p[k];
            if (k+1==end) {
                need(std::abs(sum-1.)<1.e-9);
                sum=1.;
            }
            if (selected<0 && sum>shift[i]) selected=k;
            if (first+1<end) {
                double t=sum-shift[i];
                if (t<=0.) t+=1.;
                need(t>0. && t<=1.);
                events.push_back({t,i,k});
            }
            gradient[k]=0.;
        }
        need(selected>=0 && selected<end);
        plan[i]=selected;
    }
    std::sort(events.begin(),events.end());
    Cover c{n,inv,start,edges,plan.data(),vector<int>(2*n,0)};
    int original=0;
    for (int j=0;j<nr;++j) {
        need(out[j]>=0 && out[j]<2*n);
        original+=c.add(out[j]);
    }
    std::copy(plan.begin(),plan.end(),winner);
    int current=original, best=original;
    size_t prefix=0;
    double cost=0.,last=0.;
    auto interval=[&](double t,size_t j) {
        need(last<=t);
        if (t>last && current<best) {
            best=current;
            prefix=j;
        }
        cost+=(t-last)*current;
        last=t;
    };
    for(size_t j=0;j<events.size();++j) {
        auto [t,i,k]=events[j];
        interval(t,j);
        need(plan[i]==k);
        int before=current;
        int next=(k+1<start[i+1])?k+1:start[i];
        // Update even a dormant instruction. A future event may light it up.
        if (c.active(i)) {
            current-=c.extra(i,edges[k])+c.detach(k);
            plan[i]=next;
            current+=c.attach(next)+c.extra(i,edges[next]);
        } else {
            plan[i]=next;
        }
        need(current>=0);
        // The final category's endpoint is fixed at one. Its wrap event
        // participates in costs but has no trainable threshold.
        if (k+1<start[i+1]) gradient[k]=before-current;
    }
    interval(1.,events.size());
    need(current==original && std::equal(plan.begin(),plan.end(),winner));
    need(double(best)<=cost+1.e-6);
    for(size_t j=0;j<prefix;++j) {
        int i=events[j].node,k=events[j].action;
        winner[i]=k+1<start[i+1]?k+1:start[i];
    }
    // Chain each CDF endpoint derivative back to its constituent masses.
    for(int i=1;i<n;++i)
        for(int k=start[i+1]-2;k>=start[i];--k)gradient[k]+=gradient[k+1];
    *area=cost;
    *price=best;
    return 1;
  } catch (...) {return 0;}
}
