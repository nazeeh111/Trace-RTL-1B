// Exact cost on a chain between two complete programs. A switch may
// reveal or delete arbitrary dormant gates through downstream sharing.
#include "reprice.cpp"

extern "C" int chain(int n,int m,const int* start,const int* raw,int inv,
                     int nr,const int* out,const int* first,const int* last,
                     const int* order,int* values) {
    try {
        need(n>=2 && n<=200000 && m>0 && m<=16000000 && inv>0 && inv<=1000 && nr>0);
        need(start[0]==0 && start[1]==0 && start[n]==m);
        auto edge=reinterpret_cast<const Edge*>(raw);
        vector<int> plan(first,first+n);
        for(int i=1;i<n;++i) {
            need(start[i]>=0 && start[i]<start[i+1] && start[i+1]<=m);
            for (int k:{first[i],last[i]}) {
                need(start[i]<=k && k<start[i+1]);
                auto &e=edge[k];
                need((e.phase==0 || e.phase==1) && e.price>=0 && e.price<=1000 && e.n>=0 && e.n<=6);
                for(int j=0;j<e.n;++j)need(e.pin[j]>=0 && e.pin[j]<2*i);
            }
        }
        Cover c{n,inv,start,edge,plan.data(),vector<int>(2*n,0)};
        int total=0;
        for (int j=0;j<nr;++j) {
            need(out[j]>=0 && out[j]<2*n);
            total+=c.add(out[j]);
        }
        values[0]=total;
        vector<bool> seen(n);
        for(int q=0;q<n-1;++q) {
            int i=order[q];
            need(i>0 && i<n && !seen[i]);
            seen[i]=true;
            int old=first[i], next=last[i];
            if (old!=next) {
                if (c.active(i)) {
                    total-=c.extra(i,edge[old])+c.detach(old);
                    plan[i]=next;
                    total+=c.extra(i,edge[next])+c.attach(next);
                } else plan[i]=next;
            }
            need(total>=0);
            values[q+1]=total;
        }
        return 0;
    } catch(...) {return 1;}
}
