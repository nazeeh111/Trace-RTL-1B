// Inside the solver's internal namespace. Preserve operand order and
// signed edges. Record the transitive cone, not unused search operations.
struct Sink {
    int used=0,unique=0,limit=0;
    int32_t *output=nullptr;
    std::unordered_set<U> emitted;
    void record(const State& s,int n,int t,uint32_t live,int a,int b,int cost) {
        int idx[MAX+DEPTH]{};
        for(int i=0;i<n;i++)idx[i]=i;
        int32_t entry[34]{};
        int d=0;
        U hash=hash64(U(n+1));
        for(int i=0;i<t;i++) {
            if(!(live>>(n+i)&1U))continue;
            Op op=s.op[i];
            idx[n+i]=n+d;
            int *p=entry+4+3*d;
            p[0]=idx[op.a];
            p[1]=idx[op.b];
            p[2]=op.k;
            hash=hash64(hash^U(1+p[0]+32*p[1]+1024*p[2]));
            d++;
        }
        entry[0]=d;
        entry[1]=a<0?a:2*idx[a/2]+(a%2);
        entry[2]=b<0?b:2*idx[b/2]+(b%2);
        entry[3]=cost;
        hash=hash64(hash^U(3+entry[1]+64*(entry[2]+3)));
        // Fingerprints can only suppress submissions. No inference of
        // equivalence is made from any hash. Each proposal is rechecked.
        if(!emitted.insert(hash).second)return;
        unique++;
        int slot=used;
        if(used<limit)used++;
        else {
            // Deterministic reservoir with no downstream measurements.
            slot=int(hash64(hash+U(unique))%U(unique));
            if(slot>=limit)return;
        }
        std::copy_n(entry,34,output+slot*34);
    }
};
