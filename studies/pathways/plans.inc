// Quantized potential for a SET of latent wire targets. A realized
// signal costs one gate and may subsequently be retired. Credit for its
// construction is not revoked then, so longer paths can defer output
// progress. The score has no role in legality or terminal validation.
struct PlanSet {
    static constexpr int K=9;
    struct Intent {
        V goal,care;
        int coefficient,total,base;
        int distance(V x) const {
            V d=goal^x;
            int bad=pop(d)+2*pop(d&care);
            return std::min(bad,total-bad);
        }
        int value(V x) const {
            // Score only progress beyond the best primary input
            // or constant in either phase. Fix the units to 1/1024.
            if(!base||!coefficient)return 0;
            int d=distance(x);
            return d<base?(coefficient*(base-d)+base/2)/base:0;
        }
    };
    struct Credit {
        int line[K]{};
        int sum=0;
    };
    int size=0;
    Intent seq[K];
    int strength=0;
    Credit prior[WIDTH],born[WIDTH];
    U* count;
    static V full(const U* x) {
        V z;
        for(int j=0;j<4;j++)z|=V(x[j])<<(64*j);
        return z;
    }
    bool read(const U* p,const Target& s,int gain,U* out) {
        strength=gain;
        count=out;
        for(int j=0;j<K;j++,p+=9) {
            if(p[8]>1024)return false;
            if(!p[8])continue;
            Intent a{full(p),full(p+4),int(p[8]),0,0};
            if(((a.goal|a.care)&~s.mask).any())return false;
            a.total=s.rows+2*pop(a.care);
            a.base=a.distance(V{});
            for(int i=0;i<s.n;i++)a.base=std::min(a.base,a.distance(s.pool[0].live[i].value));
            if(a.base)seq[size++]=a;
        }
        return true;
    }
    // Mark each template once at its best value, regardless of which
    // order the constructor used. Redundant predictions are collapsed
    // before packing. No reward for matching one template repeatedly.
    int update(const Child& h,Credit* out=nullptr) const {
        const auto& p=prior[h.src];
        int total=0;
        for(int j=0;j<size;j++) {
            int v=std::max(p.line[j],seq[j].value(h.value));
            if(out)out->line[j]=v;
            total+=v;
        }
        if(out)out->sum=total;
        return total;
    }
    void adjust(std::vector<Child>& next,bool prior_scale) {
        if(!strength||!size)return;
        // Retention choices for one fresh wire are adjacent. Their
        // individual baseline ranks and their ordering are retained.
        const Child* prev=nullptr;
        int earned=0;
        for(auto& h:next) {
            if(!prev||prev->src!=h.src||prev->value!=h.value) {
                earned=update(h);
                prev=&h;
                count[0]++;
            }
            if(!prior_scale)h.rank*=64;
            h.rank-=strength*earned/16;
        }
    }
    void take(const Child& h,int index) {
        if(!strength||!size)return;
        update(h,&born[index]);
        if(born[index].sum>prior[h.src].sum)count[1]++;
    }
    void advance(int length) {
        if(strength&&size)std::copy_n(born,length,prior);
    }
};
