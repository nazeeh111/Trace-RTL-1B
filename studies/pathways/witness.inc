// Track a previously measured witness through the live beam. Arbitrary
// topological schedules are accepted. No digest is used for the match.
// This is a diagnostic oracle only. The normal solver never sees labels.
struct Witness {
    const int* program=nullptr;
    int *trace=nullptr;
    int reward=0;
    struct Match {
        unsigned built=0,live=0;
        int map[MAX+DEPTH]{};
    };
    Match work[WIDTH];
    int n=0,d=0;
    unsigned outputs=0;
    int view[MAX+DEPTH][MAX+DEPTH][5]{};
    int deps[DEPTH]{};
    int *layer(int t){return trace+10*t;}

    bool init(int arity,const int* x,int *labels,int r) {
        n=arity;program=x;d=x[0];trace=labels;reward=r;
        if(d<0||d>10||n<2||n>MAX||r<0||r>8000000)return false;
        for(int j=1;j<=2;j++) {
            int q=program[j];
            if(q< -2||q>=2*(d+n))return false;
            if(q>=0)outputs|=1u<<(q/2);
        }
        for(int i=0;i<d;i++){
            auto op=program+4+3*i;
            int a=op[0],b=op[1],k=op[2];
            if(a<0||a>=b||b>=i+n||k<0||k>=5||view[a][b][k])return false;
            deps[i]=(1u<<a)|(1u<<b);
            view[a][b][k]=i+n+1;
            int swap=k==4?4:((k&1)*2+(k>>1));
            view[b][a][swap]=i+n+1;
        }
        for(int t=0;t<DEPTH;t++) {
            auto p=layer(t);
            std::fill_n(p,10,0);
            p[4]=100000000;p[5]=100000000;
        }
        return true;
    }
    unsigned required(unsigned built) const {
        unsigned future=outputs;
        for(int i=0;i<d;i++)if(!(built>>(i+n)&1))future|=deps[i];
        return future&built;
    }
    int next(const Match& h,const State& s,const Child& c) const {
        if(!h.built)return -1;
        int i=h.map[s.live[c.a].id],j=h.map[s.live[c.b].id];
        int out=view[i][j][c.op]-1;
        if(out<0||(h.built>>out&1))return -1;
        unsigned future=required(h.built|(1u<<out));
        // Insist on the canonical last use. An input omitted by the
        // witness can stay in the context until the search terminates.
        int keep=int(future>>i&1)+2*int(future>>j&1);
        return c.keep==keep?out:-1;
    }
    void start(const State* pool,int m,int t) {
        if(t>=d)return;
        int* p=layer(t);
        p[0]=m;
        for(int x=0;x<m;x++) {
            auto &h=work[x];
            const auto &s=pool[x];
            h.built=(1u<<n)-1;
            h.live=0;
            for(int j=0;j<n;j++)h.map[j]=j;
            for(int j=0;j<t;j++) {
                auto v=s.op[j];
                int r=view[h.map[v.a]][h.map[v.b]][v.k]-1;
                if(r<0||(h.built>>r&1)){h.built=0;break;}
                h.built|=1u<<r;
                h.map[n+j]=r;
            }
            if(!h.built)continue;
            for(int j=0;j<s.size;j++)h.live|=1u<<h.map[s.live[j].id];
            if(required(h.built)&~h.live){h.built=0;continue;}
            p[1]++;
        }
    }
    void adjust(const State* pool,int size,int t,std::vector<Child>& items) {
        if(t>=d)return;
        start(pool,size,t);
        int *p=layer(t);
        p[2]=int(items.size());
        if(!p[1])return;
        for(auto &h:items) {
            if(next(work[h.src],pool[h.src],h)<0)continue;
            p[3]++;
            p[4]=std::min(p[4],h.rank);
            h.rank-=reward;
        }
    }
    void took(const State* pool,int t,const Child& h,int rank) {
        if(t>=d)return;
        int* p=layer(t);
        p[6]++;
        p[7]=h.rank;
        if(next(work[h.src],pool[h.src],h)<0)return;
        p[8]++;
        if(rank<p[5])p[5]=rank;
    }
};
