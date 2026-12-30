extern "C" int capture(int batch,int n,int limit,int width,int mode,int slots,
        int strength,int percent,int keep,int root_mix,const U* src,const J *weights,
        const J* prior,J* answer,U* counts) {
    if(batch<1||batch>4096||n<2||n>MAX||limit<1||limit>DEPTH||width<1||width>WIDTH||
       (mode!=0&&mode!=1)||strength < -96||strength>96||root_mix < -96||root_mix>96||
       percent<0||percent>100||keep<0||keep>128||slots<1||slots>2048||
       !src||!weights||!prior||!answer||!counts)return -1;
    Filter f;
    if(!f.load(weights))return -2;
    for(int i=0;i<batch;i++) {
        Guided q;
        Sink sink;
        sink.output=answer+34;
        sink.limit=slots;
        q.sink=&sink;
        q.n=n;q.width=width;q.mode=mode;q.limit=limit;
        q.strength=strength;q.percent=percent;q.keep=keep;q.root_mix=root_mix;
        q.model=&f;q.prior=prior;
        q.ans=answer;q.tally=counts;q.billing=counts+5;
        int ok=q.prepare(src);
        if(ok<0)return -3;
        if(ok)q.plan();
        else q.ans[0]=-1;
        counts[7]=U(sink.used);
        counts[8]=U(sink.unique);
        src+=4*(n+4);
        prior+=n*(n-1)*10;
        answer+=(slots+1)*34;
        counts+=9;
    }
    return 1;
}
