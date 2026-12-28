"""Audit initial, trained and quantized models in the word studies."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
from word_receipts import require,sha,raw,ROOT


CUBES=["scale43611future","scale43611greedy","scale43611local","scale43611shuffled","scale43611imitation","scale43907future","scale431279future"]
LANES=["net45","quad45","peek45whole","peek45pair","peek45inside","peek45outer","peek45inner","peek45imitation","peek45shuffled","train45full","train45pair","train45scramble","train45plain","train45imitate","ctx45431joint","ctx45431two","ctx45431inner","ctx45431local","ctx45431imit","ctx45431shuf","ctx45431outer","ctx45431plain","ctx45751joint","ctx45751two","ctx451621joint","ctx451621two"]


def validate(a):
    sys.path[:0]=[str(ROOT/'cubes'),str(ROOT/'lanes')]
    import correlate,spin,surround,torch
    torch.set_num_threads(1)
    seen=cpu=0
    for family,names,books in (('cubes',CUBES,['buses']),('lanes',LANES,['parents45','wide45'])):
        p=ROOT/family/'results'
        for k in books:
            f=p/(k+'.json.gz')
            b=gzip.decompress(f.read_bytes())
            q=json.loads(b)
            if 'parts' in q:
                tokens=[v['digest'] for rows in q['parts'].values() for v in rows]
                require(len(tokens)==len(set(tokens)),'duplicate parents')
            if a.compare:
                other=gzip.decompress((a.compare/family/f.name).read_bytes())
                require(other==b,'different generator '+k)
            print(k,sha(b))
        for name in names:
            model=correlate if family=='cubes' else surround if name.startswith(('peek','ctx')) else spin
            d=p/name
            results=json.loads((d/'scores.json').read_bytes())
            cfg=results['cfg']
            require(cfg['epochs']==len(results['logs']),'epochs')
            seconds=sum(r['cpu'] for r in results['logs'])
            cpu+=seconds
            hashes=[]
            for k in ('initial','last','int8'):
                f=d/(k+'.safetensors')
                h=sha(f.read_bytes())
                audit=results['checkpoints'][k]
                require(h==audit.get('sha',audit.get('sha256')),'record '+name)
                net,header=model.restore(f)
                require(raw(header['meta']['cfg'])==raw(cfg),'settings '+name)
                require(header['meta']['epoch']==(-1 if k=='initial' else cfg['epochs']-1),'epoch')
                require(all(torch.isfinite(x).all() for x in net.parameters()),'bad weight')
                if a.compare:
                    require(h==sha((a.compare/family/name/f.name).read_bytes()),'different weights '+name)
                hashes.append(h)
                seen+=1
            require(len(set(hashes))==3,'duplicate release')
            print(name,cfg['parameters'],cfg['epochs'],round(seconds,3),hashes[-1][:12])
    print('PASS',seen,'exports',round(cpu,3),'logged epoch CPU seconds')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compare',type=Path)
    validate(p.parse_args())

