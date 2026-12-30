"""Export compact receipts, signed inference weights and replayable labels."""
from carry_report import Path, argparse, gzip, json, raw, require, sha
from training_labels import package


def delayed_training(q):
    records = {}
    for name in ('bellman-second','bellman-delayed','bellman-myopic','bellman-shuffle',
                 'bellman-direct','block-joint'):
        folder = q/name
        info = json.loads((folder/'metrics.json').read_bytes())
        cfg = info['config']
        require(cfg['panel']['parents']==256 and len(info['history'])==cfg['epochs'],
                'incomplete training')
        weights = (folder/'int8.safetensors').read_bytes()
        records[name] = dict(config=cfg,signed_bytes=len(weights),signed_sha256=sha(weights),
                metrics=info['metrics'],cpu=info['fit_cpu'],epoch=info['selected'][1])
    return dict(runs=records)


def release(q,out,delayed=False):
    sources = {}
    files = {}
    if delayed:
        training = delayed_training(q)
        parts = ('journeys',)
        sources[Path('TRIAL_PLAN.md')] = Path(__file__).with_name('TRIAL_PLAN.md')
        labels = ('journeys',)
        sources[Path('models/bellman-means.json')] = q/'bellman-means.json'
        k = Path('bellman-delayed/initial.safetensors')
        sources[Path('models')/k] = q/k
    else:
        training = json.loads((q/'report/training.json').read_bytes())
        parts = ('fixed','grouped')
        labels = ('cohort','blocks')
        k = Path('actor66/initial.safetensors')
        sources[k] = q.parent/k
        sources[Path('models/portfolio-means.json')] = q/'portfolio-means.json'
    files[Path('training.json')] = raw(training)+b'\n'
    for tag in labels:
        packed = package(q,tag)
        files[Path('labels')/(tag+'.json.gz')] = gzip.compress(raw(packed)+b'\n',mtime=0)
    for part in parts:
        for name in ('results.json','receipts.json.gz'):
            sources[Path(part)/name] = q/'report'/part/name
    for name,v in training['runs'].items():
        path = q/name/'int8.safetensors'
        require(path.stat().st_size==v['signed_bytes'] and
                sha(path.read_bytes())==v['signed_sha256'], 'changed trained weights')
        sources[Path('models')/name/'int8.safetensors'] = path
    for k,v in sources.items():
        files[k] = v.read_bytes()
    manifest = {}
    for key,b in files.items():
        dest = out/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(b)
        manifest[str(key)] = dict(bytes=len(b),sha256=sha(b))
    (out/'contents.json').write_bytes(raw(manifest)+b'\n')
    print('files',len(files),'bytes',sum(v['bytes'] for v in manifest.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('q',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--delayed',action='store_true')
    a = p.parse_args()
    release(a.q,a.out,a.delayed)
