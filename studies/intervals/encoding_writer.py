"""Generate and rank the same three ripple graphs from a complete mode table.

The constructor accepts the saved linear model and checks the header
of the original grouped price network. The runner also fits those linear
coefficients from fitting labels, then commits all development decisions
without opening any development outcomes.
"""
from encoding_choice import (
    EVALUATE, FIT, HERE, WIDTHS, Path, check, decisions, fit, gzip, identity, json, raw,
    require, sha,
)
from block_math import design, direct, time_metric
from block_price import combine, estimate, load, observe
from collect_blocks import (
    anchor_record, argparse, classical, cpu, library, read, restore, torch, validate,
)
from collect_spans import cell
from portable_writer import Result, verify
from workloads import vars_


class Generator:
    def __init__(self, lib=None):
        t = cpu()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.code = identity()
        self.lib = library() if lib is None else lib
        folder = HERE/"writer-grouped"
        meta = verify(folder)
        self.bank = meta["training_digest"]
        self.network, info = load(folder/"block-joint/int8.safetensors")
        require(info["precision"] == "int8" and self.code["network"] ==
                meta["files"]["block-joint/int8.safetensors"]["sha256"], "different network")
        self.setup = cpu()-t

    @torch.no_grad()
    def build(self, values, width, model, proof):
        start = cpu()
        values = tuple(values)
        modes = len(values)
        require(width in WIDTHS and modes >= 2 and modes & (modes-1) == 0, "incompatible shape")
        parent = sha(raw([width,modes.bit_length()-1,list(map(vars_,values))]))
        bodies = [cell(values,width,self.lib,"free",k)[0] for k in range(3)]
        require([b.encoding for b in bodies] == list(range(3)), "encoding order")
        tree = classical(width-1,"linear")
        graphs = [b.graph(width,tree) for b in bodies]
        names = [sha(g.binary()) for g in graphs]
        require(len(set(names)) == 3, "three distinct encodings required")
        mapping = dict(zip(names,graphs,strict=True))
        features = combine([observe(anchor_record(b,width)) for b in bodies])
        table = design(width-1,[tree]*3)
        def forecast(fn):
            terms = fn(features)
            return time_metric(*direct(terms,*table),terms.beta).tolist()
        panel = dict(width=width, parent=parent, graphs=names, scores=[g.score() for g in graphs],
                     hand=forecast(estimate), neural=forecast(self.network))
        order = {} if model is None else decisions(panel,model)
        offers = {tag:[dict(encoding=i,graph=names[i])] for tag,i in order.items()}
        plan = dict(panel=panel, choices=order, offers=offers, seal=sha(raw([panel, order])))
        duration = cpu()-start
        require(duration+self.setup < 180., "first decision CPU")
        tick = cpu()
        nodes = validate(values,width,mapping) if proof else None
        charges = dict(startup=self.setup, proposal=duration, verification=cpu()-tick, bdd=nodes)
        return Result(plan,mapping,charges)


class Constructor(Generator):
    def __init__(self, model=HERE/"encoding/model.json", lib=None):
        super().__init__(lib)
        t = cpu()
        self.model = json.loads(Path(model).read_bytes())
        require(self.model["identity"] == self.code, "different selector")
        self.setup += cpu()-t

    def propose(self, values, width, proof=True):
        return self.build(values,width,self.model,proof)


def collect(split, directory, book):
    t = cpu()
    fitting = split == "fit"
    weights = directory/"model.json"
    engine = Generator() if fitting else Constructor(weights)
    bank = read(book)
    require(sha(raw(bank)) == engine.bank, "different bank")
    setup = cpu()-t
    rows = []
    for i in (FIT if fitting else EVALUATE):
        spec = bank["parts"]["train"][i]
        values = restore(spec)
        width = spec["width"]
        if fitting:
            output = engine.build(values,width,None,True)
        else:
            output = engine.propose(values,width)
        panel = output.plan["panel"]
        bill = output.charges
        require(spec["digest"] == panel["parent"] and bill["bdd"] > 0
                and setup+bill["proposal"] < 180., "invalid commitment")
        item = dict(index=i, panel=panel, nodes=bill["bdd"], proposal=bill["proposal"],
                    proof=bill["verification"], seal=sha(raw(panel)))
        if not fitting:
            item.update(choices=output.plan["choices"], decision=output.plan["seal"])
            for name, value in item["choices"].items():
                graph, = output.circuits(name)
                require(panel["graphs"][value] == sha(graph.binary()), "different API graph")
        rows.append(item)
        if len(rows)%24 == 0:
            print(split, len(rows), "CPU", round(cpu()-t,3), flush=True)
    ledger = dict(identity=engine.code, bank=engine.bank, split=split, setup=setup, records=rows)
    if not fitting:
        ledger.update(model=sha(weights.read_bytes()))
    field = "seal" if fitting else "decision"
    ledger["seal"] = sha(raw([r[field] for r in rows]))
    print(split, len(rows), "seal", ledger["seal"], flush=True)
    return ledger


def process(args):
    check()
    args.directory.mkdir(parents=True, exist_ok=True)
    where = args.directory
    model = where/"model.json"
    train = where/"fit.json.gz"
    for split in ("fit","development"):
        if args.phase not in (split,"all"):
            continue
        path = where/(split+".json.gz")
        obj = collect(split,where,args.book)
        if args.replay:
            expected = json.loads(gzip.decompress(path.read_bytes()))
            require(expected["seal"] == obj["seal"] and expected["identity"] == obj["identity"]
                    and all(a["index"] == b["index"] and a["nodes"] == b["nodes"]
                            for a,b in zip(expected["records"],obj["records"],strict=True)),
                    "changed proposals or BDD size")
        else:
            with path.open("xb") as f:
                f.write(gzip.compress(raw(obj)+b"\n", mtime=0))
        if split == "fit":
            data = raw(fit(train,args.labels))+b"\n"
            if args.replay:
                require(model.read_bytes() == data, "changed training result")
            else:
                with model.open("xb") as f:
                    f.write(data)
            print("fit model", sha(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--book", type=Path, default=Path("studies/microcode/banks52.json.gz"))
    p.add_argument("--labels", type=Path, default=HERE/"release/labels/blocks.json.gz")
    p.add_argument("--phase", choices=("fit","development","all"), default="all")
    p.add_argument("--replay", action="store_true")
    process(p.parse_args())
