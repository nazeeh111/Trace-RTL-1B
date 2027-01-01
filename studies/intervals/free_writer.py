"""Use the unrestricted generator directly on a caller's complete mode table.

The writer uses the existing grouped checkpoint bundle, technology
library and compiled CPU kernels. It has no implementation result input.
Its default order matches the original unrestricted trial. Optional
one-graph selections reproduce the exploratory ranking intervention.
"""
from dataclasses import dataclass
from portable_writer import Result, verify
from rewire import Conditioner, Path, Prefix, Rewire, estimate, methods, predict, proposal, torch
from block_trial import (
    anchor_record, classical, combine, cpu, identity, library, load, load_actor, observe, raw,
    require, sha, validate,
)
from collect_blocks import choices, random
from cross_rules import HERE, SOURCES, check_protocol, choose, subset
from workloads import vars_


@dataclass
class Submission(Result):
    def first(self, arm, selector=None):
        """Return one AIG using the native order or a declared common selector."""
        index = 0
        if selector is not None:
            require("selection" in self.plan and arm in SOURCES["rewire"], "no intervention")
            index = self.plan["selection"]["decisions"]["all"][arm][selector]["index"]
        return self.circuits(arm)[index]


def selections(plan, learned, hand):
    """Price the existing shortlists. These rules cannot introduce another graph."""
    p = subset(plan, "rewire")
    names = SOURCES["rewire"]
    all_items = [e for tag in names for e in p["offers"][tag]]
    cells = torch.tensor([e["cell"] for e in all_items], dtype=torch.long)
    programs = [Prefix(tuple(e["jump"])) for e in all_items]
    prices = {k:{} for k in names}
    with torch.no_grad():
        for tag, policy in (("learned", learned), ("hand", hand)):
            bills = predict(policy, cells, programs).tolist()
            pos = 0
            for name in names:
                end = pos+len(p["offers"][name])
                prices[name][tag] = bills[pos:end]
                pos = end
            require(pos == len(bills), "prediction coverage")
    return dict(prices=prices, decisions=choose("rewire", p, prices))


class Constructor:
    def __init__(self, native, folder=HERE/"writer-grouped", lib=None):
        """Use a trusted local directory containing condition.so and rewire.so."""
        started = cpu()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        folder, native = Path(folder), Path(native)
        self.meta = verify(folder)
        require(self.meta["kind"] == "grouped", "expected the grouped bundle")
        self.lib = library() if lib is None else lib
        self.price = load(folder/"block-joint/int8.safetensors")[0]
        self.actor = load_actor(folder/"actor/int8.safetensors")[0]
        self.condition = Conditioner(native/"condition.so")
        self.rewire = Rewire(native/"rewire.so")
        self.setup = cpu()-started

    def propose(self, values, width, assigned=None, proof=True, selectors=False):
        """Generate all original arms. Set selectors=True for the exploratory ranking pass."""
        started = cpu()
        values = tuple(values)
        modes = len(values)
        require(width in self.meta["widths"] and modes >= 2 and modes & (modes-1) == 0,
                "unsupported shape")
        parent = sha(raw([width, modes.bit_length()-1, list(map(vars_, values))]))
        if assigned is None:
            assigned = random.Random("carry.cell.1/"+parent).randrange(3)
        require(assigned in range(3), "unsupported assignment")
        items = list(choices(values, width, self.lib))
        tags = [key for key, _ in items]
        cells = [body for _, body in items]
        ids = [tags.index((i, 0)) for i in range(3)]
        labels = [b.encoding for b in cells]
        inputs = combine([observe(anchor_record(b, width)) for b in cells])
        with torch.no_grad():
            terms, hand = self.price(inputs), estimate(inputs)
        offers, notes, graphs = {}, {}, {}

        def submit(tag, programs, diagnostic):
            candidates = {}
            for item in programs:
                b = cells[item["cell"]]
                graph = b.graph(width, Prefix(tuple(item["jump"])))
                h = sha(graph.binary())
                graphs[h] = graph
                candidates.setdefault(h, dict(item, graph=h, encoding=b.encoding, score=graph.score()))
            require(1 <= len(candidates) <= self.meta["cap"], "implementation ticket cap")
            offers[tag] = list(candidates.values())
            notes[tag] = diagnostic

        n = width-1
        submit("standard", [proposal(ids[assigned], classical(n, key))
                            for key in ("bk", "sk", "linear")], {})
        submit("lines", [proposal(i, classical(n, "linear")) for i in ids], {})
        for tag, records, detail in methods(terms, hand, self.actor, labels,
                                             self.condition, self.rewire):
            submit(tag, records, detail)
        plan = dict(parent=parent, width=width, encoding=assigned,
                    anchor=offers["standard"][-1]["graph"], cells=[identity(b) for b in cells],
                    offers=offers, diagnostics=notes, seal=sha(raw(offers)))
        tick = cpu()
        if selectors:
            check_protocol()
            plan["selection"] = selections(plan, terms, hand)
        ranked = cpu()-tick
        duration = cpu()-started
        require(self.setup+duration < self.meta["proposal_seconds"], "cold proposal budget")
        t = cpu()
        nodes = validate(values, width, graphs) if proof else None
        charges = dict(startup=self.setup, proposal=duration, additional_ranking=ranked,
                       verification=cpu()-t, bdd=nodes)
        return Submission(plan, graphs, charges)
