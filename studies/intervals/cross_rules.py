"""One-ticket interventions on a frozen generation procedure's shortlist.

This module uses only graph descriptions and pre-mapping predictions.
It has no implementation or timing input.
"""
from carry_report import Path, np, raw, require, sha


HERE = Path(__file__).resolve().parent
PROTOCOL = "3e30440c13987f1134a194416eb7bc9ea2e707f79c81b7cab058a8cf366db2b0"
SOURCES = {
    "grouped": ("actor", "structural", "mirror", "analytic", "shuffled", "grid"),
    "rewire": ("generated", "analytic", "mirror", "blocked", "singles", "conditioned"),
}
COHORTS = {"grouped": (3584, 3712, 15), "rewire": (3488, 3584, 48)}
RULES = ("structure", "learned", "hand")


def check_protocol():
    require(sha((HERE/"CROSSOVER_PLAN.md").read_bytes()) == PROTOCOL, "different plan")


def subset(p, study):
    """Use only declared pre-mapping fields, including predicted source costs."""
    names = SOURCES[study]
    require(sha(raw(p["offers"])) == p["seal"], "changed proposals")
    fields = ("parent", "width", "encoding", "cells", "seal")
    return dict(**{key:p[key] for key in fields},
                offers={name:p["offers"][name] for name in names})


def gate_score(ticket):
    count, depth = ticket["score"]
    return [max(1., .62*count), max(.45, .20+.025*depth)]


def rank(e):
    area, delay = e
    require(0 < area < 1.e6 and 0 < delay < 100., "invalid predicted cost")
    return float(np.log(area)+2.4*max(0., delay-1.84)**2+.8*max(0., delay-1.98))


def select(values, ids, items):
    available = [(i, rank(values[i])) for i in ids]
    minimum = min(v for _, v in available)
    tied = [i for i, v in available if v <= minimum+1.e-10]
    # The primary comparison retains the source order. A sensitivity
    # check uses graph digests and thus ignores that ordering within ties.
    by_graph = min(tied, key=lambda i:items[i]["graph"])
    return dict(index=tied[0], ties=len(tied), by_graph=by_graph)


def choose(study, plan, estimates):
    sources = SOURCES[study]
    offers = plan["offers"]
    require(set(estimates) == set(offers) == set(sources), "missing source")
    reference = {
        "actor":"learned", "generated":"learned", "blocked":"learned", "grid":"learned",
        "structural":"structure", "mirror":"learned", "analytic":"hand",
        "singles":"learned", "conditioned":"learned",
    }
    left, right = sources[:2]
    shared = {v["cell"] for v in offers[left]} & {v["cell"] for v in offers[right]}
    matched = min(shared) if shared else None
    decisions = {"all":{}, "shared":{}}
    for name in sources:
        items = offers[name]
        require(1 <= len(items) <= 3 and len({e["graph"] for e in items}) == len(items),
                "submission budget")
        scores = dict(structure=[gate_score(e) for e in items], **estimates[name])
        require(set(scores) == set(RULES) and all(len(v) == len(items) for v in scores.values()),
                "prediction shape")
        decisions["all"][name] = {k:select(scores[k], range(len(items)), items) for k in RULES}
        if name in reference:
            ranking = reference[name]
            for e, expected in zip(items, scores[ranking], strict=True):
                require(max(abs(e[f]-v) for f, v in zip(("area", "delay"), expected, strict=True))
                        < 1.e-7, "different original prices for "+name)
            require(decisions["all"][name][ranking]["index"] == 0, "changed first choice "+name)
        if name in (left, right) and matched is not None:
            ids = [i for i, e in enumerate(items) if e["cell"] == matched]
            decisions["shared"][name] = {k:select(scores[k], ids, items) for k in RULES}
    return dict(cell=matched, **decisions)
