"""Learn the first choice among three complete implementations of ripple.

The fit uses only 204 triples of observed costs. No evaluation measurements
are read here. A deterministic small ridge solve avoids a numerical library
dependency when fitting or executing the selector on recorded features.
"""
from math import fsum, isfinite, log, sqrt
from pathlib import Path
import gzip
import hashlib
import json
import random


HERE = Path(__file__).resolve().parent
PLAN = "2f7450936c0d9c781d7488a6dbf6405dd3c6dde2f0aedf6ae50ceb30a2f5e7d9"
WIDTHS = (12, 16, 24, 32)
FIT = tuple(i for i in range(3200, 3456) if (i-3200)%5)
EVALUATE = range(3488, 3800)
FAMILIES = {"combined":("structure","hand","neural"), "classical":("structure","hand")}
POLICIES = tuple(FAMILIES)+("by_width","global","structure","hand","neural",
                            "fixed0","fixed1","fixed2","assigned")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def raw(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def identity():
    require(sha((HERE/"ENCODING_PLAN.md").read_bytes()) == PLAN, "changed intervention")
    return dict(plan=PLAN, selector=sha(Path(__file__).read_bytes()),
                generator=sha((HERE/"encoding_writer.py").read_bytes()),
                grouped=sha((HERE/"allow-grouped.json").read_bytes()),
                network=sha((HERE/"writer-grouped/block-joint/int8.safetensors").read_bytes()))


def choose(costs):
    require(len(costs) == 3 and all(map(isfinite, costs)), "invalid choice scores")
    bound = min(costs)+1.e-10
    return next(i for i, v in enumerate(costs) if v <= bound)


def regret(labels):
    feasible = [m["area"] if "area" in m and m["slack"] >= 0. else None for m in labels]
    best = min((v for v in feasible if v is not None), default=None)
    if best is None:
        return [0.]*len(labels)
    return [1. if v is None else min(1., v/best-1.) for v in feasible]


def prices(panel):
    require(panel["width"] in WIDTHS and len(set(panel["graphs"])) == len(panel["graphs"]) == 3,
            "invalid ripple panel")
    structural = [[max(1.,.62*g), max(.45,.20+.025*d)] for g,d in panel["scores"]]
    result = dict(structure=structural, hand=panel["hand"], neural=panel["neural"])
    require(all(len(items) == 3 and all(0. < a < 1.e6 and 0. < d < 100. for a,d in items)
                for items in result.values()), "different price dimensions")
    return result


def covariates(a,d):
    return [log(a), d, max(0., d-1.84)**2, max(0., d-1.98)]


def fixed_score(a,d):
    x, _, y, z = covariates(a,d)
    return x+2.4*y+.8*z


def center(values):
    if max(values) == min(values):
        return [0.]*len(values)
    mean = fsum(values)/len(values)
    return [x-mean for x in values]


def features(panel, family):
    records = []
    forecasts = prices(panel)
    for i in range(3):
        row = [float(panel["width"] == w and i == k) for w in WIDTHS for k in range(3)]
        for tag in FAMILIES[family]:
            row.extend(covariates(*forecasts[tag][i]))
        records.append(row)
    return list(zip(*(center(v) for v in zip(*records, strict=True)), strict=True))


def dot(a,b):
    return fsum(x*y for x,y in zip(a,b, strict=True))


def ridge(x,y):
    """Cholesky factorization of the regularized normal equations."""
    penalty = 32.
    columns = list(zip(*x, strict=True))
    n = len(columns)
    scale = [sqrt(dot(c,c)/len(c)) or 1. for c in columns]
    z = [[v/s for v in c] for c,s in zip(columns, scale, strict=True)]
    lower, temp = [], []
    for i in range(n):
        row = []
        for j in range(i):
            numerator = dot(z[i],z[j])-dot(row,lower[j][:j])
            row.append(numerator/lower[j][j])
        diag = sqrt(dot(z[i],z[i])+penalty-dot(row,row))
        temp.append((dot(y,z[i])-dot(row,temp))/diag)
        lower.append(row+[diag])
    weights = [0.]*n
    for i in reversed(range(n)):
        tail = fsum(lower[j][i]*weights[j] for j in range(i+1,n))
        weights[i] = (temp[i]-tail)/lower[i][i]
    predictions = [dot(r, weights) for r in zip(*z, strict=True)]
    errors = [a-b for a,b in zip(predictions,y, strict=True)]
    require(max(abs(dot(errors,c)+penalty*v) for c,v in zip(z,weights,strict=True)) < 1.e-7,
            "failed normal equations")
    return [v/s for v,s in zip(weights, scale, strict=True)]


def fit(features_file, labels_file):
    encoded = features_file.read_bytes()
    evidence = json.loads(gzip.decompress(encoded))
    require(evidence["identity"] == identity() and evidence["split"] == "fit", "fit features")
    labels = json.loads(gzip.decompress(labels_file.read_bytes()))
    require(labels["part"] == "blocks" and labels["header"]["data"] == evidence["bank"]
            and labels["header"]["fold"] == "train", "different training bank")
    by_index = {r["index"]:r for r in labels["records"]}
    training = []
    for i, item in zip(FIT, evidence["records"], strict=True):
        r = by_index[i]
        panel = item["panel"]
        require(i == item["index"] and panel["parent"] == r["parent"] and item["nodes"] > 0
                and item["seal"] == sha(raw(panel)), "incorrect fitting row")
        obs = [r["metrics"][h] for h in panel["graphs"]]
        training.append((panel, regret(obs)))
    require(len(training) == len({p["parent"] for p,_ in training}) == 204, "fit coverage")
    targets = [v for _, costs in training for v in center(costs)]
    def constant(w=None):
        costs = [row for p,row in training if w is None or p["width"] == w]
        return choose([fsum(v)/len(costs) for v in zip(*costs, strict=True)])
    fits = {}
    for f in FAMILIES:
        rows = [x for p,_ in training for x in features(p,f)]
        fits[f] = ridge(rows,targets)
    return dict(identity=identity(), fits=fits, labels=sha(raw([by_index[i] for i in FIT])),
                features=sha(raw([v["seal"] for v in evidence["records"]])),
                constant=constant(), by_width={str(w):constant(w) for w in WIDTHS})


def decisions(panel, model):
    assignment = random.Random("carry.cell.1/"+panel["parent"]).randrange(3)
    picked = dict(assigned=assignment, fixed0=0, fixed1=1, fixed2=2,
                  by_width=model["by_width"][str(panel["width"])])
    picked["global"] = model["constant"]
    for family in FAMILIES:
        picked[family] = choose([dot(x, model["fits"][family]) for x in features(panel,family)])
    for tag, estimates in prices(panel).items():
        picked[tag] = choose([fixed_score(a,d) for a,d in estimates])
    require(set(picked) == set(POLICIES) and set(picked.values()) == set(range(3)), "choices")
    return picked


def check():
    a,b,c = dict(area=100.,slack=.1), dict(area=125.,slack=.2), dict(area=80.,slack=-.2)
    require(regret([a,b,c]) == [0.,.25,1.] and regret([c,{},c]) == [0.]*3
            and regret([a,{},dict(area=500.,slack=.1)]) == [0.,1.,1.], "regret")
    require(choose([1.,1.-1.e-12,3.]) == 0, "score ties")
    weights = ridge([[1.,1.,0.],[2.,2.,0.],[3.,3.,0.]],[1.,2.,3.])
    require(max(abs(v-3./38.) for v in weights[:2]) < 1.e-12 and weights[2] == 0.,
            "collinear regression")
    print("encoding choice tests passed")


if __name__ == "__main__":
    check()
