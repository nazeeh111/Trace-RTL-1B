"""Tie the frozen inference constructors to the released training and trial files.

The standard-library check reads SafeTensors headers only. With --refit it
also compares every retrained checkpoint and empirical order byte for byte.
"""
from inference_allowlist import HERE, Path, argparse, digest, facts, freeze, json, raw, require
from portable_writer import verify


def metadata(path):
    buf = path.read_bytes()
    size = int.from_bytes(buf[:8], "little")
    require(8 < size <= len(buf)-8, "SafeTensors header")
    header = json.loads(buf[8:8+size])
    meta = json.loads(header.pop("__metadata__")["trace"])
    require(meta["precision"] == "int8" and
            any(k.endswith(".q") and v["dtype"] == "I8" for k, v in header.items()),
            "expected signed inference parameters")
    return meta


def check(public, refit=None):
    checks = {}
    models = {}
    bank = None

    def track(relative, path):
        record = facts(path)
        require(models.setdefault(relative, record) == record, "different copies of "+relative)
        if refit:
            require(facts(refit/relative) == record, "changed refit "+relative)

    for kind, archive in (("grouped", "release"), ("delayed", "returns")):
        frozen = raw(freeze(kind))+b"\n"
        require(frozen == (HERE/("allow-"+kind+".json")).read_bytes(), "changed "+kind)
        folder = HERE/("writer-"+kind)
        meta = verify(folder)
        if bank is None:
            bank = meta["training_digest"]
        require(meta["training_digest"] == bank, "different training bank")
        study = public/archive
        files = json.loads((study/"contents.json").read_bytes())
        for name, record in files.items():
            path = study/name
            require(path.resolve().is_relative_to(study.resolve()) and facts(path) == record,
                    "archive entry "+name)
            if name.startswith("models/"):
                track(name[7:], path)
            elif name.startswith("actor66/"):
                if refit:
                    require(facts(refit.parent/name) == record, "different initial actor")
        for name, record in meta["files"].items():
            require(files["models/"+name] == record, "trial model differs from constructor "+name)
        table = json.loads((study/"training.json").read_bytes())
        for name, run in table["runs"].items():
            where = "models/"+name+"/int8.safetensors"
            details = metadata(study/where)
            panel = run["config"]["panel"]
            source = panel.get("config", panel.get("cfg"))
            require(panel["parents"] == 256 and source.get("fold", source.get("part")) == "train"
                    and source.get("data", source.get("dataset")) == bank and
                    (source["start"], source["end"]) == (3200, 3456), "different fitting bank")
            require(run["signed_sha256"] == files[where]["sha256"] and
                    run["signed_bytes"] == files[where]["bytes"] and
                    details["training"] == dict(config=run["config"], epoch=run["epoch"]),
                    "training metadata "+name)
        if kind == "grouped":
            actor = table["runs"]["actor"]["config"]
            require(actor["base"] == table["pretraining"]["selected_sha256"] and
                    actor["price"] == table["runs"]["joint"]["signed_sha256"] and
                    files["actor66/initial.safetensors"]["sha256"] ==
                    table["pretraining"]["initial_sha256"], "actor dependencies")
            if refit:
                require(facts(refit.parent/"actor66/best.safetensors")["sha256"] == actor["base"],
                        "different pretrained writer")
        else:
            second = table["runs"]["bellman-second"]["signed_sha256"]
            for tag in ("delayed", "shuffle"):
                require(table["runs"]["bellman-"+tag]["config"]["second"] == second,
                        "different continuation policy")
            require(table["runs"]["bellman-myopic"]["config"]["second"] is None,
                    "unexpected myopic training input")
        for section in (("fixed", "grouped") if kind == "grouped" else ("journeys",)):
            settings = json.loads((study/section/"results.json").read_bytes())["settings"]
            require(settings["book"] == bank, "different trial bank")
            if section != "fixed":
                require(sorted(v["sha256"] for v in meta["files"].values()) ==
                        sorted(settings["weights"].values()), "trial files "+section)
        if kind == "delayed":
            require((study/"TRIAL_PLAN.md").read_bytes() == (HERE/"TRIAL_PLAN.md").read_bytes(),
                    "different protocol")
        checks[kind] = dict(source=digest(frozen), manifest=digest((folder/"writer.json").read_bytes()),
                            training_runs=len(table["runs"]), files=len(files))
    require(len(models) == 21, "missing distinct inference artifact")
    print("model bytes", sum(v["bytes"] for v in models.values()),
          "distinct paths", len(models), "refit", refit is not None)
    print(raw(checks).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE)
    p.add_argument("--refit", type=Path, help="regenerated carry69 directory")
    a = p.parse_args()
    check(a.folder, a.refit)
