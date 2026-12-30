"""Public eligibility and coordinate convention for the seven-output audit."""
import hashlib
import json
import random
from pathlib import Path


PLAN = Path(__file__).with_name("BARRIER_PLAN.md")
PUBLIC_BOOK = Path("studies/microcode/banks52.json.gz")
RTL = (3206, 3211, 3218)
OUTPUTS = tuple(range(9, 16))
STATES = 1 << len(OUTPUTS)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def eligible(bank):
    first = {}
    selected = {}
    for i in range(3200, 3456):
        row = bank["parts"]["train"][i]
        if (i-3200) % 5 and row["width"] == 16:
            k = random.Random("carry.cell.1/"+row["digest"]).randrange(3)
            first.setdefault(k, i)
            selected[i] = k
    require(len(selected) == 48 and tuple(sorted(first.values())) == RTL, "eligibility changed")
    return selected


def wiring(mask):
    """Jump length to the previous carry at outputs 1 through 15."""
    require(0 <= mask < STATES, "state index")
    return tuple(j - (1 << (j.bit_length()-1)) + 1 -
                 (int(bool(mask & (1 << (j-9)))) if j >= 9 else 0)
                 for j in range(1, 16))


def counts():
    """Independently rebuild every distinct unanchored interval."""
    result = []
    for mask in range(STATES):
        seen = set()

        def split(i, j):
            if i < j and (i, j) not in seen:
                seen.add((i, j))
                k = i + (1 << ((j-i).bit_length()-1))
                split(i, k-1)
                split(k, j)

        for j, jump in enumerate(wiring(mask), 1):
            split(j-jump+1, j)
        result.append(len(seen))
    return result


def config(bank, instrument, engine):
    return dict(format=1, protocol=sha(PLAN.read_bytes()), book=sha(raw(bank)),
                technology=instrument, engine=engine, fold="train", width=16,
                indices=list(eligible(bank)), rtl=list(RTL), outputs=list(OUTPUTS),
                offsets=[0, 0, 0, 1], states=STATES)
