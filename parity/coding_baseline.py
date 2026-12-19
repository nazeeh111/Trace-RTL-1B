"""Deterministic shared XOR synthesis for RAM ECC parity equations."""


def network(n, masks):
    """Return two-input XOR gates and output wires in the given row order."""
    if not 16 <= n <= 128 or not 6 <= len(masks) <= 9:
        raise ValueError("Expected 16–128 data bits and 6–9 parity rows")
    if any(mask <= 0 or mask >> n for mask in masks):
        raise ValueError("Each row must select a nonempty subset of data bits")

    gates = []
    depth = [0] * n
    users = [sum(((row >> i) & 1) << j for j, row in enumerate(masks))
             for i in range(n)]

    def combine(a, b):
        wire = len(depth)
        gates.append((a, b))
        depth.append(1 + max(depth[a], depth[b]))
        return wire

    # Track the set of consuming parity rows as a bit vector per wire.
    # Bucket pairs by reuse count. Counts can only fall for old pairs.
    buckets = [[] for _ in range(len(masks) + 1)]
    from heapq import heappush, heappop

    def add_pairs(b):
        if users[b].bit_count() < 2:
            return
        for a in range(b):
            count = (users[a] & users[b]).bit_count()
            if count >= 2:
                heappush(buckets[count], (max(depth[a], depth[b]),
                                          min(depth[a], depth[b]), a, b))

    for b in range(n):
        add_pairs(b)
    for count in range(len(masks), 1, -1):
        while buckets[count]:
            entry = heappop(buckets[count])
            a, b = entry[-2:]
            common = users[a] & users[b]
            current = common.bit_count()
            if current != count:
                if current >= 2:
                    heappush(buckets[current], entry)
                continue
            users[a] ^= common
            users[b] ^= common
            users.append(common)
            add_pairs(combine(a, b))

    # No further sharing is possible among the remaining row terms.
    outputs = []
    for j in range(len(masks)):
        queue = []
        for wire, rows in enumerate(users):
            if rows & (1 << j):
                heappush(queue, (depth[wire], wire))
        while len(queue) > 1:
            a = heappop(queue)[1]
            b = heappop(queue)[1]
            wire = combine(a, b)
            heappush(queue, (depth[wire], wire))
        outputs.append(queue[0][1])
    return gates, outputs
