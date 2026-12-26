"""Research-only ordered matching on integer microsecond timestamps.

Maximize cardinality, then minimize total absolute offset. Inputs are sorted
within one pitch. The cell budget bounds quadratic traceback storage.
With audit=True, exact distinct solution counts use arbitrary-precision integers;
the cell budget does not bound their bit complexity.
"""
def optimal_match(left, right, tolerance=50000, max_cells=1000000, *, audit=False):
    if type(tolerance) is not int or tolerance <= 0:
        raise ValueError("invalid tolerance")
    if type(max_cells) is not int or max_cells <= 0:
        raise ValueError("invalid cell budget")
    for seq in (left, right):
        if any(type(t) is not int or t < 0 for t in seq):
            raise ValueError("invalid timestamp")
        if any(a > b for a, b in zip(seq, seq[1:])):
            raise ValueError("unsorted timestamps")
    n, m = len(left), len(right)
    if (n + 1) * (m + 1) > max_cells:
        raise ValueError("cell budget exceeded")
    trace = bytearray((n + 1) * (m + 1))
    prev = [(0, 0)] * (m + 1)
    ways = [1] * (m + 1) if audit else None
    for i, t in enumerate(left, 1):
        cur = [(0, 0)]
        next_ways = [1] if audit else None
        for j, u in enumerate(right, 1):
            best, action = prev[j], 1
            if cur[j-1] > best:
                best, action = cur[j-1], 2
            d = abs(t-u)
            if d < tolerance:
                k, neg = prev[j-1]
                candidate = (k+1, neg-d)
                if candidate >= best:
                    best, action = candidate, 3
            if audit:
                # Skip-left and skip-right overlap exactly in the diagonal
                # subproblem; match-ending solutions are disjoint from both.
                count = (ways[j] if prev[j] == best else 0)
                count += next_ways[j-1] if cur[j-1] == best else 0
                if prev[j-1] == best:
                    count -= ways[j-1]
                if d < tolerance and candidate == best:
                    count += ways[j-1]
                next_ways.append(count)
            cur.append(best)
            trace[i*(m+1)+j] = action
        prev = cur
        ways = next_ways
    pairs = []
    i, j = n, m
    while i and j:
        action = trace[i*(m+1)+j]
        if action == 3:
            pairs.append((i-1,j-1))
            i -= 1
            j -= 1
        elif action == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return (pairs, ways[m]) if audit else pairs
