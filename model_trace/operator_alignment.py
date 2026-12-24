"""Report strict positional differences and an ordered matching subsequence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from model_trace.operators import compare, operator_rows, signatures


def align(reference, candidate):
    from bisect import bisect_left
    from collections import Counter

    def rows(trace):
        for i, (arg, sig) in enumerate(zip(operator_rows(trace).values(), signatures(trace), strict=True)):
            yield dict(index=i, node=arg["graph_node"], layer=arg["layer"], **sig)

    def key(row):
        return (row["case"], row["layer"], row["operator"],
                json.dumps([row["inputs"], row["outputs"]]))

    left, right = list(rows(reference)), list(rows(candidate))
    # Hunt-Szymanski LCS. Keep repeated calls distinct and preserve both orders.
    positions = defaultdict(list)
    for j, row in enumerate(right):
        positions[key(row)].append(j)
    tails, chain = [], []
    for i, row in enumerate(left):
        for j in reversed(positions[key(row)]):
            k = bisect_left(tails, j)
            item = (i, j, chain[k-1] if k else None)
            if k == len(tails):
                tails.append(j)
                chain.append(item)
            else:
                tails[k], chain[k] = j, item
    pairs = {}
    item = chain[-1] if chain else None
    while item:
        i, j, item = item
        pairs[i] = j
    for i, row in enumerate(left):
        row["candidate_index"] = pairs.get(i)
        if i in pairs:
            other = right[pairs[i]]
            row["direct_dependencies_equal"] = (
                sorted(pairs.get(p, -1) for p in row["producers"]) == other["producers"])
            other["reference_index"] = i
    return dict(strict=compare(reference, candidate),
                alignment="Longest common subsequence by layer, name, input/output shapes and dtypes. "
                          "Repeated signatures can have ambiguous pairings.",
                aligned=len(pairs), reference_only=len(left)-len(pairs), candidate_only=len(right)-len(pairs),
                aligned_by_op=dict(Counter(left[i]["operator"] for i in pairs)),
                same_direct_dependencies=sum(r.get("direct_dependencies_equal", False) for r in left),
                reference=left, candidate=right)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = align(json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes()))
    args.output.write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k not in ("reference", "candidate", "strict")})
