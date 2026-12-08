"""Fetch the examples of InfiniteBench Retrieve.KV that item 2 will evaluate.

Downloads nothing to disk beyond the examples actually selected. The source
file is 105,107,890 bytes / 500 examples, so it is streamed line by line and
every unselected line is discarded.

SAMPLING RULE (pre-registered in docs/review2_tracking.md, "THE SAMPLING
TRAP"). Needle depth in this task is a deterministic sweep, not random:

    queried_key_index = 5 * id        depth = id / 500

so a contiguous prefix of ids tests only the front of the document. Ids are
therefore chosen by uniform stride over all 500:

    ids = [round(k * 500 / n) for k in range(n)]

Both facts are RE-ASSERTED here per example rather than trusted, so that if
the upstream file is ever revised the run fails instead of quietly measuring
something else.

    python scripts/fetch_retrieve_kv.py --n 10  --out data/retrieve_kv_n10.jsonl.gz
    python scripts/fetch_retrieve_kv.py --n 200 --out data/retrieve_kv_n200.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import sys
import urllib.request

URL = ("https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench"
       "/resolve/main/kv_retrieval.jsonl")

N_EXAMPLES = 500          # official size; asserted below
PAIRS_PER_EXAMPLE = 2500  # official; asserted per example
STRIDE_FACTOR = 5         # queried_key_index = 5 * id

# The question field looks like:  \nKey: "<uuid>"\nThe value associated ...
_KEY_RE = re.compile(r'Key:\s*"([0-9a-f-]{36})"')


def planned_ids(n: int) -> list[int]:
    """Uniform stride over all 500 examples. Never a contiguous prefix."""
    if not 1 <= n <= N_EXAMPLES:
        raise ValueError("n must be in [1, %d]" % N_EXAMPLES)
    ids = [round(k * N_EXAMPLES / n) for k in range(n)]
    if len(set(ids)) != n:
        raise ValueError("stride produced duplicate ids at n=%d" % n)
    return ids


def parse_example(rec: dict) -> dict:
    """Pull out the ordered pairs, the queried key and the answer, checking each."""
    ex_id = int(rec["id"])

    ctx = rec["context"]
    brace = ctx.find("{")
    if brace < 0:
        raise ValueError("example %d: no '{' in context" % ex_id)
    # The file prefixes the JSON with "JSON data:\n", so json.loads(ctx) raises.
    obj = json.loads(ctx[brace:])
    pairs = list(obj.items())
    if len(pairs) != PAIRS_PER_EXAMPLE:
        raise ValueError("example %d: %d pairs, expected %d"
                         % (ex_id, len(pairs), PAIRS_PER_EXAMPLE))

    m = _KEY_RE.search(rec["input"])
    if not m:
        raise ValueError("example %d: no quoted key in input %r" % (ex_id, rec["input"][:120]))
    qkey = m.group(1)

    ans = rec["answer"]
    if isinstance(ans, list):          # answer is a LIST in this file
        if len(ans) != 1:
            raise ValueError("example %d: answer list has %d entries" % (ex_id, len(ans)))
        ans = ans[0]
    ans = str(ans)

    keys = [k for k, _ in pairs]
    try:
        idx = keys.index(qkey)
    except ValueError:
        raise ValueError("example %d: queried key not among the pairs" % ex_id)

    if obj[qkey] != ans:
        raise ValueError("example %d: pairs[queried] != answer" % ex_id)

    # Re-assert the deterministic sweep rather than trusting it.
    if idx != STRIDE_FACTOR * ex_id:
        raise ValueError("example %d: queried index %d, expected %d -- the upstream "
                         "file no longer matches the pre-registered sweep"
                         % (ex_id, idx, STRIDE_FACTOR * ex_id))

    # The answer UUID must be unique across the whole document, or the
    # retrieval question is ambiguous and `contains` would be meaningless.
    n_as_value = sum(1 for _, v in pairs if v == ans)
    n_as_key = sum(1 for k in keys if k == ans)
    if n_as_value != 1 or n_as_key != 0:
        raise ValueError("example %d: answer occurs %d times as a value and %d as a key"
                         % (ex_id, n_as_value, n_as_key))

    return {
        "id": ex_id,
        "queried_key": qkey,
        "answer": ans,
        "queried_index": idx,
        "needle_depth": ex_id / N_EXAMPLES,
        "question": rec["input"],
        "n_pairs_official": len(pairs),
        "pairs": pairs,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, help="number of examples (stride over 500)")
    ap.add_argument("--out", required=True, help="output .jsonl.gz")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args(argv)

    want = planned_ids(args.n)
    wanted = set(want)
    sys.stderr.write("selecting %d ids by stride: %s%s\n"
                     % (len(want), want[:6], " ..." if len(want) > 6 else ""))
    sys.stderr.write("depth range: %.3f .. %.3f\n"
                     % (want[0] / N_EXAMPLES, want[-1] / N_EXAMPLES))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    req = urllib.request.Request(args.url, headers={"User-Agent": "rc-quantkv-research/1.0"})
    got: dict[int, dict] = {}
    n_lines = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        stream = io.TextIOWrapper(resp, encoding="utf-8")
        for line in stream:
            if not line.strip():
                continue
            n_lines += 1
            # Cheap id probe first: parsing 2500 pairs for every one of the 500
            # examples would cost far more than the download.
            head = line[:40]
            m = re.match(r'\s*\{"id":\s*(\d+)', head)
            if not m:
                raise ValueError("line %d does not start with an id field: %r" % (n_lines, head))
            ex_id = int(m.group(1))
            if ex_id not in wanted:
                continue
            got[ex_id] = parse_example(json.loads(line))
            sys.stderr.write("  id %-3d depth %.3f  ok (%d/%d)\n"
                             % (ex_id, ex_id / N_EXAMPLES, len(got), len(want)))

    if n_lines != N_EXAMPLES:
        raise ValueError("file has %d examples, expected %d" % (n_lines, N_EXAMPLES))
    missing = sorted(wanted - set(got))
    if missing:
        raise ValueError("ids not found in the file: %s" % missing)

    with gzip.open(args.out, "wt", encoding="utf-8") as fh:
        for ex_id in want:
            fh.write(json.dumps(got[ex_id]) + "\n")

    size = os.path.getsize(args.out)
    print("wrote %s" % args.out)
    print("  examples : %d  (ids %d .. %d by stride)" % (len(want), want[0], want[-1]))
    print("  depth    : %.3f .. %.3f" % (want[0] / N_EXAMPLES, want[-1] / N_EXAMPLES))
    print("  size     : %.1f MB" % (size / 1048576.0))
    print("  every example re-asserted: 2500 pairs, index == 5*id, answer unique")
    return 0


if __name__ == "__main__":
    sys.exit(main())
