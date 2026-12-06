import json, glob, collections
D = "/content/drive/MyDrive/rc_quantkv_results/"

def load(p):
    return [json.loads(l) for l in open(p)]

# 1. which banked file holds t4096-s1234 rows
print("=== 1. files containing t4096-s1234 rows ===")
for f in sorted(glob.glob(D + "r2_qwen7b*.jsonl")):
    n = 0
    with open(f) as fh:
        for l in fh:
            if '"json-t4096-s1234-0"' in l or '"xml-t4096-s1234-0"' in l:
                n += 1
    if n:
        print(f"  {f.split('/')[-1]}: {n} rows for sample 0")

# 2. full-arm em split by quant, banked vs anchor
print("\n=== 2. full-arm em BY QUANT (the 0.96 vs 0.66 question) ===")
for name in ("r2_qwen7b_main.jsonl", "r2_qwen7b_seeds.jsonl", "anchor_sdpa_4k.jsonl"):
    try:
        rows = load(D + name)
    except FileNotFoundError:
        continue
    agg = collections.defaultdict(list)
    for r in rows:
        if r.get("arm") == "full" and "t4096-s1234" in r.get("sample_id", ""):
            agg[r.get("quant")].append(r.get("em", 0.0))
    for q, v in sorted(agg.items()):
        print(f"  {name:<28} quant={q:<5} n={len(v):<4} em={sum(v)/len(v):.3f}")
    if agg:
        allv = [x for v in agg.values() for x in v]
        print(f"  {name:<28} POOLED over quants n={len(allv)} em={sum(allv)/len(allv):.3f}")

# 3. are the documents identical? compare gold_answer + full_kv_bytes on shared ids
print("\n=== 3. same documents? banked vs anchor, arm=full, shared sample_ids ===")
try:
    bank = {r["sample_id"]: r for r in load(D + "r2_qwen7b_main.jsonl")
            if r.get("arm") == "full" and r.get("quant") == "fp"}
    anch = {r["sample_id"]: r for r in load(D + "anchor_sdpa_4k.jsonl") if r.get("arm") == "full"}
    shared = sorted(set(bank) & set(anch))
    print(f"  shared ids: {len(shared)}")
    same_gold = sum(1 for s in shared if bank[s].get("gold_answer") == anch[s].get("gold_answer"))
    same_bytes = sum(1 for s in shared if bank[s].get("full_kv_bytes") == anch[s].get("full_kv_bytes"))
    print(f"  identical gold_answer : {same_gold}/{len(shared)}")
    print(f"  identical full_kv_bytes: {same_bytes}/{len(shared)}")
    if shared:
        d = [s for s in shared if bank[s].get("gold_answer") != anch[s].get("gold_answer")]
        for s in d[:3]:
            print(f"    DIFF {s}: banked={bank[s].get('gold_answer')!r} anchor={anch[s].get('gold_answer')!r}")
        print(f"  banked profile={bank[shared[0]].get('run',{}).get('profile')} "
              f"backend={bank[shared[0]].get('run',{}).get('attn_backend')}")
        print(f"  anchor profile={anch[shared[0]].get('run',{}).get('profile')} "
              f"backend={anch[shared[0]].get('run',{}).get('attn_backend')}")
        print(f"  paired em: banked={sum(bank[s]['em'] for s in shared)/len(shared):.3f} "
              f"anchor={sum(anch[s]['em'] for s in shared)/len(shared):.3f}")
except FileNotFoundError as e:
    print("  missing:", e)

# 4. DiD independence: do 4k and 16k share gold answers by index?
print("\n=== 4. are 4k and 16k prompts linked? (DiD independence assumption) ===")
a4 = {r["sample_id"]: r for r in load(D + "anchor_sdpa_4k.jsonl") if r.get("arm") == "full"}
a16 = {r["sample_id"]: r for r in load(D + "longctx_sdpa_16k_matched.jsonl") if r.get("arm") == "full"}
match = tot = 0
for k, r in a4.items():
    k16 = k.replace("t4096", "t16384")
    if k16 in a16:
        tot += 1
        if r.get("gold_answer") == a16[k16].get("gold_answer"):
            match += 1
print(f"  index-matched pairs: {tot}, identical gold_answer: {match}")
print("  -> if ~0, 4k and 16k prompts are independent and the DiD SE is right.")
print("  -> if ~all, items are linked and a prompt-level paired DiD is required.")
