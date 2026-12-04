# Review 2 tracking -- keyed to the professor's 12-point email

Source: his email after our 30 Nov resubmission. This supersedes the inferred
item list used earlier in `review2_findings.md`; where that file says "Item N",
it means the OLD inferred numbering, not these numbers. His closing instruction:
"Do not spend the next revision mainly on rewriting. Concentrate on the missing
experiments." Review 1 (24 points) remains the long-form version; its priority 7
and this email's 1-7 agree.

STATUS KEY: DONE = verified in a file I have opened this round.
UNVERIFIED = a file exists on Drive whose name suggests coverage, not yet opened.
PARTIAL = covered in part, gap named. OPEN = not started.

| # | His ask (condensed) | Status | What exists / what is missing |
|---|---|---|---|
| 1 | 2nd serious LLM (Llama-3.1-8B **or** Qwen2.5-7B), SnapKV vs multipliers vs quotas, 20%+30%, fp16+INT4 | UNVERIFIED | `r2_qwen7b_T1800.jsonl`, `r2_qwen7b_T4096.jsonl`. Qwen2.5-7B satisfies the "or", so Llama is NOT required. Must confirm a multiplier arm is present at both budgets in both precisions at n>=200. |
| 2 | Public benchmark: InfiniteBench kv_retrieval or RULER | OPEN | The single largest acceptance risk. Nothing run. |
| 3 | n >= 200-500 on principal comparisons | PARTIAL | n=200 on the review-2 sweeps; the paper's headline tables are still n=50. The draft tables must be regenerated from the n=200 rows. |
| 4 | Long context 4K / 8K / 16K+ | PARTIAL | 4K banked (`r2_qwen7b_T4096`). 8K+ blocked by eager attention memory -> needs window-only scoring. |
| 5 | Probe: VALUE-span recall, complete-answer-span recall, span F1, tune decision margin; show whether better VALUE recall -> better accuracy | PARTIAL | **FINDING 8 answers the mechanism**: the probe evicts the queried record id preferentially (d_id +0.404 matched vs d_value only +0.037). The named metrics and the margin sweep are OPEN. |
| 6 | Re-run attention bias, preserve raw outputs/seeds/configs/scripts; regenerate the table automatically | UNVERIFIED | `r2_bias_phi3.json` exists. Must confirm it holds per-format raw stats + seeds + config AND that `tab_bias.tex` is script-generated, not transcribed. |
| 7 | Overhead: prefill latency, probe latency, quota-alloc time, quant time, decode tok/s, peak GPU mem | OPEN | Draft explicitly says no latency/throughput is reported. |
| 8 | Quota sensitivity: sweep qVALUE 0.5-0.9, report accuracy AND retention | UNVERIFIED | `r2_quota_sweep.jsonl`. Must confirm it varies qVALUE, not only alpha_KEY. |
| 9 | Random eviction as a formal baseline in the main table | UNVERIFIED | `r2_random.jsonl`. Must confirm same n/budgets as the main table and >1 seed. |
| 10 | INT4 across all 8 formats | UNVERIFIED | `r2_quant_formats.jsonl`. Must confirm all 8 under INT4. |
| 11 | Prose / unstructured negative control | PARTIAL | `r2_sentence_kv.jsonl` measures 0.150 delimiter density -- a low-density STRUCTURED control, not prose. A real zero-markup set is OPEN. Must be shown by equivalence (TOST with a pre-stated margin), not by p>0.05. |
| 12 | Novelty table vs Ada-KV, PyramidKV, GraceKV, MemDecay, SepLLM, KVP | OPEN | Local `Papers/2607.13205v1.pdf` is the antecedent (structural-role bias). `Papers/2605.09490v1.pdf` = semantics-aware memory hierarchy. GraceKV and MemDecay are NOT local and their IDs need verifying at fetch time. |

## Contributions cut (Review 1 #9) -- RESOLVED, no decision needed

He names the four verbatim, so this was never ours to choose:
1. Quota vs reweighting mechanism.
2. Quotas remain useful under INT4.
3. Benefit depends on schema density.
4. Oracle -> learned-role analysis identifies the practical bottleneck.

Contribution 4 **is** FINDING 8. Multipliers, mixed precision, the attention-bias
replication and the other negative results become supporting results, not
contributions.

## Risks to state as limitations rather than fake

- 16K+ context, and Llama specifically (gated weights; Qwen2.5-7B satisfies his "or").
- Any item the inventory shows is thinner than his wording requires.

## Reproducibility debt (Review 1 #23, and the reason item 6 exists)

Every `r2_*` result lives only on Google Drive. Drive silently unmounted mid-run
on 2026-12-04 and 1400 rows were nearly lost. These files must be in the repo
before anything is regenerated from them. `feats_phi3.pt` (813 MB) must stay out
-- over GitHub's limit. Review 1 #23 also wants a PUBLIC ANONYMOUS repo; the
current remote carries the author's name and commit identity, so an anonymized
mirror is needed at submission time, not this repo.
