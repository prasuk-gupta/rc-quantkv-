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
| 7 | **PARTIAL -- latency DONE, memory OPEN** | Verified per-arm (Cell 13, 0/200 identical): `compress_seconds` (quota allocation ~13 ms, ~0.4% of a 3.70 s prefill), `decode_seconds`, `decode_tokens_per_second` (+19% full->compressed). Verified shared and unusable per-arm (200/200 identical): `peak_memory_mb`, `prefill_peak_memory_mb`, `prefill_seconds`. Remaining: a real peak-memory measurement (separate process per arm), probe latency from the Phi-3 `id_probe` rows, and the eager-attention disclosure. |
| 8 | Quota sensitivity: sweep qVALUE 0.5-0.9, report accuracy AND retention | UNVERIFIED | `r2_quota_sweep.jsonl`. Must confirm it varies qVALUE, not only alpha_KEY. |
| 9 | Random eviction as a formal baseline in the main table | UNVERIFIED | `r2_random.jsonl`. Must confirm same n/budgets as the main table and >1 seed. |
| 10 | INT4 across all 8 formats | UNVERIFIED | `r2_quant_formats.jsonl`. Must confirm all 8 under INT4. |
| 11 | Prose / unstructured negative control | PARTIAL | `r2_sentence_kv.jsonl` measures 0.150 delimiter density -- a low-density STRUCTURED control, not prose. A real zero-markup set is OPEN. Must be shown by equivalence (TOST with a pre-stated margin), not by p>0.05. |
| 12 | Novelty table vs Ada-KV, PyramidKV, GraceKV, MemDecay, SepLLM, KVP | OPEN | Local `Papers/2607.13205v1.pdf` is the antecedent (structural-role bias). `Papers/2605.09490v1.pdf` = semantics-aware memory hierarchy. GraceKV and MemDecay are NOT local and their IDs need verifying at fetch time. |

## VERIFIED STATUS after opening every r2 file (2026-12-04)

| # | Verdict | Evidence |
|---|---|---|
| 1 | **DONE** | `r2_qwen7b_main.jsonl`, sweep `model2_main`, run 2026-12-04, 83 min on an L4. Qwen2.5-7B-Instruct, T=4096, json+xml, **n=200/cell**, arms full / snapkv / `rc_snapkv:suppress_key` (multipliers) / `rc_quota:paper_no_key`, budgets 0.2 and 0.3, **fp16 and INT4** -- his wording satisfied term for term. Instrumentation gate: fp `full` needle_ret = 1.000. Monotone ordering at every cell: snapkv < multipliers < quotas. |
| 2 | **OPEN** | Nothing. The single largest acceptance risk. |
| 3 | **DONE on the principal comparison** | Phi-3 review-2 sweeps n=200-300/cell; Qwen now n=200/cell via `model2_main`. The older n=50 (T1800) and n=100 (T4096) Qwen files remain as secondary context only. Remaining: regenerate the draft's headline tables from the n=200 rows. |
| 4 | **PARTIAL** | 4K banked with int4+int2. 8K/16K open; blocked by eager attention memory. |
| 5 | **PARTIAL** | FINDING 8 gives the mechanism. Named metrics (VALUE-span recall, complete-answer-span recall, span F1, % perfect spans) and the margin sweep: OPEN. |
| 6 | **PARTIAL -- one line from done** | `r2_bias_phi3.json` HAS `config`, `per_layer`, `per_sample_spread`, `token_role_counts`, `summary`. But `paper/tab_bias.tex` is generated by `scripts/make_paper_tables.js` from **`figures/week4/numbers_phi3.json`** -- the OLD lineage. The re-run exists and the table still does not derive from it. Repoint the generator. |
| 7 | **OPEN** | Draft states no latency/throughput is reported. |
| 8 | **DONE** | `r2_quota_sweep`: arms `value_050/060/070/075/080/090`, n=200/cell, accuracy and retention both in rows. Caveat: 2 formats, fp only, oracle only. |
| 9 | **DONE, one caveat** | `r2_random`: `random` arm, all 6 budgets, n=200/cell. **Single seed (1234)** -- random eviction above all others deserves >1 seed. 2 formats. |
| 10 | **DONE** | `r2_quant_formats`: all 8 formats, fp+int4, budgets 0.2/0.3, n=480/cell. |
| 11 | **PARTIAL** | `r2_sentence_kv` n=300, but `sentence_kv` measures 0.150 delimiter density -- a low-density STRUCTURED control. Genuine zero-markup prose: OPEN. Must be shown by equivalence (pre-stated margin, TOST), not p>0.05. |
| 12 | **OPEN** | `Papers/2607.13205v1.pdf` = the antecedent (structural-role bias). `Papers/2605.09490v1.pdf` = semantics-aware memory hierarchy. GraceKV and MemDecay not local. |

Every r2 file carries **no `run_metadata` line** (meta_lines=0) -- the provenance
helper shipped after they were produced. New runs will have it; these will not.
State that rather than implying uniform provenance.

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

---

## Item 12 -- antecedent paper read in full, 2026-12-05

`Papers/2607.13205v1.pdf` = Soumil Mandal, "Adaptive Filtering of the KV Cache: Diagnosing and
Correcting Structural-Role Bias in LLM Inference", arXiv:2607.13205v1, 14 Jul 2026.

**This is not a loose antecedent. It is the paper our method extends, and it already owns four
things we had been treating as contributions.**

| We had been calling this ours | Status in Mandal 2026 |
|---|---|
| Role-conditional budget quotas over SnapKV's windowed score | **Theirs.** Algorithm 1, "Role-conditional KV allocation": per-role top-ceil(alpha_r * B * n_kv) with slack redistributed from saturated buckets. Identical in structure to `rc_quota:paper_no_key`. |
| Quotas beat score reweighting | **Theirs.** Their alpha_KEY=0 policy is exactly our `paper_no_key`; their Table 3 shows combined > SnapKV > H2O. |
| The 6-role taxonomy (KEY/VALUE/DELIM/HEADER/PROSE/WS) | **Theirs**, Sec. 3. |
| The linear role probe collapses the gain (our FINDING 7) | **Theirs**, Sec. 6: "swapping probe for parser labels drops downstream EM by 18-32 points (0.98 -> 0.66 at ctx 16k, B=0.30)", despite 0.9952 held-out accuracy. Our FINDING 7 **replicates** this; it does not discover it. |

This confirms and sharpens what was already recorded in the prior-art note. It does not invalidate
the project -- it relocates the novelty.

**What Mandal explicitly leaves open, in their own Conclusion (Sec. 7, Limitations/future work):**
"Adding block-context features to the probe ..., **extending to 4-bit KV quantization**, and
**validating on real schema-dense corpora (RAG, API logs, LongBench-style table QA)** are future work."

That is our paper. Two of the three are the professor's items 1 and 2.

**Where our results genuinely differ from theirs, and these are the defensible contributions:**

1. **The INT4/INT2 interaction.** Named future work in Mandal. We have it at n=200 on two models,
   with the non-obvious result that quota accuracy is flat across precision (FINDING 9) **on an
   unchanged kept set** -- quantization cannot alter which tokens are kept, so the question is
   whether the retained-token advantage survives lossy value reconstruction. It does.
2. **Qwen2.5-7B positive where Mandal reports none.** Their Table 5 marks claims C8 (super-additive
   composition) and C9 (over-baseline lever) as **absent on Phi-3 and Qwen**, and their
   combined-vs-SnapKV margin at B=5% is **+0.00 on Qwen**. We measure quota-over-SnapKV of
   **+0.220 at B=0.2 fp (p=1.0e-09)** and **+0.255 at B=0.2 INT4 (p=1.6e-11)** on Qwen2.5-7B.
   This is a real disagreement, not a bigger version of their result. Likely causes to state and
   test: different budget regime (they report B=5%, we 20-30%), different task (their leaf-value
   EM on `synthetic_json` vs our record-id needle retrieval), and ctx 4K vs 16K. **We must not
   present this as a contradiction until we have checked the budget regime** -- at B=0.05 our own
   Phi-3 data showed a floor null.
3. **FINDING 8, the record-id mechanism.** Mandal diagnoses *which role* is over-retained
   (KEY over VALUE). We find that under a learned probe the specific casualty is the **queried
   record's id span** (d_id +0.404 matched, McNemar p=0.00018) and that this is not a generic VALUE
   deficit (d_value only +0.037). That is a finer-grained diagnosis than theirs and is, as far as
   this read shows, new.

**Consequences for the draft, to be actioned:**
- Contribution 4 as quoted in Review 1 #9 ("oracle -> learned-role analysis identifies the
  practical bottleneck") must be **demoted from a contribution to a replication** of Mandal Sec. 6,
  with FINDING 8's id-span mechanism promoted in its place.
- The novelty table (item 12) must put Mandal first, not Ada-KV/PyramidKV, and must quote their
  future-work sentence verbatim as the gap statement.
- Their Sec. 6 also reports probe inference at **0.04 s/prompt vs 1.94 s for the parser** -- a
  directly citable number for our item 7 probe-latency gap.
- Risk to disclose: a reviewer who knows this paper will ask what is left. The answer must be
  crisp -- quantization interaction, a second task regime where the effect survives, and the
  id-span mechanism. If we cannot deliver item 2 (real corpus), the answer thins considerably.

## Mandal reconciliation -- comparability CHECKED 2026-12-06; one open risk remains (see FINDING 11)

`model2_lowbudget` (`r2_qwen7b_lowbud.jsonl`, 2800 rows, n=200/cell, 80 min L4,
no `budget_clamped` warnings) tested B=0.05/0.10 on Qwen with the same 200 prompts
and arms as `model2_main`.

Result: the quota-over-SnapKV ordering SURVIVES at Mandal's own B=5%, with a
perfectly one-sided 21-0 discordance in fp16 (p=9.54e-07, inside the Bonferroni
threshold of 0.0021 for 24 tests). The budget-regime confound is ruled out.

Consequence for the draft: contribution 2 is NOT yet claimable. Ruling out the
budget level answers "did we test the same regime?" but not "are we comparing the
same thing?". Three questions must be answered from their Table 5 / C9 first:
(a) is their "combined" arm quota-like or reweighting-like? (b) oracle roles or
probe? (c) is their B measured against the same denominator as ours, with or
without the protected window excluded?
If their "combined" arm is reweighting-like, then our MULTIPLIER result at B=0.05
(10-2, p=0.039, non-clearing) AGREES with their +0.00, and the contradiction
narrows to quotas specifically -- a narrower but still publishable claim. Once
answered, the claim carries three conditions -- it is an
oracle-role result, it must be presented as a non-monotone budget CURVE peaking at
B=0.10-0.20 rather than a single number, and the setup differences from Mandal must
be stated plainly rather than implying their measurement is wrong.

See FINDING 10 in review2_findings.md for the full tables.

## GPU-type discipline -- recorded 2026-12-06

PROVENANCE, confirmed by the user 2026-12-06. Every Colab output up to and
including 5 Dec 2026 is from an L4 (and before that a T4 for Phi-3). Everything run
on 6 Dec 2026 is from an A100. Concretely:
  L4   : r2_qwen7b_main.jsonl, r2_qwen7b_lowbud.jsonl  (seed 1234), all Phi-3 work
  A100 : r2_qwen7b_seeds.jsonl (seed 777), r2_qwen7b_seed999.jsonl (seed 999)

CONSEQUENCE FOR FINDING 13. The three-seed corpus SPANS TWO GPU TYPES. The pooled
accuracy analysis is unaffected -- em/contains/needle_ret/kept_tokens are
GPU-invariant, which is why the seeds pool legitimately. But any timing or memory
figure computed over those three files would silently average L4 and A100 hardware.
Never compute telemetry from the pooled seed corpus. If a timing number is wanted
for the Qwen curve, take it from seed 1234 alone (L4) or from seeds 777/999 alone
(A100), and name the GPU.

Accuracy metrics (`em`, `contains`, `needle_ret`, `kept_tokens`) do not depend on
which GPU produced them, so accuracy rows from different GPUs may be stacked into
one curve.

Item 7 telemetry (`compress_seconds`, `decode_seconds`, `peak_memory_mb`,
`prefill_seconds`) IS GPU-specific. The banked overhead numbers -- compress 0.0435 s
quota vs 0.0303 s snapkv, peak 15319 -> 14908 MB -- are L4 numbers. Item 7 must be
completed entirely on the L4 and the paper must name the GPU. Do not mix an A100
timing row into that table.

Separately: the L4 OOM-retried on roughly half of all prompts (visible throughout
the model2_main and model2_lowbudget logs). The retries change no result -- the
allocator retries and succeeds -- but they inflate wall time, which is why 200
prompts took 80 min. An A100 should remove them.

## Seed replication -- COMPLETE 2026-12-06 (seeds 1234 / 777 / 999, n=600)

STATUS: `model2_seed777` ran 2026-12-06 on A100, 5200 rows in 107 min, written to
`r2_qwen7b_seeds.jsonl`. Gate passed (fp full needle_ret = 1.000), no
`budget_clamped` warnings, all sample_ids carry s777. Pooled n=400 analysis is
FINDING 12 (interim, n=400). `model2_seed999` then ran 2026-12-06 on A100, 5200
rows in 108 min, to `r2_qwen7b_seed999.jsonl`. The pre-specified n=600 analysis is
FINDING 13: arm ordering holds 24/24 and ALL THREE contrasts clear 0.0021 in 8/8
cells. The third seed OVERTURNED FINDING 12's CLAIM 3 (multipliers-vs-SnapKV did
not really fail at B=0.05) and the mechanism argument built on it is retracted.

TO DISCLOSE IN THE PAPER: n=600 was pre-specified (both sweeps committed in
1d3aa71 before any seed data); one interim look at n=400 was reported; stopping at
n=400 was proposed on cost grounds before that look and then reversed, partly to
add power to the marginal multiplier cells -- which is optional continuation, and
the named marginal cell is the one that flipped; no formal stopping rule; p-values
uncorrected for the interim look. Two sensitivity checks in FINDING 13 show no
conclusion depends on it (48-test threshold 0.00104, all cells still clear; and
seed 999 alone clears the overturned cell at 6.1e-05 / 1.2e-04).

MEASURED THROUGHPUT, correcting the earlier estimate in this section: A100 ran at
~1.23 s/row (5200 rows / 107 min) against the L4's ~1.71 s/row (2800 rows / 80
min) -- about 1.4x faster, not equal. Accuracy is GPU-invariant so seeds may run
on either. Item 7 telemetry stays L4-only.


`model2_seed777` and `model2_seed999`: the whole Qwen budget curve
(B=0.05/0.1/0.2/0.3, fp + int4, 4 arms) re-drawn at two further seeds, taking
n=200 -> n=600 per cell. 5200 evals each; ~150 min per seed on L4, est. 75-90 min
on A100.

Why this is the top GPU priority: every sweep in this project used seed 1234, so
every p-value we report -- the 21-0 result at B=0.05 included -- is conditional on
one prompt draw. That is the most obvious question a reviewer can ask and we
currently cannot answer it.

`sample_id` embeds the seed, so the new rows cannot collide with banked rows and
all three seeds can share one results file.


### Update after reading Mandal in full (FINDING 11)

Arms correspond (their "combined" IS our quota arm, alpha_KEY=0) and both use
parser/oracle labels, so the comparison is valid. The contradiction is with ONE
sentence of theirs -- combined-vs-SnapKV at B=5% on Qwen, +0.00 against our +0.105 --
not with their Table 5 C9, which is about beating the FULL CACHE and which we never
claimed to do. Any draft text citing C9 as the thing we contradict must be struck.

Two risks remain, in order of severity:
1. Context length: theirs 16k, ours 4k. Their own role-density argument makes this
   a plausible explanation for the whole disagreement. Item 4 is the experiment that
   would settle it, which raises item 4's priority.
2. Budget denominator (before or after sinks + protected window) is unstated in
   both papers. Flag as a limitation; not settleable from their PDF.

Their Table 4 withdrew one of their own single-seed effects as "a lucky draw, not a
property". Our whole curve is seed 1234. `model2_seed777`/`model2_seed999` are now
mandatory, not optional.

## Item 4 (long context) -- DESIGN, 2026-12-06. Not yet implemented.

THE UNLOCK. `WINDOW_METHODS = ("snapkv", "rc_snapkv", "rc_quota")` is exactly the
three arms in every long-context comparison, and they read only `attn_window`.
The full (heads, q, k) matrix exists solely to build `attn_colsum` for h2o / vatp
/ rc. So the window rows can be recomputed from Q[-win:] and the cached post-RoPE
K at O(win*T) instead of O(T^2).

THE COMPLICATION that makes this more than a scoring change: eager attention
materialises the full q x k matrix regardless of `output_attentions`. At 16k with
28 heads that is ~30 GB in one layer. So long context forces the PREFILL onto
SDPA, which changes the KV cache and every hidden state -- not just the scores.
SDPA and eager accumulate differently and the drift compounds over 28 layers, so
even the `full` arm's `em` can move. This is a backend change, not a refactor.

PARITY GATE -- two separate jobs; the banked T=1800 rows cannot do either alone.
1. Recompute correctness, internals held identical. Run the normal EAGER forward
   and, in the same pass, compute the window recompute; compare against the
   recorder's `attn_window`. Isolates our math from backend drift.
   Pass condition: identical kept sets for all three arms at all four budgets.
   Any mismatch must be demonstrated to be a near-tie.
2. Backend drift, SDPA vs eager. Measure, do not expect identity. Report kept-set
   Jaccard per arm and budget plus paired `em` agreement INCLUDING the full arm,
   on a small Qwen n at 4096.

RECOMPUTE RECIPE -- must copy eager's dtype path exactly or kept sets flip at
near-ties:
- Q: forward hook on `q_proj`, keep `output[:, -win:, :]` (includes Qwen's q bias).
  cos/sin from a `self_attn` pre-hook with `with_kwargs=True` reading
  `position_embeddings`, sliced to the last win. Use the modeling module's own
  `apply_rotary_pos_emb`; do NOT reimplement RoPE.
- K: post-RoPE keys from `out.past_key_values` after the forward (pre-quant,
  which is what eager scored).
- GQA: Qwen2.5-7B is 28 query heads / 4 KV heads -- `repeat_kv` BEFORE the matmul,
  then mean over all 28 query heads as the recorder does. Phi-3-mini is 32/32, so
  a Phi-3 parity check never exercises repeat_kv: GATE ON QWEN.
- Order: matmul in model dtype -> / sqrt(head_dim) -> causal mask (window row i at
  absolute position T-win+i sees keys <= that position, so the last win x win
  block is triangular) -> softmax(dtype=float32) -> cast to model dtype -> back to
  fp32 -> sum over window rows -> mean over heads.

CONSEQUENCES FOR THE EXPERIMENT PLAN:
- The 4k -> 8k -> 16k curve must use ONE backend. Banked 4k rows are eager, so a
  16k SDPA result compared against them mixes context effect with backend effect.
  A 4k ANCHOR must be rerun on the new backend. This is new GPU work.
- The anchor needs its OWN results file: its sample_ids are identical to the
  banked eager ones, so sharing a file would skip every prompt on resume and
  silently reuse eager rows as the anchor. Record score mode and attention
  backend in every row.
- Backend is fixed at model construction, before `sweep_config` runs, so it needs
  a CLI flag or profile field, not a sweep key. Window mode must refuse h2o/vatp/
  rc (no attn_colsum) and allow full/random.
- Leave the eager recorder path byte-for-byte untouched; new path off by default
  so the 599 tests pass unedited.
- Verify `_logits_kwargs` limits prefill logits to the last position: full logits
  at 16k x 152k vocab is ~5 GB in bf16.
- `RoleConditionalCache` is built around eager's causal mask (see its lines 49 and
  569: get_seq_length stays physical, layer 0 sizes the mask). Run the cache tests
  under SDPA and verify true-position decode before trusting any long-context row.
- Pin and assert the transformers version in window mode: whether `self_attn`
  receives `position_embeddings` as a kwarg is version-dependent. Local venv is
  4.46.3; the Colab pip step may differ.
- Pilot a handful of 16k prompts for timing before choosing n (Mandal used n=50).

ORDER OF WORK: job-1 unit tests on tiny random Qwen2 (GQA) and Llama configs, CPU,
fp32 and bf16 -- no credits. Then job 1 on real Qwen at 4096, small n. Then job 2.
Then the 4k anchor. Only then 8k and 16k.

### Item 4, Stage 1 parity -- acceptance criterion (pre-committed 2026-12-06)

WRITTEN AFTER RUN 1 FAILED AND BEFORE RUN 2 WAS EXECUTED. Recorded here so the
bar cannot be read as having been chosen to fit whatever run 2 returned.

Run 1 (commit `ada2477`, Qwen2.5-7B, A100, bf16, 3000 tokens, 20 prompts):
21 of 240 kept-set comparisons mismatched, worst per-layer score delta
3.293e-02 against a 2e-03 ABSOLUTE tolerance, clustered at layers 0 and 27.
CPU/fp32 and Qwen-0.5B passed at 1.9e-06.

Two things about run 1's gate were wrong, independently of the defect it found:

1. The absolute 2e-03 score tolerance is unmeetable by correct code.
   `attn_window` sums 32 query rows of attention probability. At an attention
   sink one position can hold most of each row's mass, so its summed score
   reaches ~28. Probabilities are cast to the model dtype before summing, so
   each term is bf16-quantised; one bf16 ulp at 0.9 is ~0.0039, and eight such
   rows differing by one ulp already exceeds 2e-02. The tolerance is now
   RELATIVE to each position's own magnitude (`--score-rtol`, default 2e-03).

2. The mismatch diagnostic reported the spread of the symmetric-difference
   positions, which cannot distinguish a near-tie swap from a wrong ranking. It
   now reports the EAGER score of the token that fell out, the eager score of
   the token that came in, their gap, and one bf16 ulp at that magnitude.

PASS requires BOTH:
  (a) zero kept-set mismatches -- the kept set is what every claim in the paper
      rests on, so this is not negotiable; and
  (b) worst RELATIVE score difference <= 2e-03.

If (b) holds but (a) shows residual mismatches, the fallback -- stated now, not
later -- is that the recompute is accepted ONLY if both of the following hold:
  (i)  an fp32 run on the same model and GPU, with TF32 asserted off, reaches
       <= 1e-05 relative, establishing the logic is correct at 7B/GQA/GPU; and
  (ii) EVERY bf16 mismatch is a swap whose eager-score gap is within one bf16
       ulp at that magnitude, i.e. reported as NEAR-TIE.
Under (i)+(ii) the flips are a property of any O(win*T) recompute in bf16, not
a defect, and they must be reported in the paper alongside the stage-2 SDPA
backend drift, which is the same kind of noise at larger scale. If fp32 FAILS,
there is a logic bug (mask offset, RoPE positions, GQA pairing) that the
`q_proj` fix never touched, and no tolerance may be loosened to accommodate it.

What run 2 tests: commit `b20c4f6` stops recomputing `q_proj` on the window
slice and captures the model's own `q_proj` output instead. NOTE that this is
still a hypothesis about run 1's cause, not a confirmed diagnosis -- the Q.K^T
matmul also has a different M dimension in the window path (32 vs T), so it
remains shape-dependent and could by itself produce run 1's deltas. The fp32
run is what would settle it. The CPU test suite cannot discriminate either way:
all 630 tests passed before and after the fix.

## Item 2 (public benchmark) -- ROLE-MAPPING PRE-REGISTRATION, 2026-12-08

Written BEFORE any InfiniteBench data is loaded or any run is performed, for
the same reason as the Stage 1 parity criterion: the choice below determines
the result and must not be made after seeing numbers.

### The trap

InfiniteBench Retrieve.KV ("kv_retrieval") is a JSON object of unique
key -> value pairs, and the question names a KEY whose VALUE is the answer.
The JSON key is therefore the LOOKUP HANDLE for the answer.

Our quota arm `rc_quota:paper_no_key` sets q_KEY = 0, i.e. it evicts every
KEY token; the multiplier arm scales KEY scores by 0.1. If the JSON keys are
labelled KEY, both arms destroy the handle that identifies the answer, and the
quota arm would collapse. That collapse would measure OUR ROLE MAPPING, not
budget reservation versus score reweighting. Reporting it as an item-2 result
would be invalid.

This does NOT arise in our synthetic data, where KEY tokens are schema field
names repeated across records and record identity is carried by an id VALUE.
FINDING 8 is precisely the id-eviction effect, and ids there are VALUEs.

### What our own taxonomy says

`paper/methodology.tex:169` defines the three roles as DELIMITER
("punctuation and markup"), KEY ("a field name") and VALUE. A unique
per-pair UUID is not a field name. Under the paper's own published
definition, Retrieve.KV's JSON keys are DATA, not KEY tokens, and the task
contains NO schema KEY tokens at all.

### Pre-registered decision: report BOTH mappings, primary = definitional

* MAPPING D (DEFINITIONAL, PRIMARY). Quoted UUID before `:` -> VALUE;
  quoted UUID after `:` -> VALUE; braces, quotes, colons, commas and
  whitespace -> DELIMITER. No KEY tokens exist. Consequence: q_KEY is
  vacuous here and the experiment tests the DELIMITER-vs-VALUE allocation
  only. This is the honest test of the method on this benchmark and is the
  number we will headline.
* MAPPING S (SYNTACTIC, SECONDARY). Quoted string before `:` -> KEY, as a
  deployed probe trained on schema data would most likely label it.
  Consequence: the KEY-suppressing arms evict the lookup handles and are
  expected to degrade badly.

Both will be reported. The contrast between them is itself informative: it
measures how much the method depends on the role DEFINITION rather than on
the allocator, which is a question Review 2 did not ask but a reviewer may.
Predicting now, so it is on record: we expect MAPPING S to hurt the
KEY-suppressing arms substantially, and we will NOT present that as a
failure of the method.

### Other pre-registered choices

* TRUNCATION. The official task averages ~90k tokens, beyond our hardware.
  We subsample KEY-VALUE PAIRS with a fixed seed, always retaining the
  queried pair, preserving original order and separators. The paper will
  call this "InfiniteBench Retrieve.KV subsampled to N pairs" and give the
  official length, never plain "InfiniteBench".
* We use the benchmark's own examples, its own `input` question and its own
  `answer`, n >= 200 of the 500 available, which also puts item 3's sample
  size on public data.
* The answer string must occur EXACTLY ONCE in the truncated context; this
  is asserted per example, not assumed, and the needle depth is recorded.
* GATE BEFORE ANY GPU TIME. A free CPU smoke test (cpu_pilot profile,
  Qwen2.5-0.5B, ~10 examples) must show the quota arm does not collapse
  under MAPPING D. If it does, the mapping is wrong and no L4 time is spent.

### Item 2 -- MEASURED FORMAT of InfiniteBench Retrieve.KV, 2026-12-08

Read from the real file by HTTP range request (no dataset download), not from
any paper's example. Three facts contradict what a reasonable guess would
have produced, and the fourth is a sampling trap.

1. THERE IS WRAPPER TEXT. `context` begins `JSON data:\n{` -- so
   `json.loads(context)` RAISES. The loader must slice from the first `{`.
2. `answer` IS A LIST (`['5e6b...']`), not a string.
3. Keys AND values are both 36-char UUIDs. This confirms the role
   pre-registration above: the keys are unique per-pair data, not field
   names, so MAPPING D (no KEY tokens) is correct under the paper's own
   definition at methodology.tex:169.
4. Fields are `id, context, input, answer, options`; the question is
   `\nKey: "<uuid>"\nThe value associated with the specified key is: `.
   Every example has EXACTLY 2500 pairs and ~200,011 context chars.
   File: 105,107,890 bytes, 500 examples, ~210,216 bytes each.

### THE SAMPLING TRAP -- needle depth is a deterministic sweep, not random

Verified at three widely separated points in the file:

| example id | queried-key index | depth |
|---|---|---|
| 0   | 0    | 0.000 |
| 250 | 1250 | 0.500 |
| 495 | 2475 | 0.990 |

and ids 0..13 give indices 0, 5, 10, ... 65. So exactly:

    queried_key_index = 5 * id        depth = id / 500

CONSEQUENCE, and this is why it is recorded before any run: taking "the
first 200 examples" -- the obvious subsample, and what n>=200 invites --
tests ONLY needles in the first 40% of the document. For a cache-EVICTION
paper that is not a minor bias. Sink tokens are always protected, so early
needles are systematically easier for every arm, which would inflate all
accuracies AND could distort the between-arm comparison, since the arms
differ precisely in what they retain outside the protected regions.

PRE-REGISTERED SAMPLING RULE: select example ids by uniform stride over the
full 500, `ids = [round(k * 500 / n) for k in range(n)]`, giving depth
coverage 0.000-0.998 at any n. Record `needle_depth = id/500` on every row so
the depth distribution is auditable after the fact and can be regressed
against accuracy. NEVER use a contiguous id prefix.

This also gives item 2 something the synthetic generator cannot: a needle
depth axis that is exact rather than approximate, on public data.

## Items 6 and 7: closed (see FINDING 18 and its corrections)

**Item 6 (re-run the Phi-3 attention-bias experiments, "This is essential",
preserve raw outputs).** Closed without a re-run, because the artefacts were
recovered rather than lost. The six per-format files are archived under
`artifacts/` with a sha256 per file in `artifacts/MANIFEST.json`. All 42
values the table reports (6 formats x 7 quantities) reproduce from them at the
precision the paper prints, and `scripts/make_paper_tables.js` now derives the
table from the artefacts and asserts the agreement on every run.
`paper/tab_bias.tex` regenerated byte-identical, which is the strongest
possible statement about the original transcription.

Be exact when describing this to the professor: the per-format table is
*recovered original output* at n=8 documents per format. The only true re-run
is `artifacts/r2_bias_phi3.json` (json_nested, n=48), which is a separate,
larger-sample confirmation of the same non-replication. Do not present the
recovery as a re-run.

The probe-quality table is *not* closed the same way. Its per-format breakdown
was not among the recovered files, so it remains transcribed. The probe
checkpoint was recovered and its stored held-out report gives macro-F1
0.9474, matching the reported 0.947, so the headline is corroborated and the
per-format rows are not. The paper says exactly this.

**Item 7 (computational overhead: prefill, probe, quota allocation,
quantization, decode tok/s, peak memory).** Closed. All six were already
recorded on every result row by `src/eval/needle.py`, under a comment naming
item 7, so no GPU time was needed. An earlier note in this document said peak
memory was missing; that was read off the older headline file only and was
wrong. `scripts/report_cost.py --check` reproduces every figure in
`tab_cost`, `tab_throughput` and `tab_memory` and exits non-zero on drift.

The note above that "item 7 telemetry stays L4-only" is superseded. Telemetry
exists for the T4, the L4 and the A100, and it is reported per accelerator,
never pooled. That separation is load-bearing rather than pedantic: the decode
throughput effect of compression is negative on the T4 and the A100 and
strongly positive on the L4 at long context, so a pooled figure would have
been wrong in both directions.

Two cost components stay open and the paper says so: end-to-end serving
throughput under concurrent requests (every measurement here is
single-stream), and the cost of a fused scoring kernel (none is implemented).

---

## Items 8-11 audited against the PAPER, not the artifacts, 2026-12-08

The tables at the top of this file are stale and should not be used to
report status. Four items were marked DONE on the strength of an artifact
existing in `artifacts/`. Grepping the paper showed none of the four had
been written up. "Marked done and absent from the paper" is the worst of
the two states, because it is invisible to a reader and to us.

| # | Was | Now | Paper location |
|---|---|---|---|
| 8 | DONE | DONE, written up | `sec:results:quotasweep`, `tab:quotasweep` |
| 9 | DONE | DONE, written up | `sec:results:random`, `tab:random` |
| 10 | DONE | DONE, written up | `sec:results:int4formats`, `tab:int4formats` |
| 11 | PARTIAL | PARTIAL, written up | `sec:results:lowdensity`, `tab:lowdensity` |

Each has a generator with `--check`: `make_random_table.py`,
`make_item8_10_tables.py`, `make_item11_table.py`.

### What the write-ups found that the artifacts alone did not

1. **Item 8 locates no interior optimum.** Accuracy rises monotonically to
   the top of the swept range. q_VALUE=0.90 beats the paper's 0.75 by a
   further 0.125 at B=0.2. The headline numbers were NOT retuned: the
   turnover point is outside the sweep and at 0.90 the delimiter quota is
   already down to 0.10. Also: 0.75 is not inherited from Mandal. Their
   0.70:0.20 renormalises to 0.78 over the two roles we keep.

2. **Item 10's INT4 null is budget-dependent.** Free at B=0.2 across all
   eight formats. At B=0.3 the discordant pairs lean against INT4 (7/11)
   and json and xml lose 0.050 and 0.017, which agrees with the main
   sweep's 0.080 +/- 0.076 rather than with "free". Stated as a small cost
   neither n can separate from zero.

3. **A per-format capability ceiling confounds the ACCURACY view of
   density.** Full-cache accuracy is 0.117 (csv), 0.350 (markdown_table)
   and 0.367 (html_table) against 0.867-0.917 on json/xml/yaml/logfmt.
   Accuracy gain cannot exceed what the model can do uncompressed.
   Density and ceiling are nearly independent (r=0.16), so it is noise,
   not a rival explanation. Expressing gain as a fraction of each
   format's own full-cache score lifts r from 0.71 to 0.90 at B=0.2, and
   html_table stops being an outlier (0.455 vs json's 0.462). POST-HOC:
   chosen after seeing csv's 0.117, and labelled as such in the paper.

4. **The csv falsification survives, and the reason matters.** I expected
   to have to withdraw it. `tab_density` is measured on NEEDLE RETENTION,
   which records whether answer tokens survived eviction and is
   indifferent to whether the model could read them. The capability floor
   therefore cannot touch it. The csv null is informative on retention and
   uninformative on accuracy, and both new sections say so explicitly.

5. **Item 11 is a partial falsification, not a clean one.** On the only
   interpretable low-density cell (sentence_kv, full cache 0.810) the gain
   is +0.050 [-0.001, +0.101] at B=0.2 and +0.140 [+0.066, +0.214] at
   B=0.3. At 0.150 delimiter density the advantage is about a third of
   json's and has NOT vanished. No TOST: no equivalence margin was
   registered before the runs, so choosing one now would decide the
   question by picking the threshold. The conclusion no longer says the
   benefit "vanishes" without structure.

### Still owed after this pass

Every remaining open item needs a GPU run or new analysis code, not writing:

- Item 2: InfiniteBench Retrieve.KV. Nothing run. Pre-registration only.
- Item 4: 8K was never run. 4,096 and 16,384 are done at n=50.
- Item 5: VALUE-span recall, complete-answer-span recall, span F1, and the
  decision-margin sweep. FINDING 8 gives the mechanism, not the metrics.
- Item 11: a genuine zero-markup prose set.
- Item 9: additional seeds for the random arm (currently seed 1234 only).
- Item 3: tab_main, tab_paired and tab_longctx remain n=50 by choice.

### Item 2 -- MEASURED DELIMITER DENSITY of Retrieve.KV, recorded BEFORE the run

Measured with the real Qwen2.5-0.5B tokenizer over the 10 gate examples at
target_tokens=2048 (28 retained pairs each): **delimiter token fraction
= 0.060**, identical under both role mappings, because the mappings differ
only in how the non-delimiter tokens are split.

Why it is so low: each UUID costs ~34 tokens and a pair costs ~67.6 tokens,
while the structure separating them (`", "`, `": "`, quotes) is a handful of
tokens. Retrieve.KV is a JSON object that is almost entirely payload.

WHERE THIS FALLS ON OUR OWN AXIS. Lower than every cell we have published:
csv 0.119, sentence_kv 0.150 (the item-11 control), json 0.401.

PREDICTION, ON RECORD BEFORE THE RUN. The paper's central claim is that the
role-conditional gain scales with delimiter density. At 0.060 that claim
predicts a gain at or near zero on this benchmark -- SMALLER than the +0.050
we measured at density 0.150. So:

* A null or near-null result here CONFIRMS the density claim on public data
  and must be presented that way, not buried. Item 2 asks for validation on
  a public benchmark, not for a win on one.
* A LARGE positive gain here would be evidence AGAINST the density
  explanation and would have to be reported as such, not as a success.

Committing to both readings now is the whole point: after seeing the number,
either one could be rationalised.

### Item 2 -- CPU GATE RESULT, mapping D, 2026-12-08

Qwen2.5-0.5B-Instruct, 10 stride-selected examples, 2048 tokens, 28 pairs
each, budget 0.2, fp. 1097 s on CPU.

| arm | budget | needle_ret | contains |
|---|---|---|---|
| full | 1.000 | 1.000 | 0.000 |
| snapkv | 0.200 | 0.220 | 0.000 |
| rc_quota:paper_no_key | 0.200 | 0.194 | 0.000 |

GATE VERDICT ON ITS OWN CRITERION: **PASS**. The criterion was that the quota
arm must not COLLAPSE under mapping D. It does not: 0.194 against SnapKV's
0.220, the same order of magnitude. A collapse -- which is what we predicted
for mapping S, where the lookup handle is evicted -- would be near 0.00.
Mapping D is therefore sound and the loader is correct.

A SECOND PROBLEM THE PRE-REGISTRATION DID NOT ANTICIPATE. Accuracy is 0.000
for EVERY arm INCLUDING the full cache. Qwen2.5-0.5B simply cannot do
Retrieve.KV. This is a capability floor, not an eviction effect, and it is the
same confound already documented for csv (full-cache 0.067) in the item-11
analysis. It makes the gate silent on accuracy -- which is fine, because the
gate was only ever about collapse, and `needle_retention` is model-independent
by construction.

CONSEQUENCE, AND A NEW GATE BEFORE THE FULL SWEEP. Accuracy on this benchmark
is worth nothing unless the evaluated model clears the floor with a full
cache. Before spending GPU time on the full (arm x budget x quant) grid, run
`--arms full --budgets 1.0` on ~10 examples on the real model. If full-cache
`contains` is at or near zero there too, the accuracy comparison is vacuous
and item 2 must be reported on needle retention alone, stating plainly why.
Recording this BEFORE seeing the number, for the same reason as everything
else in this section.

Directionally, and consistent with the density prediction recorded above:
quota retains slightly LESS than SnapKV here (0.194 vs 0.220). At delimiter
density 0.060 there is almost no delimiter mass for the quota to reallocate,
so there is no headroom for it to win. That is the predicted null, visible
already in the model-independent metric.

### Item 2 -- MAPPING S RESULT: the prediction's direction was wrong, 2026-12-09

n=60, budget 0.2, fp, Qwen2.5-0.5B.

| arm | answer ret. | HANDLE ret. | nll |
|---|---|---|---|
| snapkv | 0.207 | 0.374 | 2.408 |
| multipliers | 0.326 | 0.134 | 2.022 |
| quota | 0.341 | **0.000** | 1.893 |

The pre-registration said: "we expect MAPPING S to hurt the KEY-suppressing
arms substantially, and we will NOT present that as a failure of the method."

On the metric we can measure, the opposite happened. The key-suppressing arms
WIN, and win big: +0.134 answer retention for the quota, larger than any gain
reported anywhere in this paper. The mechanism is simple and we missed it: the
answer is a VALUE, so evicting every KEY frees budget that is spent on VALUEs,
and needle retention counts exactly that.

The mechanism we warned about is nonetheless real, and `id_retention_mean`
measures it directly: the queried key -- the span that says which of the 28
values is the answer -- drops to 0.000 under the quota. It evicts the entire
lookup handle on every example and is rewarded by the metric for doing so.

BE EXACT WHEN DESCRIBING THIS. The prediction was about task accuracy and on
accuracy it is almost certainly right; it was wrong about the DIRECTION on
retention, and we did not anticipate the inversion. Do not retrofit the
prediction to claim it was confirmed.

WHY IT IS WORTH MORE THAN THE PRIMARY RESULT. It is a limitation of OUR OWN
primary metric, found by our own control. Needle retention is blind to whether
the retained answer is still identifiable, so any policy free to discard the
disambiguating tokens can be made to look arbitrarily good on it. What stops
this in our own experiments is the role DEFINITION, which is a modelling
assumption and not something the metric enforces. This is now stated in
Section IV-G rather than buried.

---

## 2026-12-11 — PRE-REGISTRATION: deployable probe, margin selection, prose control

Written and committed BEFORE any of the runs below existed. Reviewer round 3
asked for (1) a statistically significant end-to-end probe advantage, (2) the
downstream sweep over probe margins with the operating point chosen on
validation and then tested on held-out data, (3) a genuine near-zero-structure
prose control, (4) a further public benchmark if feasible.

### Fixed now, from data that already exists

Model Qwen2.5-0.5B-Instruct on CPU (Phi-3-mini needs ~7.6 GB and does not fit
this machine, so the probe evidence cannot be extended on Phi-3). Probe
checkpoint `probe_Qwen2.5-0.5B-Instruct.pt`, macro F1 0.875, VALUE recall
0.811, trained at the default seed 0. Formats json and xml, chosen from the
existing oracle sweep, NOT from anything measured below. Target 1024 tokens.
Arms full, snapkv, rc_quota:paper_no_key. Budgets 0.2 and 0.3; the PRIMARY
budget is 0.3, where the Qwen oracle gain is +0.267 and significant at n=15.

### The margin grid and the selection rule

Margins {0.0, 1.0, 2.0, 3.0} added to the VALUE logit. 0.0 is the plain argmax
and reproduces every earlier probe row exactly; this was verified before the
run, and the margin is now part of row_key so margins cannot collide.

Validation seed 20261211, n=16 per format (32 prompts). SELECTION RULE, fixed
now: pick the margin with the highest mean `contains` for rc_quota minus
snapkv at budget 0.3. Tie-break 1: lower rc_quota answer_nll. Tie-break 2: the
smaller margin. The chosen margin is then FROZEN.

### The held-out test

Held-out seed 20261212, disjoint from the probe's training seed (0), from the
item-5 span seed (4321) and from the validation seed above. n=50 per format
(100 prompts).

PRIMARY TEST, one only: rc_quota at the frozen margin versus snapkv, budget
0.3, metric `contains`, exact two-sided paired sign test over discordant
pairs, alpha 0.05. No interim looks, no extending n after seeing the result.
Budget 0.2 and answer_nll are secondary and reported as such.

We state in advance that this may fail. The Phi-3 probe cost most of the
oracle gain, and the Qwen probe is weaker still (0.875 vs 0.947 macro F1). A
null result will be reported as a null result.

### Item 3, the prose control

A new renderer with no repeated scaffolding: varied sentence templates, field
names paraphrased into natural phrases rather than repeated identifiers.
LABELLING RULE, fixed now and mirroring Mapping D of Section IV-G: a
paraphrased mention that does not repeat across records is not a schema
identifier, so prose carries NO key-role tokens. Delimiter and key share will
be measured with the tokenizer and reported BEFORE the arms are compared.

The prediction is NOT a gain of exactly zero. Retrieve.KV at density 0.060
returned -0.026 because the quota reserves delimiter slots SnapKV would not
spend. We therefore register a NON-SUPERIORITY test: the claim is supported if
the upper bound of the 95% CI on rc_quota minus snapkv `contains` lies below
delta = +0.05, which is chosen now and is roughly a fifth of the json gain. A
merely non-significant difference will NOT be reported as the benefit
disappearing.

If a full-cache pilot on prose scores below 0.10 the task is at the capability
floor; needle retention then becomes the primary metric, as in Section IV-E.

### Item 4

Dropped for this round and reported as such. Qwen2.5-0.5B scores 0.000 on
Retrieve.KV with a full cache, so a second public benchmark needs a model this
machine cannot host. The professor's wording was "if computationally
feasible". The shortening half of item 4 is done, since it costs no compute.

### 2026-12-11 PRE-REGISTRATION, AMENDMENT 1 (before any prose data existed)

Reason for the amendment. The one-sample prose smoke returned full cache
1.000 but SnapKV 0.000 and quota 0.000 at budget 0.3, and the oracle
reference on json/xml returns SnapKV 0.062 at the same budget. A
non-superiority claim is vacuous when the baseline sits on the floor: with
no room for a gain, "upper bound of the 95% CI below +0.05" passes
automatically and shows nothing. The original registration checked only the
full cache, which does not catch this.

Amendment, fixed now:

1. HEADROOM RULE. A budget counts toward the item-3 non-superiority claim
   only if SnapKV mean `contains` on prose falls in [0.10, 0.90]. Outside
   that range the budget is reported but explicitly labelled uninformative,
   and carries no claim either way.

2. BUDGET SELECTION BY PILOT. The budgets to evaluate are chosen by a pilot
   of 4 documents per budget over {0.3, 0.5, 0.7} on seed 77777, which is
   disjoint from the probe training seed (0), item 5 (4321), the validation
   seed (20261211), the held-out seed (20261212) and the prose test seed
   (20261213). The pilot selects budgets only. It contributes no number to
   any table or claim.

3. If no budget in the pilot satisfies the headroom rule, item 3 is reported
   as attempted and uninformative on answer accuracy, and the needle
   retention reading is reported instead, labelled as a retention result and
   not an end-to-end one.

4. Everything else in the 2026-12-11 registration stands unchanged. In
   particular delta remains +0.05 and the prose density figures
   (0.072 delimiter, 0.000 key) were measured and committed before this
   amendment.

### 2026-12-11 PRE-REGISTRATION, AMENDMENT 2 (power; written before the prose run)

This amendment records arithmetic, not data. No prose result beyond the
budget-selection pilot existed when it was committed.

Power of the registered test. The item-3 claim is non-superiority at
delta = +0.05 on paired `contains`. With a binary paired outcome that is
mostly ties, the standard deviation of the per-sample difference is about
0.55 (roughly 70% ties with the remainder split between wins and losses).
The upper bound of a 95% CI centred on zero is then 1.96 * 0.55 / sqrt(n).
Reaching an upper bound below +0.05 requires n of about 465 documents per
budget. At 52 s per document on CPU that is over six hours for one budget,
which is not available before submission, and n = 100 leaves an upper bound
near +0.11.

The registered accuracy test is therefore UNDERPOWERED BY CONSTRUCTION, and
this was knowable before the run. It is reported anyway, with its CI and an
explicit statement that it cannot establish non-superiority at this n. A
non-significant accuracy difference will NOT be described as showing that
the benefit disappears.

Pre-registered secondary, decided now. Needle retention is continuous on
[0, 1] rather than binary, so its paired differences have a far smaller
variance and a usefully tight CI at n = 100. The non-superiority claim is
therefore evaluated on needle retention as the pre-registered secondary
metric, at the same delta = +0.05, and is reported as a retention result and
never as an end-to-end accuracy result. Both metrics are reported whatever
they show.

Budgets, from the pilot of amendment 2 clause 2: SnapKV scored 0.000 at
budget 0.3 (floored, excluded by the headroom rule), 0.250 at 0.5 and 0.750
at 0.7. Budgets 0.5 and 0.7 are therefore evaluated, and 0.3 is excluded
with the pilot number given as the reason.
