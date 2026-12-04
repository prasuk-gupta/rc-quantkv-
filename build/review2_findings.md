# Review 2 — measured findings (Colab L4, 2026-12-03/04)

Model: microsoft/Phi-3-mini-4k-instruct, fp16, eager, T=1800, transformers 4.46.3,
torch 2.14.1+cu130, Python 3.13. Code content hash
ed7093301fefd78dfb6e3f4194dc66e1a9a27ad99be67c55fffd71b4b5646565 (71 files).
All result files in Drive: rc_quantkv_results/.

## Row counts (Batch A complete, 14,100 rows)

| file | rows | samples |
|---|---|---|
| r2_random | 4200 | 200 |
| r2_quota_sweep | 3000 | 200 |
| r2_sentence_kv | 2100 | 300 |
| r2_quant_formats | 4800 | 480 |
| r2_probe_wide | 2000 | 200 |

## FINDING 1 (headline, positive). Oracle gain replicates at n=200.

`contains`, budget 0.3, quant=fp, role_source=oracle, format in (json, xml):

| source | rc_quota:paper_no_key | snapkv | n |
|---|---|---|---|
| r2_random | 0.700 | 0.200 | 200 |
| r2_quant_formats | 0.717 | 0.200 | 120 |
| r2_sentence_kv | 0.690 | 0.230 | 100 |

Published (n=25) was 0.760 / 0.240. Replicates at 4-8x the sample size.
rc_quota:value_075 at budget 0.2 = 0.385 vs snapkv 0.065 (n=200).

## FINDING 2 (NEGATIVE, item 5). The learned probe does not transfer the gain.

Probe: macro_f1=0.9474, acc=0.9440, value recall=0.9429, value prec=0.8919,
key recall=0.9035 (val, split by document, 170/30 docs). Token/role alignment
dump inspected and correct.

`contains`, budget 0.3, role_source=probe, n=200 (r2_probe_wide):

| arm | needle_ret | contains |
|---|---|---|
| full | 1.000 | 0.880 |
| snapkv | 0.534 | 0.200 |
| rc_snapkv:suppress_key | 0.407 | 0.030 |
| rc_quota:paper_no_key | 0.551 | 0.055 |

**SnapKV scores 0.200 under BOTH oracle and probe.** It ignores roles, so its
invariance is the control: nothing but the role labels differs between the
oracle runs and this one. Therefore the drop from ~0.70 (oracle) to 0.055
(probe) on rc_quota:paper_no_key is caused entirely by probe label error, and
the role-conditional arms fall BELOW the SnapKV baseline they are meant to beat.

Note the dissociation: rc_quota still has the HIGHER needle retention
(0.551 vs 0.534) while being ~4x worse at producing the answer. Retention and
answer accuracy come apart under probe labels.

### Mechanism: the zero-budget-KEY hypothesis is REFUTED (probe_keyquota, n=200)

Tested directly. `paper_alpha_key_002` gives KEY a small nonzero quota;
`paper_no_key` gives it zero. Same prompts, same probe, one run:

| arm | contains @0.2 | contains @0.3 | key_over_v @0.3 | answer_nll @0.3 |
|---|---|---|---|---|
| snapkv | 0.065 | 0.200 | 1.155 | 1.138 |
| rc_quota:paper_no_key | 0.045 | 0.055 | 0.393 | 2.393 |
| rc_quota:paper_alpha_key_002 | 0.050 | 0.065 | 0.421 | 2.283 |

The quota change took effect (key_over_v 0.393 -> 0.421) but bought ~0.01 of
`contains`, which is noise at n=200. Evicting KEY outright is NOT why the
probe-labelled arms fail. Hypothesis refuted; do not repeat it in the paper.

### What the data actually says
The dissociation is the clue and it is now sharper. At budget 0.3 under probe
labels, rc_quota retains MORE of the needle than snapkv (0.551 vs 0.534) yet has
roughly double the answer NLL (2.39 vs 1.14) and a third of the accuracy.
Scope that comparison carefully: it is rc_quota vs snapkv at budget 0.3 under
probe labels, NOT oracle vs probe. Oracle against probe on the same arm and the
same budget, the probe does keep substantially less of the answer span:
`d_ret_mean` = +0.316 for rc_quota:paper_no_key at budget 0.3, paired n=200 (see
the Item 5 table below, whose `full`/`snapkv` rows are bit-identical between the
two files and so establish a single runtime). So "the arms are not losing the
answer tokens" holds only for the arm-vs-arm comparison at this budget, not for
oracle vs probe. Cite that figure, NOT the n=100 numbers in FINDING 7, which come
from a different runtime and pool budgets 0.2 and 0.3.

Candidates as first written, with their status after the later sections:
  (a) probe errors are correlated, not random, so the surviving set is
      qualitatively different (e.g. errors cluster near record boundaries or
      near the question), whereas oracle labels keep a coherent set.
      -- STILL OPEN. Untested. No evidence in this file ranks it against the
      other open possibilities.
  (b) the quota spends budget on VALUE tokens spread across the whole document
      and evicts the local structural context that identifies WHICH record a
      value belongs to.
      -- VOLUME FORM REJECTED by FINDING 7: the probe keeps the same share of
      the answer's +/-32-token neighbourhood as the oracle (0.306 vs 0.301,
      n=100) while contains goes 55/100 to 4/100. The token-specific form (does
      the queried record's id itself survive?) is NOT tested by that metric and
      remains open.
  (c) needle_ret counts needle tokens anywhere, so a high score is compatible
      with having lost the specific span that answers the question.
      -- REFUTED, and withdrawn. See "CORRECTION to FINDING 2" below:
      `needle_retention_mean` already IS answer-span recall.

The "NEXT TEST" this section originally recommended -- build answer-span recall
rather than aggregate needle_ret -- is WITHDRAWN for the same reason: the metric
already existed on every row. That line has been removed rather than left to
mislead. What was actually run instead: FINDING 6 (matched-bin oracle vs probe,
n=200) and FINDING 7 (local-context metrics, n=100).

REMAINING QUESTIONS for item 5. Two, not one, and neither is settled:

1. Does answer-span loss, amplified by the all-or-nothing nature of `contains`,
   explain the collapse on its own? Over paired rows the probe loses a lot of
   answer-span recall (+0.316 at budget 0.3, n=200), which FINDING 7 concedes
   "may account for most of the collapse". Whether better allocation would
   therefore recover the gain is OPEN -- do not write that it would not.
2. Do the specific tokens identifying the queried record -- its id value and the
   delimiters bounding it, roughly 1-3 tokens -- survive under probe labels?
   This is the token-specific form of candidate (b), which the volume metric in
   FINDING 7 cannot see. It needs a per-token retention check on the id span,
   not another aggregate. Note `key_over_v` is 0.000 under the oracle quota
   while the oracle still answers, so those tokens are NOT the field keys.

## FINDING 3 (item 6). Attention bias by role, Phi-3, 48 samples, json_nested.
delimiter fraction 0.273. Exposure-normalised, BOS sinks excluded:
delimiter/value = 1.70x, key/value = 0.64x. Raw (with sinks) = 3.76x, falling to
1.78x once the first 4 positions are removed: most of the raw delimiter bias is
position, not role, but a real role effect survives. Per-layer delim/value rises
with depth: ~0.8 at layers 3-5, ~2.7 at layers 25-29.
Artefact: r2_bias_phi3.json (this time saved to Drive).

## OPEN: unexplained RuntimeWarning
`src/cache/role_conditional_cache.py:638` fires once per budget, reporting
cache_position = physical kept count (e.g. 187) against true position (1861),
although `src/eval/needle.py:625` passes position_ids and cache_position
explicitly. Pre-existing: same transformers version and code as the published
T4 run, so the published rows carry it too. 62 cache tests pass locally,
including a 1e-4 match against a masked full-cache reference. NOT traced.
Must be resolved before the paper claims exact-match decode.

## FINDING 4: on Qwen-7B the quota allocator beats SnapKV, where the base paper
## reported no gain. A discrepancy under different conditions, NOT a refutation.
### (r2_qwen7b_T4096, n=100, ORACLE labels, T=4096, Qwen2.5-7B-Instruct, bf16)

`contains`, fp, oracle, json+xml pooled, n=100 per cell. `full` = 0.630.

| budget | snapkv | rc_quota:paper_alpha_key_002 | diff | compression |
|---|---|---|---|---|
| 0.05 | 0.050 | 0.130 | +0.080 | 19.95x |
| 0.10 | 0.190 | 0.430 | +0.240 | 9.99x |
| 0.20 | 0.400 | 0.590 | +0.190 | 5.00x |
| 0.30 | 0.510 | 0.620 | +0.110 | 3.33x |
| 0.50 | 0.530 | 0.620 | +0.090 | 2.00x |

`rc_quota:paper_no_key` is within 0.01-0.02 of the alpha arm everywhere, as
`probe_keyquota` already established.

### Why this is NOT "the paper is wrong"
`rc-quantkv-prior-art.md` records the base paper's actual claim precisely:
"SnapKV's max-pool already removes the KEY bias on Phi-3 and Qwen: combined minus
SnapKV = +0.00 there, +0.36 Llama, +0.24 Mistral. A null rc_snapkv result on Qwen
or Phi-3 REPLICATES the paper." The paper also reports that on Qwen2.5-7B the sink
role is PROSE, not DELIM.

So the paper predicts +0.00 on Qwen and we measure +0.11 (em: +0.13) at budget 0.3
and +0.24 at budget 0.1. That is a real discrepancy, but it is measured under a
DIFFERENT needle harness, context length, format set (we use json+xml; the paper
uses three formats including csv) and budget grid. We cannot conclude the paper's
Qwen result is wrong - only that the gain does not vanish on Qwen in OUR setup.
Required wording in the paper: "Under oracle labels at T=4096 on our needle task,
the quota allocator beats SnapKV on Qwen-7B at every budget; the base paper reports
no gain for Qwen under its own conditions." Do not write "fails to replicate".

Note which arm matters. The paper's method is the per-role budget QUOTA, so
`rc_quota:*` is the faithful arm; our `rc_snapkv:suppress_key` score-multiplier is
NOT a faithful reproduction. That multiplier arm gives +0.06 at budget 0.3 (0.570
vs 0.510) - nearer the paper's null than the quota arm is. Both facts belong in
the comparison.

### What is genuinely new here, stated conservatively
1. The gain is LARGEST at the TIGHTEST budget (+0.24 at 0.1, falling to +0.09 at
   0.5). At budgets 0.3 and 0.5 the diff is compressed by `full`'s own 0.630
   ceiling, so the 0.1 figure is the real signal rather than the 0.3 one.
2. From budget 0.2 up the quota sits within 0.03-0.04 of the uncompressed model
   while discarding 70-80% of the cache.
3. Arm ordering is identical at all five budgets:
   rc_quota > rc_snapkv:suppress_key > snapkv > rc:suppress_key > vatp > h2o.
   NOT yet checked against Phi-3's ordering for the lower three arms.

### Do NOT claim the gain is bigger on Qwen than on Phi-3
It is smaller. Phi-3 at budget 0.3 was 0.700 vs snapkv 0.200 (+0.50); Qwen is
0.620 vs 0.510 (+0.11). SnapKV is simply much stronger on Qwen (0.510 vs 0.200),
which is itself consistent with the paper's claim that SnapKV's max-pool already
handles Qwen. The two runs are also at different context lengths (~1,800 vs 4,096),
so NO model-to-model comparison is valid until the matched-length T=1800 Qwen run
exists.

### Quantization: INT4 is free, INT2 breaks the model not the policy
`contains` for `rc_quota:paper_no_key`:

| budget | fp | int4 | int2 |
|---|---|---|---|
| 0.10 | 0.410 | 0.430 | 0.180 |
| 0.30 | 0.620 | 0.630 | 0.290 |

| arm | int4 @0.3 | int2 @0.3 |
|---|---|---|
| full (budget 1.0) | 0.620 | 0.330 |
| rc_quota:paper_no_key | 0.630 | 0.290 |
| rc_snapkv:suppress_key | 0.580 | 0.250 |
| vatp | 0.130 | 0.060 |

(1) **INT4 costs nothing**: 0.630 at budget 0.3 matches fp (0.620) and the
uncompressed model (0.630) at 10.28x total compression. This is the headline
number and it is the project's actual novelty claim - role-conditional eviction
under INT4 on schema-dense input.
(2) **INT2 damages the model**: INT2 on the FULL cache scores 0.330, well below fp
rc_quota at budget 0.3 (0.620). The arm ordering survives INT2 (0.290 > 0.250 >
0.060) so role-conditioning still helps, but the quantizer is the binding
constraint. Note the prior-art confounder: KVTuner reports Qwen2.5 as unusually
sensitive to KV quantization, so the INT2 collapse may be Qwen-specific. Phi-3
INT2 numbers are needed before generalizing.

Consistency check passed: `needle_ret` is identical across fp/int4/int2 for the
same (arm, budget) - 0.559 @0.1 and 0.896 @0.3 for rc_quota in all three.
Expected by design (quantization cannot change which tokens are kept) and
re-confirms the Week-4 pilot on a second model.

### NOT YET TESTED on this run
- Significance. No paired test has been run. Budgets 0.1-0.3 will very likely
  clear, but 0.05 (0.13 vs 0.05) and 0.50 (0.62 vs 0.53) may not. Run a paired
  McNemar or paired bootstrap per budget, paired by `sample_id`, before claiming
  "consistent at every budget" in print.
- Probe labels. This is ORACLE-only; there is no Qwen probe. FINDING 2 still caps
  what the method delivers end-to-end, and a reviewer will ask whether the base
  paper's Qwen null was measured under probe labels - which our own FINDING 2
  would then predict. Check the base paper's label source before writing this up.

### Note on the OOM warnings
The run logged many `CUDACachingAllocator ... OOM` warnings (W-level, not errors);
all 5,000 rows completed with rows=36/14 on every prompt. `grep` finds no
`OutOfMemoryError` handler anywhere in `src/` or `scripts/` - only a plain
`empty_cache()` at `src/eval/needle.py:861` - so there is no fallback path that
could silently change a result. These are allocator retries. 4,096 tokens on
Qwen-7B leaves ~2 GB of 22.5 GB, so 8,192 will not fit on an L4.

## FINDING 5 (item 1 complete): matched-length model comparison, Phi-3 vs Qwen-7B
### (r2_qwen7b_T1800, n=50, oracle, T=1800 - same length as the Phi-3 runs)

`contains`, budget 0.3, fp, oracle, json+xml, `rc_quota:paper_no_key` vs `snapkv`:

| model | T | full | snapkv | rc_quota | gain |
|---|---|---|---|---|---|
| Phi-3-mini-4k | ~1800 | 0.880 | 0.200 | 0.700 | **+0.50** |
| Qwen2.5-7B | ~1840 | 0.700 | 0.400 | 0.680 | **+0.28** |

**The gain is SMALLER on Qwen, confirmed at matched length.** The reason is not a
weaker policy - it is a stronger baseline: SnapKV scores twice as much on Qwen
(0.400 vs 0.200). This is consistent with the base paper's own explanation that
SnapKV's max-pool already removes the KEY bias on Qwen. Our quota arm still adds
to it, which the paper did not find, but the HEADROOM is genuinely smaller.

Relative to each model's own ceiling at budget 0.3, the picture is cleaner:
rc_quota reaches 0.80 of full on Phi-3 and 0.97 on Qwen; snapkv reaches 0.23 and
0.57. So on Qwen the quota arm is essentially AT the uncompressed ceiling (0.680
vs 0.700, and exactly 0.700 at budget 0.5) while costing 3.33x less cache.

### Context length within Qwen (budget 0.3, rc_quota vs snapkv)
T=1800: 0.680 / 0.400, gain +0.28. T=4096: 0.620 / 0.510, gain +0.11.
As context grows, snapkv improves (0.400 -> 0.510) while rc_quota is flat-to-down
(0.680 -> 0.620), so the gain SHRINKS with length on Qwen. Do not state this as a
trend: two lengths, different n (50 vs 100), and different `full` ceilings (0.700
vs 0.630). It is a caution for the 8K/16K extrapolation, not a result.

### A real effect at budget 0.05 worth one line
At T=1800 every arm scores 0.000 at budget 0.05; at T=4096 rc_quota scores 0.130.
The budget is a FRACTION, so 0.05 is ~92 tokens at T=1800 but ~205 at T=4096.
Below roughly 100 retained tokens no policy recovers the answer, regardless of
how well it chooses. Budget floors are set by absolute token count, not fraction.

## Paired significance testing (`scripts/paired_test.py`, NEW)
Exact McNemar on discordant pairs, paired by `sample_id`, no new dependencies.
Marginal means hide this. On Phi-3 oracle data. The n=50 table below is SUPERSEDED by the n=200
`r2_random` table that follows it - keep it only to show that the n=50
verdict at budget 0.1 was a POWER failure, not an absent effect.

| budget | A | B | A>B | B>A | p | verdict |
|---|---|---|---|---|---|---|
| 0.05 | 0.000 | 0.000 | 0 | 0 | 1.0000 | no discordant pairs |
| 0.10 | 0.060 | 0.000 | 3 | 0 | 0.2500 | **NOT significant** |
| 0.20 | 0.214 | 0.043 | 24 | 0 | <0.0001 | significant |
| 0.30 | 0.760 | 0.240 | 27 | 1 | <0.0001 | significant |
| 0.50 | 0.860 | 0.440 | 22 | 1 | <0.0001 | significant |

So the Phi-3 claim holds at budgets 0.2-0.5 and NOT at 0.1 or 0.05. The paper must
say so. Five budgets are tested, so the Bonferroni threshold for a family-wise
0.05 is 0.01; the three significant cells clear it comfortably. The Qwen files
still need the same treatment - command in the run sheet.

### Qwen-7B paired results (both lengths, oracle, fp, rc_quota:paper_no_key vs snapkv)

T=1800, n=50:

| budget | A | B | A>B | B>A | p | at 0.05 | at Bonferroni 0.01 |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.000 | 0.000 | 0 | 0 | 1.0000 | no info | no info |
| 0.10 | 0.200 | 0.040 | 8 | 0 | 0.0078 | yes | **yes** |
| 0.20 | 0.480 | 0.240 | 14 | 2 | 0.0042 | yes | **yes** |
| 0.30 | 0.680 | 0.400 | 14 | 0 | 0.0001 | yes | **yes** |
| 0.50 | 0.700 | 0.580 | 6 | 0 | 0.0312 | yes | no |

T=4096, n=100:

| budget | A | B | A>B | B>A | p | at 0.05 | at Bonferroni 0.01 |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.130 | 0.050 | 8 | 0 | 0.0078 | yes | **yes** |
| 0.10 | 0.410 | 0.190 | 23 | 1 | <0.0001 | yes | **yes** |
| 0.20 | 0.600 | 0.400 | 23 | 3 | 0.0001 | yes | **yes** |
| 0.30 | 0.620 | 0.510 | 16 | 5 | 0.0266 | yes | no |
| 0.50 | 0.620 | 0.530 | 10 | 1 | 0.0117 | yes | no |

**The budgets that fail Bonferroni are the LOOSE ones, at both lengths.** This is
the ceiling effect made quantitative: at budget 0.3-0.5 both arms are approaching
`full`, so the difference shrinks and the discordant count falls (16/5 and 10/1 at
T=4096). At the tight budgets the effect is large AND robust. That is the right
way round for a compression paper - the method is most reliable exactly where
compression matters - and it is the opposite of what a ceiling artefact would look
like.

### Phi-3 oracle at n=200 (`r2_random`) - the authoritative Phi-3 result

| budget | rc_quota | snapkv | A>B | B>A | p | at Bonferroni 0.01 |
|---|---|---|---|---|---|---|
| 0.05 | 0.000 | 0.000 | 0 | 0 | 1.0000 | no information |
| 0.10 | 0.085 | 0.005 | 17 | 1 | 0.0001 | **yes** |
| 0.20 | 0.385 | 0.065 | 64 | 0 | <0.0001 | **yes** |
| 0.30 | 0.700 | 0.200 | 102 | 2 | <0.0001 | **yes** |
| 0.50 | 0.845 | 0.485 | 79 | 7 | <0.0001 | **yes** |

At n=200 budget 0.1 CLEARS easily (17 discordant vs 1). The n=50 file's
"not significant" at 0.1 came from 3 discordant pairs - a power failure. Never
quote the n=50 verdict.

### Safe claim wording across all runs
Significant under Bonferroni 0.01:
- Phi-3 T~1800, n=200: budgets 0.1, 0.2, 0.3, 0.5 (0.05 all-zero, no information)
- Qwen T=1800, n=50:  budgets 0.1, 0.2, 0.3 (0.5 fails)
- Qwen T=4096, n=100: budgets 0.05, 0.1, 0.2 (0.3 and 0.5 fail)

The intersection holding in EVERY run is **budgets 0.1 and 0.2**, i.e. 10x and 5x
cache compression. Preferred sentence: "the gain is significant at 10x and 5x
compression on both models and both context lengths (exact McNemar,
Bonferroni-corrected)." Do not write "at every budget" - budget 0.05 carries no
information on Phi-3 or Qwen T=1800 because every arm scores zero there.

On the Qwen cells that fail: those are the LOOSE budgets at n=50/100 where both
arms approach `full`, so low power and a small true difference are confounded.
Phi-3's 0.5 cell clears at n=200 (79 vs 7), so do NOT claim the effect is absent
at loose budgets - only that it is unproven on Qwen at the n we ran.

CAVEAT on the INT4 headline: the 10.28x INT4 result is at budget 0.3, where the
rc_quota-vs-snapkv difference does NOT clear Bonferroni at T=4096. The INT4 claim
itself is unaffected - it is a non-inferiority claim (INT4 0.630 vs fp 0.620 vs
uncompressed 0.630), not a claim about beating snapkv - but the two must not be
run together into "beats snapkv at 10x". Report the INT4 result at budget 0.2 as
well, where the comparison is solid.

## CORRECTION to FINDING 2, and a partial mechanism (item 5)

**Correction first.** `needle_retention_mean` in `src/eval/needle.py:702`
(`retention_metrics`) is `mask[answer].float().mean()` over `kept_positions`,
i.e. **the fraction of the ANSWER's own prompt tokens still in cache**, averaged
over layers/heads. It already IS answer-span recall. Two earlier statements in
this file were therefore wrong and are withdrawn:
- that the next test was to "build answer-span recall rather than aggregate
  needle_ret" - it exists and is on every row;
  (FINDING 2 has since been annotated in place, so that recommendation no longer
  appears there verbatim; this entry records that it was made and withdrawn.)
- candidate (c), that "needle_ret counts needle tokens anywhere in the document
  so a high score is compatible with having lost the answer span". It is not.
There is also `needle_retention_min` - the WORST layer/head - which no analysis
had looked at.

**Partial mechanism, from existing local data** (`ablation_Phi-3-mini-4k-instruct.jsonl`,
fp, Phi-3, paired by `sample_id`, same arm and budget, oracle minus probe):

| arm | budget | paired n | ret_mean (oracle-probe) | ret_min (oracle-probe) |
|---|---|---|---|---|
| rc_quota:paper_no_key | 0.1 | 50 | **+0.092** | -0.004 |
| rc_quota:paper_no_key | 0.2 | 50 | **+0.138** | +0.024 |
| rc_snapkv:suppress_key | 0.1 | 50 | +0.068 | +0.002 |
| rc_snapkv:suppress_key | 0.2 | 50 | +0.111 | +0.017 |

So probe labels DO cost real answer-span recall - about 14 points at budget 0.2 -
and that is a simpler partial explanation than "losing whatever lets the model use
them". Use the PAIRED column, not the marginals: the marginal table shows oracle
0.575 vs probe 0.573 at budget 0.2, but that compares n=140 against n=50 on
different sample sets and is a confound, not a null.

**What the span gap does NOT explain.** At budget 0.2 `contains` halves
(0.214 -> 0.100) on a 0.138 span-recall loss, and from `probe_wide` at budget 0.3
rc_quota retains MORE answer tokens than snapkv (0.551 vs 0.534) while scoring a
third of the accuracy at double the NLL. Retention loss is therefore part of the
story but not all of it. `ret_min` is nearly unchanged (+0.024), so it is not a
single-layer dropout either.

**Also note, oracle at budget 0.3**: rc_quota ret_min 0.349 vs snapkv 0.074, a
4.7x gap against only 1.6x on the mean (0.876 vs 0.543). Worst-layer behaviour
separates the arms far more sharply than the average does. Untested whether this
predicts `contains` per prompt.

**NEXT TEST (specific, candidate (b)). -- DONE, see FINDING 7.** Measure
retention of the answer's local NEIGHBOURHOOD - kept fraction in
[answer_start - W, answer_end + W] excluding the answer itself - against
retention of distant VALUE tokens. Hypothesis: the quota keeps the answer tokens
but evicts the local structural context that identifies WHICH record the value
belongs to, whereas snapkv's window keeps that context. This needs a new metric
in `retention_metrics`; no existing metric covers it.

The metric was built (`answer_context_retention`, `distant_value_retention`,
W=32) and the sweeps run. Outcome: the volume form of the hypothesis is
REJECTED. Do not re-plan this test.

## Item 5, oracle-vs-probe paired on n=200 (`r2_random` vs `r2_probe_wide`)

Paired by `sample_id`, same arm and budget, fp. Oracle MINUS probe:

| arm | budget | n | d_ret_mean | d_ret_min | d_contains | d_nll |
|---|---|---|---|---|---|---|
| full | 1.0 | 200 | +0.000 | +0.000 | +0.000 | +0.000 |
| snapkv | 0.1/0.2/0.3 | 200 | +0.000 | +0.000 | +0.000 | +0.000 |
| rc_quota:paper_no_key | 0.1 | 200 | +0.072 | -0.014 | +0.070 | -0.858 |
| rc_quota:paper_no_key | 0.2 | 200 | +0.200 | -0.076 | +0.340 | -1.916 |
| rc_quota:paper_no_key | 0.3 | 200 | +0.316 | -0.106 | +0.645 | -2.200 |
| rc_snapkv:suppress_key | 0.1 | 200 | +0.077 | +0.000 | +0.000 | -0.712 |
| rc_snapkv:suppress_key | 0.2 | 200 | +0.164 | +0.013 | +0.130 | -1.194 |
| rc_snapkv:suppress_key | 0.3 | 200 | +0.220 | +0.020 | +0.280 | -1.599 |

**The control is exact.** `full` and `snapkv` are bit-identical between the oracle
and probe runs (+0.000 everywhere) because they never read role labels. The
pairing is therefore sound and ONLY the labels differ. Quote this in the paper as
the internal control; it is stronger than the earlier marginal argument.

**Do NOT argue from d_contains > d_ret_mean.** At budget 0.3 the probe loses 0.316
of answer-span recall and 0.645 of `contains`, roughly 2x. These are different
units: `contains` requires the WHOLE answer string, so dropping one answer token
can zero a prompt. A ratio near 2x follows from that nonlinearity alone and is NOT
evidence that retained tokens became unusable. An earlier version of this file
made that argument; it is withdrawn.

**The real anomaly is `d_ret_min` < 0 for rc_quota** (-0.014, -0.076, -0.106,
monotone in budget). The probe runs retain MORE of the answer in their WORST
layer/head while retaining LESS on average, and still answer far worse. So oracle
retention is peaked across layers and probe retention is flatter, and peaked wins.
`rc_snapkv:suppress_key` shows the opposite sign (+0.000, +0.013, +0.020), so this
is specific to the quota allocator, not to role-conditioning in general. No
mechanism is proposed; it is a measured fact and it is new.

**NEXT TEST (correct version, no GPU, existing data). -- DONE; it is FINDING 6,
immediately below.** Condition on retention: among paired prompts where oracle
and probe retained the SAME fraction of answer tokens (|d_ret_mean| < 0.02),
does oracle still answer more often? If yes, retention does not explain the
collapse and the local-context hypothesis (b) survives. If no, the collapse IS
answer-span loss amplified by the all-or-nothing nature of `contains`, and no new
metric is needed.

Outcome: oracle still answered more often, so (b) survived this stage and the
neighbourhood metric WAS worth building - which is FINDING 7, where (b)'s volume
form then failed.

## FINDING 6 (item 5, RESOLVED in part): the probe collapse is NOT answer-span loss
### (`r2_random` oracle vs `r2_probe_wide` probe, paired by sample_id, fp, n=200)

Method: pair each prompt's oracle and probe row for the same arm and budget, then
keep only pairs where BOTH rows' `needle_retention_mean` (= fraction of the
ANSWER's own tokens still in cache) fall in the same bin. Retention is therefore
held approximately equal and cannot explain any residual difference.

`rc_quota:paper_no_key`, budgets 0.1/0.2/0.3 pooled:

| retention bin | n | ret oracle | ret probe | contains oracle | contains probe | O>P | P>O |
|---|---|---|---|---|---|---|---|
| [0.0,0.2) | 6 | 0.153 | 0.163 | 0.000 | 0.000 | 0 | 0 |
| [0.2,0.4) | 67 | 0.319 | 0.297 | 0.000 | 0.000 | 0 | 0 |
| [0.4,0.6) | 42 | 0.513 | 0.483 | 0.095 | 0.000 | 4 | 0 |
| [0.6,0.8) | **53** | **0.707** | **0.701** | **0.491** | **0.075** | 23 | 1 |
| [0.8,1.0) | **30** | **0.898** | **0.874** | **0.800** | **0.300** | 17 | 2 |

Pooled discordant pairs: oracle 44, probe 3, exact two-sided p = 2.5e-10.

The two load-bearing rows are matched to 0.006 and 0.024 of retention, which
cannot account for a 6.5x and 2.7x difference in `contains`. **At equal
answer-span retention, oracle labels answer far more often. The probe collapse is
therefore NOT explained by losing the answer tokens.** The earlier tight-filter
version (|d_ret| < 0.02, 15 discordant pairs, 0 reversals) agrees on much smaller n.

**On the shared caveat with FINDING 7.** Both findings match on
`needle_retention_mean`, which is a post-treatment variable, so both condition on
cases where the probe happened to retain the answer. That is why FINDING 7's
matched claims are hedged. This finding is NOT hedged to the same degree, and the
reason is power and matching tightness, not a different method: 198 matched pairs
against 7, pooled discordant 44 vs 3 at p = 2.5e-10 against 5 vs 0 at p = 0.0625,
and two load-bearing bins (n = 53, n = 30) matched to 0.006 and 0.024. The
selection caveat still applies in principle and should be stated in the paper;
it does not plausibly manufacture a 44-to-3 split.

`rc_snapkv:suppress_key` shows the same direction (pooled 12 vs 0, p = 4.9e-04)
but its top bins have n = 6 and 5, so quote the quota arm.

### Methodological warning - a stratification that looks right and is not
Binning on ORACLE retention alone is CONTAMINATED and must not be used: in the
[0.8,1.0) oracle bin the probe's mean retention is 0.532 against oracle's 0.918,
so that comparison is confounded by retention rather than controlling for it. It
produces p = 1.5e-54, which is just the unconditional effect rebadged. Require
BOTH members of a pair in the bin. This error was made and caught here; do not
repeat it in the paper.

### Two live hypotheses, both still open
(b) **Different tokens.** The quota keeps the answer but evicts the local
    structural context identifying WHICH record the value belongs to; snapkv's
    observation window keeps that context. Needs a new neighbourhood-retention
    metric.
(d) **Different across-layer concentration.** From the paired table, `d_ret_min`
    is NEGATIVE for rc_quota (-0.014/-0.076/-0.106): the probe retains MORE of the
    answer in its WORST layer while retaining less on average. Within a
    matched-MEAN bin the across-layer distribution can still differ, so the
    mechanism may be concentration rather than token identity.
(d) is testable for free on existing data - does `needle_retention_min` predict
`contains` within a matched-mean bin? - and should be run BEFORE writing the
metric for (b).

## FINDING 7: the probe collapse is not explained by loss of the answer's local context

Item 5, surviving hypothesis (b): the quota keeps the answer token itself but
evicts the local structural context that identifies WHICH record the value
belongs to. Tested on a dedicated pair of sweeps.

Data: `r2_ctx_phi3.jsonl`, 700 rows, written in one fresh Colab L4 runtime
(transformers 4.46.3). Sweeps `ctx_oracle` and `ctx_probe`, Phi-3-mini,
target_tokens 1800, profile `t4_phi3`. The recorded `sliding_window` is null
for this run where the earlier files record 2047; see the caveats. New metrics from
`src/eval/needle.py`: `answer_context_retention` (fraction of the +/-32-token
window either side of the answer that survives, answer span itself excluded),
`distant_value_retention` (VALUE tokens outside that window), and their ratio.
`doc_roles` there reads `bundle.role_ids`, which is documented as the ORACLE
role of every prompt token, so both sweeps score against TRUE roles and the
ratio is comparable across them.

Internal control: `full` and `snapkv` rows are byte-identical across the two
sweeps, as they must be, since neither arm reads role labels.

Method: arm `rc_quota:paper_no_key`, fp, budgets 0.2 and 0.3 pooled, paired by
`sample_id`, 100 pairs. Because answer-span retention itself differs between
the arms (0.793 vs 0.532 over these pairs) and the +/-32 window sits adjacent
to the answer, the raw comparison is biased TOWARD finding a false context
deficit under the probe. The matched test keeps only pairs where BOTH members
fall in the same 0.1-wide `needle_retention_mean` bin.

| subset | n | ctx_ret oracle | ctx_ret probe | contains oracle | contains probe | McNemar (o-only/p-only) | exact p |
|---|---|---|---|---|---|---|---|
| raw (confounded) | 100 | 0.306 | 0.301 | 55/100 | 4/100 | 52 / 1 | 1.2e-14 |
| matched on answer-span | 7 | 0.285 | 0.274 | 5/7 | 0/7 | 5 / 0 | 0.0625 |
| matched on answer-span + context | 5 | 0.270 | 0.279 | 3/5 | 0/5 | 3 / 0 | 0.25 |

The 7 matched pairs are 7 DISTINCT `sample_id`s, so pooling two budgets did not
count any sample twice.

Verdict: the VOLUME version of (b) is rejected. The probe keeps the same share
of the answer's local context as the oracle (0.306 vs 0.301, n=100) while
`contains` goes 55/100 to 4/100. That null is measured on all 100 pairs and does
not rest on the thin matched bins; and the confound runs in favour of the null,
so the raw row can carry it. What is NOT tested is the token-specific version:
`answer_context_retention` is role-blind volume over ~60 tokens, and the tokens
(b) actually names are the queried record's id plus nearby delimiters, roughly
1-3 tokens. The probe could keep the same 30% of the window and a DIFFERENT 30%
without moving this metric. That remains open.

Other measured quantities, with the sample each claim rests on:

- `needle_retention_min` INVERTS, on all 100 pairs: oracle 0.249, probe 0.326.
  The arm whose worst layer/head retains LEAST of the answer span is the arm
  that answers correctly. So "one layer or head loses the answer entirely" is
  not the mechanism. (The matched-pair figures, 0.086 vs 0.356, point the same
  way but are a mean of 7 values and could be driven by one pair.)
- `distant_value_retention` is NOT an independent effect. The gap is +0.140 raw
  and +0.043 once answer-span retention is matched, i.e. mostly a restatement
  of the answer-span gap: the probe's mislabels pull quota budget away from true
  VALUE tokens document-wide, and the answer is one of those tokens.
- per-role composition (`role_retention`, keyed by oracle roles) is close in the
  7 matched pairs: delimiter 0.140 vs 0.140, value 0.427 vs 0.382, key 0.000 vs
  0.093. The probe spends ~9% of its budget on true-KEY tokens that the
  `paper_no_key` quota zeroes out. Over all 100 pairs the composition gap is
  wider (value 0.490 vs 0.344, key 0.000 vs 0.135).

What this does and does not establish. Over all 100 pairs the probe keeps much
less of the answer span (0.793 vs 0.532) and much less of the true VALUE set
(0.490 vs 0.344); those gaps move in the direction that would EXPLAIN the
collapse, and may account for most of it. In the 7 pairs where answer-span
retention is matched, the collapse persists 5-0 with no aggregate retention
difference left to explain it. That is suggestive of an effect beyond budget
allocation, but it does not establish one: those 7 pairs were selected on a
post-treatment variable (cases where the probe happened to keep the answer),
and their split has p=0.0625. Whether better allocation would recover the
oracle gain is therefore still open, not closed.

Caveats, not to be dropped in the write-up:
- The matched subsets are 7 and 5 pairs. Their McNemar results (p=0.0625,
  p=0.25) are "not detected", NOT a kill. Only the volume-(b) verdict rests on
  the n=100 context-retention null; every statement drawn from the matched
  pairs, including the suggestion of an effect beyond allocation, rests on 7
  pairs selected post-treatment and is correspondingly weak.
- Environment equivalence vs the earlier `r2_*` files is IMPERFECT, by more
  than a rounding margin. Over 1525 overlapping Phi-3 rows (same recorded
  profile, `t4_phi3`, in both):
    - `needle_retention_mean` is EXACTLY equal on only 776 of 1525 rows (51%).
      Median absolute difference 0.00000, p90 0.01420, max 0.10312.
    - `contains` flips on 31 rows: 25 correct-then-incorrect, 6 the reverse.
    - ALL 6 of the reverse flips are on arm `full`, the uncompressed baseline,
      which evicts nothing. A flip there cannot be a compression effect, so part
      of the cross-run difference lies in generation or numerics.
    - The recorded `sliding_window` differs (2047 earlier, null here). The `run`
      field stores only model and profile; no dtype or device is recorded, and
      the transformers version of the earlier runs is unknown. A precision
      difference (`dtype: auto` resolves to fp16 on a T4 and bf16 on an L4) is a
      plausible cause but is NOT verifiable from these rows, so no cause is
      claimed here. At target_tokens 1800 < 2047 the sliding window should be a
      no-op, which makes it an unlikely explanation on its own.
  Finding 7's internal oracle-vs-probe contrast is unaffected, because both its
  sweeps ran in one runtime and its `full` and `snapkv` rows are byte-identical
  across them. But its absolute rates must NOT be quoted interchangeably with
  Finding 6's, and any future cross-file comparison needs dtype and device
  recorded per row first.

## PRE-REGISTERED: the id-span test (item 5, token-specific hypothesis (b))

Written BEFORE the sweeps were run, so the decision rule cannot be chosen after
seeing the numbers. FINDING 7 rejected the VOLUME form of (b); this tests the
token-specific form: do the few tokens naming the QUERIED RECORD survive?

### Local pre-check (tokenizer only, 40 t4_phi3 prompts, no GPU)

| quantity | result |
|---|---|
| `needle["record_id"]` present | 40/40 (every record format) |
| id string unique in `doc_text` | 40/40 (uniqueness guard never fires here) |
| id span length | exactly 6 tokens, every format |
| id -> answer token distance | min 2, median 36, max 97 |
| id INSIDE FINDING 7's +/-32 window | **19/40 (48%)** |

Per format, mean id->answer distance: csv 16, markdown_table 23, json_compact 26,
html_table 29, logfmt 32, xml 43, yaml 48, json 50. Verbose formats spend more
tokens per record on keys and punctuation, so the id sits further from the value.

**This is a limitation of FINDING 7 that was not known when it was written.**
W=32 was documented as "not tuned", and it turns out to straddle the id
distribution: the id was inside the measured window in about half of prompts and
diluted there to ~6 of 64 tokens. So FINDING 7's null partially covered the id
tokens, weakly and inconsistently. It does not settle the token-specific
question, and the id metrics below isolate what it blurred.

### Design (sized on FINDING 6, which yielded 198 matched pairs)

`ctx_oracle`/`ctx_probe` failed on power, not on method: 50 samples per budget
over 2 budgets left 7 matched pairs. New sweeps `id_oracle` / `id_probe`:
all 8 t4_phi3 formats x 25 = **200 prompts**, budgets **0.1 / 0.2 / 0.3**, fp,
arms `full` + `snapkv` (byte-identity control) + `rc_quota:paper_no_key` (the
faithful arm). The score-multiplier arm is dropped to buy sample size. 2800
evaluations, ~68 min at the observed L4 rate of 1.46 s/eval. Fresh `--out`
(`r2_id_phi3.jsonl`): resume skips existing `row_key`s, so new metric fields
appear only on new rows.

New metrics in `retention_metrics`: `id_retention_mean`, `id_retention_min`,
`id_answer_joint`, `id_tokens`, `id_answer_distance`. `id_answer_joint` is the
one no existing metric covers -- the fraction of (layer, head) keeping EVERY id
token AND every answer token, since retrieval needs both in the same head's
cache. It is all-or-nothing per head, mirroring `contains`.

### Decision rule, fixed in advance

Pair by `sample_id`; keep only pairs where BOTH members fall in the same
0.2-wide `needle_retention_mean` bin. Then:

- token-(b) **SUPPORTED** if probe `id_retention_mean` or `id_answer_joint` is
  lower AND `contains` still splits.
- token-(b) **DEAD** if both id metrics match between the arms and `contains`
  still splits.
- Report exact McNemar discordant counts for every matched subset. A null from a
  thin subset is "NOT DETECTED", never a kill -- the FINDING 7 lesson.

Two things to hold to when reading it:

1. The matching variable `needle_retention_mean` is POST-treatment, the same
   caveat FINDING 6 and FINDING 7 share. It is stated, not solved.
2. `id_answer_distance` is PRE-treatment -- fixed by the document before any
   arm runs -- so stratifying on it is legitimate and is NOT the stratification
   trap. Report the comparison split into near (id inside +/-32) and far
   (outside) strata. Prediction recorded now: if (b) is real, the effect should
   be LARGER in the far stratum, because there the quota has no reason to keep
   the id and the recent-window/snapkv machinery cannot incidentally rescue it.

---

## FINDING 8: the probe evicts the queried record's id, and does so far more than it loses the answer

Source: `rc_quantkv_results/r2_id_phi3.jsonl` (Drive), 2800 rows, Phi-3-mini-4k-instruct on
an L4, T=1800, 8 formats x 25 samples x 3 budgets x {full, snapkv, quota},
sweeps `id_oracle` + `id_probe`. Run 2026-12-04. All 1400 rows carry id metrics:
every format in the `t4_phi3` profile is a record format, so the "nested formats
have no record id" exclusion never fires here. `id_tokens` is 6 in every single
row -- the id is a fixed-width 6-token span, which makes the retention figures
directly comparable across formats.

### Validity gates, both passed before any analysis

- **Instrumentation gate.** On the uncompressed `full` arm, `id_retention_mean`
  and `id_answer_joint` are exactly 1.0 in all 200 rows. The span localisation
  is therefore correct: an uncompressed cache keeps everything, so anything less
  than 1.0 would have meant the id positions were wrong.
- **Internal control.** 1400 oracle/probe pairs matched on
  (format, sample_id, budget, arm, quant, protected_window). Of the 800 pairs on
  the `full` and `snapkv` arms -- which do not consult role labels at all --
  **0 are mismatched**. The two sweeps are the same computation except for the
  label source, so the quota-arm contrast below is not a runtime artefact. This
  is the control that FINDING 7's cross-runtime comparison lacked.

### The result (quota arm, 200 prompts x 3 budgets = 600 paired rows)

| budget | n | d_id | d_answer | id_answer_joint O -> P | contains O -> P (discordant) |
|---|---|---|---|---|---|
| 0.1 | 200 | **+0.383** | +0.028 | 0.036 -> 0.002 | 6/200 -> 1/200 (6 vs 1) |
| 0.2 | 200 | **+0.511** | +0.087 | 0.172 -> 0.005 | 39/200 -> 10/200 (31 vs 2) |
| 0.3 | 200 | **+0.579** | +0.134 | 0.360 -> 0.009 | 79/200 -> 23/200 (64 vs 8) |

No ratio column: d_answer at budget 0.1 is 0.028, so a ratio there is an
artefact of a near-zero denominator. The honest number is the absolute level --
id retention 0.808 -> 0.228 at budget 0.3.

`d_x` = oracle minus probe, averaged over the same pairs. Absolute id retention
falls 0.521/0.708/0.808 (oracle) to 0.138/0.196/0.228 (probe): under probe
labels the quota keeps roughly a fifth of the record id, and the deficit WIDENS
as the budget grows, which is the opposite of what a pure capacity shortage
would do.

`id_answer_joint` -- the fraction of layer/head slices that retain every id
token AND every answer token -- collapses from 0.360 to 0.009 at budget 0.3. It
is the all-or-nothing quantity that mirrors `contains`, and it is effectively
zero under the probe.

### Pre-registered distance stratification (pre-treatment, so legitimate)

Median `id_answer_distance` is 32 tokens, pooled over budgets:

| stratum | n | d_id | d_answer |
|---|---|---|---|
| near (<= 32) | 306 | +0.445 | +0.071 |
| far (> 32) | 294 | **+0.540** | +0.094 |

Those n count prompt-budget rows, so roughly 102 and 98 independent prompts.

The pre-registered prediction was that the effect should be LARGER in the far
stratum, because there the protected recent window and SnapKV's local machinery
cannot incidentally rescue the id. It is: +0.540 vs +0.445. The effect is
present in BOTH strata, so it is not an artefact of the window boundary.

### What this does and does not establish

Established: under probe labels the quota evicts the queried record's id
preferentially -- the id deficit is several times the answer-span deficit on the
same pairs, at every budget, in both distance strata, with an exact internal
control. The verdict on the token-specific form of hypothesis (b) is NOT YET SET:
the pre-registered decision rule requires the matched analysis in caveat 3, which
has not been run. See the verdict section appended below once it has.

One property that strengthens what is established: `id_retention_mean` and
`needle_retention_mean` are both computed from `cache.kept_positions`, not from
RoPE. They are therefore unaffected by the open `cache_position` RuntimeWarning,
which fires on every compressed evaluation in both sweeps identically. `contains`
is NOT immune to it. FINDING 8's core evidence is retention, not `contains`.

NOT established, and must not be written as if it were:

1. **Causation of the `contains` collapse.** That `d_id` exceeds `d_answer` shows
   the id is lost preferentially; it does not show the id loss is what breaks
   retrieval. The answer span is also lost (d_answer up to +0.134) and `contains`
   is all-or-nothing, so part of the collapse is attributable to the answer
   alone. The outstanding test is conditional: among pairs where the answer span
   is FULLY retained, does `contains` still track id retention? That isolates the
   id's contribution and has not been run.
2. **Why the probe drops the id.** The obvious candidate is that the probe
   assigns the id span a different role than the oracle does, so it falls outside
   the protected quota. This has not been measured -- the per-token predicted
   labels for the id positions are not in these rows. Do not assert it.
3. The pre-registered retention-binned matching (both pair members in the same
   0.2-wide `needle_retention_mean` bin) was NOT run. It was specified as the
   primary analysis, but that variable is post-treatment -- the same trap
   FINDING 6 and FINDING 7 fell into -- and the raw deficit is large enough to
   read without it. The pre-treatment distance stratification above is the
   legitimate control and it agrees. Running the binned version anyway, and
   reporting it whatever it shows, is honest and cheap; it is outstanding.

### Correction to FINDING 7's scope

FINDING 7 reported that `answer_context_retention` (role-blind volume over a
+/-32 window) does not differ between the arms, and concluded the probe "does
not lose the answer's local context by volume". That stands, and FINDING 8 shows
why it was the wrong instrument: the median id-answer distance is exactly 32, so
W=32 straddles the id distribution, and where the window does cover the id the
6-token span is diluted roughly 6-in-64 by surrounding tokens. A 6-token effect is too diluted in that
window for a volume metric to isolate, and the probe additionally retains true
KEY tokens that the oracle evicts (`key_over_v` 0.67-0.94 vs 0.000), which can
offset id loss within the same window. The null in FINDING 7 was real for what it
measured and uninformative about hypothesis (b).

### Verdict, from the pre-registered matched analysis

Run on the banked rows, no new compute. Quota pairs kept only where the oracle
and probe `needle_retention_mean` fall in the same 0.2-wide bin: **257 of 600
pairs survive, 152 distinct prompts**, and the matching works -- residual
`d_needle_retention_mean` is +0.018 (O 0.452 / P 0.435).

| subset | n | prompts | d_id | d_needle | d_id_answer_joint | d_value | contains O/P | discordant | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| pooled | 257 | 152 | **+0.404** | +0.018 | +0.138 | +0.037 | 41 / 21 | 24 vs 4 | **0.00018** |
| budget 0.1 | 116 | 116 | +0.330 | +0.013 | +0.021 | +0.021 | 1 / 1 | 1 vs 1 | 1 |
| budget 0.2 | 75 | 75 | +0.436 | +0.026 | +0.147 | +0.042 | 15 / 7 | 9 vs 1 | 0.0215 |
| budget 0.3 | 66 | 66 | +0.497 | +0.018 | +0.334 | +0.060 | 25 / 13 | 14 vs 2 | 0.0042 |

By the rule fixed in advance -- probe `id_retention_mean` or `id_answer_joint`
lower AND `contains` still splitting -- the token-specific form of hypothesis (b)
is **SUPPORTED**. With answer-span retention matched to within 0.018, the id
deficit is undiminished (+0.404 vs +0.491 unmatched) and `contains` still splits
24 to 4, p = 0.00018. Budget 0.1 is a null, but a floor one: `contains` is 1/116
in BOTH arms, so there is no signal there to split. Budgets 0.2 and 0.3 are both
significant on their own.

**The id is specifically targeted, not lost as part of a general VALUE deficit.**
On the same matched pairs, generic true-VALUE retention falls only +0.037
(O 0.207 / P 0.170) while the id falls +0.404 -- an order of magnitude more. On
all 600 pairs the contrast is +0.063 vs +0.491. So "preferentially" is the right
word: the probe is not merely shedding VALUE tokens with the id among them.

Caveat 1 is NOT resolved by the cleanest route. Conditioning on the answer span
being FULLY retained in both arms leaves **n = 2 pairs** -- by the pre-registered
rule that reads NOT DETECTED, never a kill. The matched analysis above is the
weaker but pre-registered substitute: it equalises answer retention on average
rather than exactly. The matching variable remains post-treatment, which the
pre-treatment distance stratification independently corroborates but does not
replace. The strongest honest statement is: with the answer-span deficit held to
+0.018, a large id deficit and a significant `contains` gap both remain, so the
id loss carries explanatory weight that the answer loss alone does not account
for.

Caveat 3 is now closed -- the pre-registered analysis was run and reported as
specified, including the budget-0.1 null. Caveat 2 (why the probe drops the id)
remains open and unmeasured; the flat probe id retention across budgets
(0.158 / 0.251 / 0.305 matched) hints at a label-assignment floor rather than a
capacity effect, which is a hypothesis to test, not a finding.
