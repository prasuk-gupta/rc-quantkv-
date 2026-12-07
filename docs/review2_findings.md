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

---

## FINDING 9 — The quota-over-multiplier advantage replicates on Qwen2.5-7B at n=200, and is budget-dependent

> POINTER (added 2026-12-06, no result below is changed): the single-seed
> significance statements in this section are superseded at n=400 by FINDING 12
> (seed replication). The n=200 numbers here stand as single-seed facts.


Source: `r2_qwen7b_main.jsonl`, sweep `model2_main`, run 2026-12-04 (83 min, L4).
Qwen2.5-7B-Instruct, T=4096, json+xml, n=200 per cell, 2800 rows.
Arms: `full` / `snapkv` / `rc_snapkv:suppress_key` (role multipliers) / `rc_quota:paper_no_key` (role quotas).
Budgets 0.2 and 0.3, quants fp16 and INT4. This is the professor's item 1 as worded, term for term.

Instrumentation gate: fp `full` arm `needle_retention_mean` = 1.000 on all 200 prompts.

### Accuracy (`contains`)

| budget | quant | full | SnapKV | Multipliers | Quotas | compression |
|---|---|---|---|---|---|---|
| 0.2 | fp16 | 0.660 | 0.390 | 0.470 | **0.610** | 5.00x |
| 0.3 | fp16 | 0.660 | 0.495 | 0.585 | **0.640** | 3.33x |
| 0.2 | INT4 | 0.630 | 0.370 | 0.420 | **0.625** | 14.97x |
| 0.3 | INT4 | 0.630 | 0.475 | 0.580 | **0.635** | 10.35x |

Ordering is monotone (SnapKV < multipliers < quotas) in all four cells.

### Paired exact tests (McNemar, two-sided sign test on discordant pairs, n=200 paired prompts)

vs SnapKV:

| quant | budget | arm | win | lose | p |
|---|---|---|---|---|---|
| fp | 0.2 | multipliers | 22 | 6 | 3.7e-03 |
| fp | 0.2 | quotas | 50 | 6 | 1.0e-09 |
| fp | 0.3 | multipliers | 27 | 9 | 3.9e-03 |
| fp | 0.3 | quotas | 36 | 7 | 9.0e-06 |
| int4 | 0.2 | multipliers | 18 | 8 | 7.6e-02 |
| int4 | 0.2 | quotas | 57 | 6 | 1.6e-11 |
| int4 | 0.3 | multipliers | 28 | 7 | 5.1e-04 |
| int4 | 0.3 | quotas | 41 | 9 | 5.6e-06 |

Quotas vs multipliers directly -- the contrast the novelty claim rests on:

| quant | budget | quota win | mult win | p |
|---|---|---|---|---|
| fp | 0.2 | 34 | 6 | 8.4e-06 |
| fp | 0.3 | 17 | 6 | 3.5e-02 |
| int4 | 0.2 | 45 | 4 | 8.2e-10 |
| int4 | 0.3 | 19 | 8 | 5.2e-02 |

### What this establishes

1. **Budget reservation beats score reweighting, and the margin is budget-dependent.** At 20% the contrast is decisive (p=8.4e-06 fp, 8.2e-10 int4). At 30% it is marginal (p=0.035 fp, 0.052 int4) and **does not survive Bonferroni correction across the four contrasts** (threshold 0.0125); the correction must be stated. The honest statement is that reservation matters most when budget is scarce, which is the regime that motivates the work -- not that it dominates everywhere.
2. **INT4 operates on an unchanged kept set, and is within noise for quotas.** VERIFIED 2026-12-05 (Cell 13). `kept_tokens` and `needle_retention_mean` are identical between fp and INT4 on **200/200 prompts in all six arm-budget cells** -- quantization cannot alter which tokens are kept, confirming the Week-4 design analysis. An earlier draft of this finding claimed that reweighted scores 'degrade with quantized keys'; that was wrong and is withdrawn.
   Within-arm paired fp-vs-INT4 tests: quotas p=0.581 (b=0.2) and p=1.000 (b=0.3) -- **flat across precision, as claimed**. Multipliers p=0.052 (16 fp-only vs 6 INT4-only) at b=0.2 and p=1.000 at b=0.3. SnapKV p=0.424 / 0.388. Interaction test (does INT4 widen the quota-minus-multiplier gap?): b=0.2 gap_grew 21 vs shrank 9, **p=0.043**; b=0.3 8 vs 8, **p=1.000**.
   **Supportable claim: INT4 costs quotas nothing.** The suggestion that it specifically penalises multipliers rests on one marginal p=0.043 at one budget with an exact null at the other, and does not survive correction for the two interaction tests. It goes in the paper as a direction for future work, not as a result.
3. **Near-lossless at ~15x, WITH ORACLE ROLES.** INT4 + 20% quotas reaches 0.625 against the INT4 full-cache baseline of 0.630, at 14.97x. This number may never appear unqualified -- every row is `role_source='oracle'`, and FINDING 7 shows the deployable probe drops the gain below SnapKV. Any abstract sentence must carry 'with oracle roles'.

### What this does NOT establish

1. **Oracle roles.** `role_source='oracle'` on every row. FINDING 7's probe penalty is not re-measured here and must be assumed to apply.
2. **Not cross-model comparable.** The Qwen full-cache baseline is 0.660 (fp) / 0.630 (INT4) against Phi-3's higher baseline, so these are absolute accuracies on a harder-for-this-model configuration. The claim is that the ordering replicates, not that the effect size transfers.
3. **Two formats only** (json, xml). Density effects are carried by the Phi-3 8-format sweeps.

### Item 7 (overhead) -- PARTIAL, most columns are NOT per-arm

Same file, fp arms, means over 200 prompts:

| arm | budget | compress_s | decode tok/s | peak_MB | prefill_peak_MB |
|---|---|---|---|---|---|
| full | 1.00 | 0.0081 | 13.26 | 15319 | 19591 |
| snapkv | 0.20 | 0.0303 | 15.77 | 14908 | 19591 |
| multipliers | 0.20 | 0.0271 | 15.77 | 14908 | 19591 |
| quotas | 0.20 | 0.0435 | 15.77 | 14908 | 19591 |
| snapkv | 0.30 | 0.0233 | 15.58 | 14979 | 19591 |
| multipliers | 0.30 | 0.0270 | 15.58 | 14979 | 19591 |
| quotas | 0.30 | 0.0434 | 15.58 | 14979 | 19591 |

- **Quota allocation costs ~13 ms over SnapKV** (0.0435 vs 0.0303 s), a one-time cost against a 3.70 s prefill: ~0.4%.
- **Decode timing IS per-arm; memory is NOT.** Cell 13, exact per-row equality across the three compressed arms: `decode_seconds` 0/200 identical, `decode_tokens_per_second` 0/200, `compress_seconds` 0/200 -- all genuinely per-arm. But `peak_memory_mb` and `prefill_peak_memory_mb` are **200/200 byte-identical**, i.e. process-level and shared; they must be dropped from any per-arm table. The identical decode *means* (15.77 tok/s at b=0.2 for all three arms) are expected rather than suspicious: decode throughput is governed by kept-cache size, which is equal across arms by construction, so the arms differ only in which tokens are kept. The 13.26 -> 15.77 tok/s full-vs-compressed gain (+19%) stands.
- **`prefill_seconds` is identical (3.698 s) across all arms** because the prefill is computed once per prompt and shared between arms. It is therefore NOT per-arm attributable in this file and must not be reported as if it were.
- **Peak memory barely moves** (15319 -> 14908 MB, -2.7%) *even at 14.97x KV compression*, because at 7B/4K the weights (~15.2 GB) dominate and the KV cache is only ~0.24 GB. The compression shows up in `kv_bytes`, not in process peak RAM at this context length. This is a real limitation to state plainly: the memory benefit materialises at long context or large batch, neither of which we can run on a 24 GB L4 under eager attention.
- **All timings are under eager attention**, mandatory because SnapKV-style scoring needs materialised attention probabilities. This inflates prefill for every arm including `full`, so inter-arm ratios are meaningful and absolute latency is not deployment-representative. The table must say so.
- **`probe_seconds` is null throughout** -- this sweep is oracle-labelled. The probe's cost must be read off the Phi-3 `id_probe` rows where `role_source='probe'`.

---

## FINDING 10 -- The Qwen quota-over-SnapKV gain survives at Mandal's own budget (B=0.05). Verified 2026-12-06.

> POINTER (added 2026-12-06, no result below is changed): the single-seed
> significance statements in this section are superseded at n=400 by FINDING 12
> (seed replication). The n=200 numbers here stand as single-seed facts.


Run: `r2_qwen7b_lowbud.jsonl`, sweep `model2_lowbudget`, 2026-12-05, 80 min on L4,
2800 rows, n=200/cell, gate `fp full needle_ret = 1.000`. No `budget_clamped`
warnings anywhere in the log, so the B=0.05 cell tests what it claims to: the kept
budget is not silently floored by the protected window.

### Why this run existed

Mandal 2026 (arXiv:2607.13205), our antecedent, reports a combined-vs-SnapKV margin
of +0.00 on Qwen2.5-7B at B=5% and marks the over-baseline lever absent on Qwen
entirely (their Table 5, C9). Our `model2_main` measured +0.220 at B=0.2. Before
claiming a contradiction we had to rule out the obvious confound -- that they report
a low-budget regime and we did not. Our own Phi-3 `id` sweep had a floor null at
B=0.1, so the risk was live.

### The budget curve (EM, fp16, n=200/cell)

| budget | SnapKV | Multipliers | Quotas | quota - snapkv | compression |
|---|---|---|---|---|---|
| 0.05 | 0.035 | 0.075 | 0.140 | +0.105 | 19.95x |
| 0.10 | 0.160 | 0.245 | 0.400 | **+0.240** | 9.99x |
| 0.20 | 0.370 | 0.455 | 0.605 | **+0.235** | 5.00x |
| 0.30 | 0.485 | 0.580 | 0.640 | +0.155 | 3.33x |

(0.20 and 0.30 are from `model2_main`; same 200 prompts, same arms, same precisions,
so the two files stack into one curve.)

METRIC-CONSISTENCY CHECK, 2026-12-06. An earlier draft of this table stacked `em`
at B=0.05/0.10 against `contains` at B=0.20/0.30, because the `model2_main` summary
table did not label which column it printed. Re-read from the raw rows: the B=0.20/
0.30 `contains` values are 0.390/0.470/0.610 and 0.495/0.585/0.640, whereas the `em`
values are those above. The table is now `em` throughout. Every curve and figure in
the paper must state its metric; the two differ by up to 0.02 per cell, which is
enough to distort the shape of the curve.

SHAPE, corrected. On consistent `em` the margin is 0.105 / 0.240 / 0.235 / 0.155 --
a PLATEAU across B=0.10-0.20, not a peak at B=0.10 as the mixed-metric draft said.
Still non-monotone, still falling at both ends (floor effect at 0.05 where absolute
accuracy is 0.140 against a full-cache 0.660; ceiling effect at 0.30 where SnapKV
already keeps most of what matters).

### Paired tests, exact two-sided sign test on discordant pairs

Bonferroni across the full curve: 4 budgets x 2 precisions x 3 contrasts = 24 tests,
threshold 0.05/24 = **0.0021**. Stating the correction is mandatory.

EM, quotas vs SnapKV:
- fp  b=0.05: win 21, lose 0, p = 9.54e-07  -- CLEARS
- fp  b=0.10: win 49, lose 1, p = 9.06e-14  -- CLEARS
- int4 b=0.05: win 21, lose 1, p = 1.10e-05 -- CLEARS
- int4 b=0.10: win 47, lose 4, p = 2.42e-10 -- CLEARS

EM, quotas vs multipliers:
- fp  b=0.05: win 17, lose 4, p = 0.0072   -- does NOT clear 0.0021
- fp  b=0.10: win 36, lose 5, p = 7.84e-07 -- CLEARS
- int4 b=0.05: win 16, lose 3, p = 0.00443 -- does NOT clear
- int4 b=0.10: win 32, lose 4, p = 1.94e-06 -- CLEARS

EM, multipliers vs SnapKV:
- fp  b=0.05: win 10, lose 2, p = 0.0386   -- does NOT clear
- fp  b=0.10: win 20, lose 3, p = 0.000488 -- CLEARS
- int4 b=0.05: win 8, lose 1, p = 0.0391   -- does NOT clear
- int4 b=0.10: win 21, lose 6, p = 0.00592 -- does NOT clear

The `contains` metric agrees with `em` throughout (largest divergence: fp b=0.05
multipliers-vs-SnapKV, p=0.065 vs 0.039 -- both non-clearing either way). The
conclusions do not depend on which of the two metrics is reported.

### Claim 1 -- The budget-regime confound is ruled out, and the effect is
### budget-dependent but does not vanish.

The ordering SnapKV < multipliers < quotas holds at B=0.05 and B=0.10, so Mandal's
+0.00 at B=5% is NOT explained by us having tested an easier regime. At B=0.05 the
quota-over-SnapKV discordance is 21-0 in fp16 -- perfectly one-sided -- at
p=9.5e-07, far inside the corrected threshold.

But the margin is genuinely budget-dependent: +0.105 at 0.05, +0.240 at 0.10,
+0.235 at 0.20, +0.155 at 0.30 (all `em`). The curve is NON-MONOTONE, forming a plateau across
B=0.10-0.20 and falling at both ends. The fall at the low end is the floor effect (absolute
accuracy is 0.140 against a full-cache 0.660, so there is little headroom); the fall
at the high end is the ceiling effect (at B=0.3 SnapKV already keeps most of what
matters). This is a better story than a flat claim and it is the one the data
supports. The paper must plot the curve, not quote a single budget.

### Claim 2 -- Quotas beat SnapKV everywhere on the curve; quotas beat multipliers
### only above B=0.05.

Quotas-vs-SnapKV clears Bonferroni in all eight budget-precision cells. Quotas-vs-
multipliers clears at B=0.10 and B=0.20 (both precisions; B=0.20 p=8.4e-06 fp,
8.2e-10 int4, from `model2_main`) but NOT at B=0.05 (p=0.0072 / 0.0044) and NOT at B=0.30
(p=0.035 / 0.052). So the specific advantage of budget RESERVATION over score
REWEIGHTING is real but confined to the middle of the budget range. At the extremes
the quota-vs-multiplier difference is NOT SIGNIFICANT AFTER CORRECTION -- which is
not the same as absent, and must not be written as "indistinguishable"; 17-4 is a
real imbalance that this n cannot resolve.

CORRECTION to an earlier draft of this finding, which claimed "role-awareness beats
role-blindness everywhere tested" and that at the extremes "both still beat SnapKV".
That is FALSE under our own threshold. Multipliers vs SnapKV fails 0.0021 in most
cells: B=0.05 p=0.039/0.039, B=0.10 int4 p=0.0059, B=0.20 p=0.0037/0.076,
B=0.30 fp p=0.0039. Only the QUOTA arm beats SnapKV in every cell on the curve.
Supportable claim: budget reservation beats role-blind eviction at every budget and
precision tested; score reweighting beats it reliably only at B=0.10 in fp16.

### Claim 3 -- Third independent confirmation that quantization cannot change the
### kept set.

`needle_ret` is byte-identical fp vs INT4 in all six compressed cells
(0.213/0.213, 0.361/0.361, 0.250/0.250, 0.427/0.427, 0.348/0.348, 0.565/0.565).
This now holds on three separate runs. INT4 at B=0.05 delivers 35.8x compression at
an EM cost of 0.010 against fp16 (0.140 -> 0.130, within noise). Consistent with
FINDING 9 Claim 2: INT4 costs quotas nothing.

### Mechanism -- what key_over_v does and does not show

`key_over_v` at B=0.05: SnapKV 1.496, multipliers 0.001, quotas 0.000. The SnapKV
figure is informative: at a brutal budget a role-blind scorer spends half again its
proportional share on KEY tokens, schema scaffolding the answer does not need. That
is the defect both role-aware arms correct.

It is NOT the mechanism that separates our two role-aware arms, and an earlier draft
of this finding wrongly called it "the entire effect". Multipliers sit at 0.001 and
quotas at 0.000 -- effectively identical -- yet quotas beat multipliers 36-5 at
B=0.10 (p=7.8e-07). Suppressing KEY therefore cannot explain the gap. What separates
them is that quotas RESERVE budget for VALUE tokens while multipliers only
down-weight KEY and let the freed budget go wherever the raw scores point. This
matches the project's standing mechanism finding: the lever is budget share, not
per-token bias. Note also that `key_over_v = 0` is true BY CONSTRUCTION for
`paper_no_key` (alpha_KEY = 0); it confirms the arm is implemented as specified and
is not independent evidence of anything.

### MANDATORY CAVEATS -- these do not weaken with better p-values

1. **ORACLE ROLES.** Every number here uses ground-truth role labels. FINDING 7
   measured a 94.7%-F1 probe collapsing the Phi-3 gain from 0.70 to 0.055, below
   SnapKV. Mandal's Sec. 6 reports the same collapse (18-32 EM points, 0.98->0.66,
   at 0.9952 probe accuracy). No sentence in the abstract or conclusion may state
   these margins without "with oracle roles" attached. The contradiction with
   Mandal is a contradiction about the ORACLE ceiling on Qwen, not about a
   deployable system.
2. **The contradiction is now claimable, and it is the most attackable sentence in
   the paper.** We did the one check that could have killed it and it survived.
   A reviewer who knows Mandal will still press on prompt construction, the needle
   task, and the role labeler -- all of which differ from theirs. State the
   difference in setup plainly rather than implying their result is wrong.
3. Single seed (1234) for prompt generation, as with every other sweep.


---

## CORRECTION FAMILY -- declared once, 2026-12-06. Supersedes the threshold stated in FINDING 9.

FINDING 9 corrected across 4 contrasts (threshold 0.0125). FINDING 10 corrected
across 24 (threshold 0.0021). Two different families in one paper is indefensible,
and choosing the family after seeing the results is worse. Fixing it in the
conservative direction:

**The family is the whole Qwen budget curve: 4 budgets x 2 precisions x 3 contrasts
= 24 tests, threshold 0.05/24 = 0.0021.** Every Qwen significance statement in the
paper is judged against 0.0021.

Consequence for FINDING 9, which must be re-labelled: its fp multipliers-vs-SnapKV
results at B=0.20 (p=0.0037) and B=0.30 (p=0.0039) NO LONGER CLEAR. Its
quotas-vs-SnapKV results (1.0e-09, 9.0e-06, 1.6e-11, 5.6e-06) and its
quotas-vs-multipliers results at B=0.20 (8.4e-06 fp, 8.2e-10 int4) still clear.
Its quotas-vs-multipliers results at B=0.30 (0.035 fp, 0.052 int4) did not clear
under either family.

Net effect across both findings: the QUOTA arm's advantage over SnapKV is the only
claim that survives correction in every cell. Everything else is budget-dependent
and must be reported as such.


---

## FINDING 10 ADDENDUM -- INT4 is free at low budgets too, and the interaction is null. Verified 2026-12-06.

Within-arm paired fp -> INT4 (exact sign test on discordant pairs, `em`, n=200):

| budget | arm | fp-only | int4-only | p |
|---|---|---|---|---|
| 0.05 | snapkv | 2 | 1 | 1.000 |
| 0.05 | multipliers | 4 | 2 | 0.688 |
| 0.05 | quotas | 4 | 2 | 0.688 |
| 0.10 | snapkv | 3 | 4 | 1.000 |
| 0.10 | multipliers | 4 | 3 | 1.000 |
| 0.10 | quotas | 8 | 4 | 0.388 |

Interaction (does INT4 cost multipliers more than quotas, per prompt?):
- b=0.05: mult-hurt-more 6, quota-hurt-more 6, p = 1.000
- b=0.10: mult-hurt-more 7, quota-hurt-more 9, p = 0.804

Two consequences.

1. **"INT4 is within noise" is now TESTED, not asserted.** The 0.140 -> 0.130 drop
   for quotas at B=0.05 is 4 prompts one way and 2 the other (p=0.688). No arm at
   either budget shows a significant precision effect. INT4 buys 35.8x compression
   at B=0.05 and 25.2x at B=0.10 for no measurable accuracy cost.

2. **The retracted claim stays retracted, and is now dead.** FINDING 9 withdrew the
   suggestion that reweighted scores "degrade with quantized keys", noting it rested
   on a single marginal p=0.043 at B=0.20 with an exact null at B=0.30. The
   interaction is now null at B=0.05 (p=1.000) and B=0.10 (p=0.804) as well. Four
   budgets, one marginal result, three nulls. The paper must not carry this
   suggestion even as future work framed as promising; if mentioned at all, it is
   mentioned as tested and not found.

---

## FINDING 11 -- Mandal comparability resolved by reading the paper. One earlier framing was wrong. 2026-12-06.

Source: Mandal, arXiv:2607.13205v1, 6 pages, Sec. 4-7 and Tables 3-5, read in full.

### CORRECTION: C9 is not the claim we contradict.

An earlier note here and in the tracking doc said Mandal's Table 5 row C9 "marks the
over-baseline lever absent on Qwen" and treated that as the thing our Qwen result
contradicts. That conflates two different comparisons.

C9 is the **over-baseline** lever: whether the combined method exceeds the
FULL-CACHE baseline. Their Table 3 is read against a full-cache baseline of 0.88,
and their text says the combined method "matches or modestly exceeds the full
cache" at higher budgets. C9 absent on Qwen means combined does not beat full cache
on Qwen.

**We never claimed to beat full cache.** Our quotas reach 0.605 against a full-cache
0.660 at B=0.2, and 0.140 against 0.660 at B=0.05. We are below full cache
everywhere. So we do not contradict C9 at all, and any draft sentence saying we do
must be struck.

### What we DO contradict, stated exactly.

Their Sec. 5: "the low-budget combined-vs-SnapKV gain at B=5% makes it concrete:
+0.36 (Llama), +0.24 (Mistral), **+0.00 (Qwen)**."

That is combined-vs-SnapKV at B=5% on Qwen -- the same contrast, the same budget,
the same baseline as ours. They measure +0.00. We measure **+0.105 EM** (21-0
discordant, p=9.5e-07). This single sentence is the contradiction. It is narrower
than "the lever is absent on Qwen" and it is the only version the data supports.

### The three comparability questions, answered.

**(a) Is their "combined" arm quota-like or reweighting-like? QUOTA-LIKE -- it is
our arm.** Table 3's header is "Combined SnapKV x role-conditional (no-key,
alpha_KEY=0)", and their conclusion describes "a role-conditional allocator that
fits on any score under a single tuned hyperparameter (three role weights fixed by
the diagnosis)". alpha_r is a per-role budget fraction, and alpha_KEY=0 is exactly
what our `rc_quota:paper_no_key` was built to replicate. The arms correspond.
Consequence: the contradiction does NOT narrow to "quotas specifically" as I
speculated -- their combined is the quota arm, so it is a head-to-head
disagreement on the same mechanism.

**(b) Oracle or probe? ORACLE-EQUIVALENT.** Sec. 6: role labels are "supplied by a
structural parser in every experiment above"; the probe is introduced only as a
deployment study. A parser on synthetic JSON is ground truth, equivalent to our
oracle. Comparable.

**(c) Same budget denominator? UNRESOLVED, and now the main open risk.** Neither
their text nor ours states whether B is measured before or after the protected
window and sinks are reserved. Our config raises the budget to sinks + protected
window when smaller. If their B=5% is a different denominator, part of the
discrepancy is definitional. This must be flagged as a limitation; it cannot be
settled from the PDF.

### A LARGER setup difference, which may be the real explanation.

**Context length: theirs is 16k, ours is 4k.** They run `synthetic_json` at ctx 16k,
n=50, 4 seeds. We run json+xml at 4096 tokens, n=200, 1 seed. Their own
"Role-density boundary" paragraph argues the policy gain is bounded by role density
and shows it vanishing on a low-density corpus. Schema density and absolute token
counts differ substantially between 16k and 4k prompts. A reviewer will raise this
before anything else, and we cannot currently rule it out -- item 4 (8k/16k via
window-only scoring) is exactly the experiment that would.

Honest framing for the paper: we measure a quota-over-SnapKV gain on Qwen2.5-7B at
B=5% where the antecedent reports none, at a shorter context and a different format
mix. We should present this as a context- and corpus-dependent boundary on their
negative result, not as a refutation.

### THEIR TABLE 4 IS A DIRECT WARNING ABOUT OUR SINGLE SEED.

Table 4 is a multi-seed robustness check of their own headline over-baseline margin.
Seed 0 gives +0.10 at B=0.30; seeds 1, 2, 3 give -0.02, 0.00, -0.04. Pooled: mean
+0.01, 95% CI [-0.03, +0.07], McNemar p~0.80. Their verdict, in their words, is that
the seed-0 pattern is "a lucky draw, not a property".

The antecedent published a case where a clean single-seed effect in this exact
setting evaporated across seeds. Our entire Qwen curve is seed 1234. This elevates
`model2_seed777` / `model2_seed999` from good practice to mandatory: without them we
are vulnerable to precisely the failure the antecedent documented. If our effect is
real it will survive -- the 21-0 margin is far larger than the fragile +0.10 they
withdrew -- but it has to be shown, not assumed.

### Confirmed still ours.

Their stated limitations include "fp16-only runs", and their conclusion names
"extending to 4-bit KV quantization, and validating on real schema-dense corpora
(RAG, API logs, LongBench-style table QA)" as future work. Our INT4/INT2 interaction
(FINDING 9, 10 and the addendum) and item 2 remain genuinely new. Their probe
timing, 0.04 s/prompt vs 1.94 s for the parser, is citable for item 7.

## FINDING 12 -- Seed replication: the quota-over-SnapKV result survives a second prompt draw. Verified 2026-12-06.

> POINTER (added 2026-12-06, nothing below is edited): this is the INTERIM n=400
> analysis. The pre-specified primary analysis is FINDING 13 at n=600, which
> supersedes it. CLAIM 3 below (multipliers fail vs SnapKV at B=0.05) does NOT
> survive the third seed, and the mechanism argument built on it is retracted
> there.


TEST DECLARED BEFORE READING RESULTS. The confirmatory test is the pooled exact
two-sided sign test on discordant pairs at n=400 (200 prompts x 2 seeds), judged
against the SAME family declared in the CORRECTION FAMILY section above: 4 budgets
x 2 precisions x 3 contrasts = 24 tests, threshold 0.0021. The n=400 pooling was
pre-declared in the sweep comment in `scripts/run_ablation.py`, which states the
design as "n=200 -> 600 per cell".

Per-seed numbers below are reported as discordant-pair counts to show DIRECTION
only. They are not 16 additional significance claims. The analysis cell prints a
star on each per-seed test; those stars are diagnostic, not inferential. A cell is
never called "replicated" on the strength of clearing in one seed alone.

### Data
- seed 1234: `r2_qwen7b_main.jsonl` (B=0.20, 0.30) + `r2_qwen7b_lowbud.jsonl`
  (B=0.05, 0.10). L4.
- seed 777: `r2_qwen7b_seeds.jsonl`, sweep `model2_seed777`, 5200 rows, 107 min
  on A100, 2026-12-06. Gate: `fp full needle_ret = 1.000`. No `budget_clamped`
  warnings. All `sample_id`s carry `s777`.
- Rows deduped on (seed, quant, budget, arm, sample_id); no overlap between the
  three files, n=200 per seed per cell confirmed.
- Metric is `em` throughout. (See the METRIC-CONSISTENCY note under FINDING 10 --
  this must not be mixed with `contains`.)

### Per-seed em, fp / int4

| budget | snapkv 1234/777 | mult 1234/777 | quota 1234/777 |
|---|---|---|---|
| 0.05 fp | 0.035 / 0.060 | 0.075 / 0.075 | 0.140 / 0.195 |
| 0.10 fp | 0.160 / 0.200 | 0.245 / 0.300 | 0.400 / 0.405 |
| 0.20 fp | 0.370 / 0.425 | 0.455 / 0.490 | 0.605 / 0.595 |
| 0.30 fp | 0.485 / 0.485 | 0.580 / 0.555 | 0.640 / 0.640 |
| 0.05 int4 | 0.030 / 0.060 | 0.065 / 0.095 | 0.130 / 0.180 |
| 0.10 int4 | 0.165 / 0.205 | 0.240 / 0.285 | 0.380 / 0.395 |
| 0.20 int4 | 0.350 / 0.380 | 0.410 / 0.475 | 0.615 / 0.620 |
| 0.30 int4 | 0.470 / 0.505 | 0.570 / 0.540 | 0.635 / 0.635 |

The seed shifts task difficulty: full-cache em is 0.660 (seed 1234) vs 0.630
(seed 777), and SnapKV's floor at B=0.05 moves 0.035 -> 0.060. The arm ordering
quota > multipliers > SnapKV holds in all 16 cells regardless.

### Confirmatory result (pooled, n=400)

| contrast | cells clearing 0.0021 | per-seed direction | note |
|---|---|---|---|
| quota vs SnapKV | **8 / 8** | same sign in 16/16 | headline |
| quota vs multipliers | **8 / 8** | same sign in 16/16 | |
| multipliers vs SnapKV | 6 / 8 | same sign in 16/16 | fails at B=0.05, both precisions |

Pooled quota-vs-SnapKV discordant pairs and p:

| budget | fp | int4 |
|---|---|---|
| 0.05 | 50-2, p=6.12e-13 | 46-2, p=8.36e-12 |
| 0.10 | 94-5, p=2.38e-22 | 88-7, p=6.05e-19 |
| 0.20 | 91-10, p=1.70e-17 | 108-7, p=2.25e-24 |
| 0.30 | 73-11, p=2.25e-12 | 72-13, p=4.63e-11 |

CLAIM 1. The quota allocator beats SnapKV in every budget-precision cell at
n=400. This is the only claim here that is robust to the strictest reading of the
evidence: the largest per-seed p for this contrast is 1.29e-5, which still clears
0.05/72 = 6.9e-4 even if one (wrongly) counted all 72 printed tests as a family.

CLAIM 2. Quotas beat multipliers in all 8 cells pooled, but not in every seed
individually -- e.g. fp B=0.05 is 17-4 (p=0.0072, fails) in seed 1234 and 25-1
(p=8.05e-07) in seed 777; fp B=0.30 fails in BOTH seeds alone (p=0.0169, 0.0033)
and clears only pooled (41-12, p=8.17e-05). The direction is identical in all 16
cells, so pooling adds power without averaging over a sign change -- but these
cells rest on the pooled n, and must be reported that way.

CLAIM 3 (heterogeneous, weakest). Multipliers beat SnapKV at B=0.10/0.20/0.30
pooled, and FAIL at B=0.05 in both precisions (fp 16-5, p=0.027; int4 19-5,
p=0.0066). One cell is carried by a single seed: int4 B=0.30 pools to 45-18
(p=8.98e-04) from seed 1234's 27-7 (p=8.21e-04) against seed 777's 18-11
(p=0.265). Label this cell heterogeneous; it is the one result that would drop
under a stricter count.

### Mechanism (consistent with, not proof of)
At B=0.05 the multiplier arm fails to separate from SnapKV while the quota arm
wins 50-2. Down-weighting KEY is not by itself enough at the most aggressive
budget; reserving budget for VALUE is. This is the same separation recorded in
FINDING 10 (`key_over_v` is ~0.001 for multipliers and 0.000 for quotas, i.e.
effectively identical, yet the arms diverge sharply), and the budget dependence
is new evidence for it. It remains consistent-with, not a demonstration: we have
not ablated the reservation mechanism directly.

### Relation to Mandal's Table 4 -- a comparison NOT to make
Their Table 4 caption defines the seed-varying quantity as
"dEM = combined method - full-cache baseline". That is the OVER-BASELINE margin,
the same quantity as their claim C9 -- not our contrast, which is against SnapKV.
So it is WRONG to write "their margin flipped sign across seeds and ours does
not": those are different quantities and the comparison repeats the C9 error
corrected in FINDING 11.

What is legitimate: we adopt their multi-seed standard (they report seed 0 +0.10,
seeds 1-3 -0.02/0.00/-0.04, pooled mean +0.01, 95% CI [-0.03,+0.07], McNemar
p~0.80, and call seed 0 "a lucky draw, not a property") and apply it to our own
contrast. The like-for-like disagreement is unchanged and remains their Sec. 5
figure -- combined-vs-SnapKV at B=5% on Qwen, +0.00 -- against our pooled 50-2
(fp) and 46-2 (int4).

### Caveats that seeds do NOT address
- Their context is 16k, ours 4k. Their own role-density boundary argument makes
  this a live explanation for the whole disagreement. Item 4 remains the test.
- Pooling here is over PROMPTS (400 exchangeable pairs), not a random-effects
  model over seeds. With two seeds an across-seed interval is not meaningful.
  Per-seed counts are shown precisely so a reviewer can check the sign.
- Oracle labels throughout. FINDING 2 / FINDING 8 still bound what the probe
  delivers.
- Budget denominator is unstated in both papers (FINDING 11).

### Record
Seed 777's mean `needle_ret` is identical between fp and INT4 in every compressed
cell -- consistent with quantization not changing the kept set. NOTE: the earlier
three confirmations were byte-identical PER ROW; this one is so far only equal in
the cell means. Run the per-row check before citing it at the same strength.

## FINDING 13 -- PRIMARY pre-specified analysis at n=600: all three contrasts clear in all eight cells. 2026-12-06.

This supersedes FINDING 12 as the analysis of record. FINDING 12 is left intact
above as what the interim n=400 data showed; one of its claims does not survive.

### Why this is the primary analysis, and the sequential-analysis exposure

FACTUAL TIMELINE. Record it this way in the paper; do not paraphrase it into a
cleaner story.
1. Both seed sweeps (`model2_seed777`, `model2_seed999`) were committed in
   1d3aa71, BEFORE any seed-replication data existed, with the design stated in
   the sweep comment as "n=200 -> 600 per cell".
2. Partway through seed 777, dropping seed 999 was proposed -- on compute cost
   alone, before any seed-777 analysis had been run. Result-blind, but it was a
   proposal to stop at n=400.
3. The user lifted the cost constraint.
4. The n=400 interim analysis was run and reported (FINDING 12).
5. Seed 999 was then run. The stated reasons were to complete the pre-specified
   design AND to add power to the marginal multiplier cells.
6. There was no formal stopping rule at any point.

Step 5 is the real exposure: continuing in part because a cell was marginal is
optional continuation, and the cell named as marginal -- multipliers vs SnapKV at
B=0.05 -- is precisely the one that then flipped. State this plainly rather than
claiming the continuation was independent of the interim result.

TWO SENSITIVITY CHECKS a reader can recompute, which is why the exposure does not
change any conclusion:
- Double the family to cover both looks: 48 tests, threshold 0.05/48 = 0.00104.
  The weakest pooled cell anywhere is int4 B=0.30 multipliers-vs-SnapKV at
  p=1.57e-04. Every one of the 24 cells still clears.
- Fresh-data-only test of the overturned cell: seed 999 ALONE gives 15-0 at fp
  B=0.05 (p = 2/2^15 = 6.1e-05) and 14-0 at int4 B=0.05 (p = 1.2e-04), both
  below 0.0021 without pooling against the interim data. The overturn does not
  depend on reusing the looked-at data. This is a sensitivity analysis, not an
  additional claim.

LESSON, recorded so it is not repeated: at interim n=400 a NON-SIGNIFICANT cell
was read as a substantive budget boundary and a mechanism argument was built on
it. Non-significance at an interim n is absence of evidence. It should not have
been given a mechanism interpretation.

### Data
Three seeds x 200 prompts, Qwen2.5-7B-Instruct, ctx 4096, json+xml, oracle labels.
- seed 1234: `r2_qwen7b_main.jsonl` (B=0.20/0.30) + `r2_qwen7b_lowbud.jsonl`
  (B=0.05/0.10), L4.
- seed 777: `r2_qwen7b_seeds.jsonl`, 5200 rows, 107 min, A100.
- seed 999: `r2_qwen7b_seed999.jsonl`, 5200 rows, 108 min, A100.
Separate files per seed; dedupe on (seed, quant, budget, arm, sample_id) confirms
no overlap, n=200 per seed per cell. Metric is `em` throughout.
Family unchanged: 4 budgets x 2 precisions x 3 contrasts = 24 tests, threshold
0.0021. Confirmatory tests are POOLED only; per-seed counts show direction.

### Result

Arm ordering quota > multipliers > SnapKV holds in **24 / 24** cells
(4 budgets x 2 precisions x 3 seeds), despite the seeds differing in difficulty:
full-cache em is 0.660 (s1234), 0.630 (s777), 0.675 (s999).

All three contrasts clear 0.0021 in **8 / 8** cells. Pooled discordant pairs:

| budget | quota vs SnapKV (fp / int4) | quota vs mult (fp / int4) | mult vs SnapKV (fp / int4) |
|---|---|---|---|
| 0.05 | 73-2, 1.5e-19 / 69-2, 2.2e-18 | 56-11, 2.1e-08 / 52-13, 1.2e-06 | 31-5, 1.3e-05 / 33-5, 4.3e-06 |
| 0.10 | 146-11, 3.0e-31 / 138-13, 1.5e-27 | 106-21, 7.5e-15 / 98-14, 1.1e-16 | 60-10, 8.0e-10 / 57-16, 1.5e-06 |
| 0.20 | 131-15, 2.7e-24 / 153-11, 3.8e-33 | 97-23, 5.3e-12 / 112-16, 6.4e-19 | 60-18, 2.0e-06 / 69-23, 1.7e-06 |
| 0.30 | 103-19, 3.8e-15 / 104-17, 2.0e-16 | 58-17, 2.2e-06 / 69-18, 3.3e-08 | 65-22, 4.3e-06 / 62-26, 1.6e-04 |

CLAIM 1 (headline, unchanged and strengthened). The quota allocator beats SnapKV
in every budget-precision cell. At B=0.05 the discordance is 73-2 (fp) and 69-2
(int4) at ~20x and ~36x compression.

CLAIM 2 (unchanged). Quotas beat multipliers in all 8 cells.

CLAIM 3 -- **OVERTURNED relative to FINDING 12**. At n=400, multipliers vs SnapKV
FAILED at B=0.05 in both precisions (fp 16-5 p=0.027; int4 19-5 p=0.0066), and
FINDING 12 recorded that failure as a budget boundary and used it as mechanism
evidence. Seed 999 contributes 15-0 (fp) and 14-0 (int4) at B=0.05, and the cell
now clears: fp 31-5 p=1.3e-05, int4 33-5 p=4.3e-06. The B=0.05 boundary was an
artifact of insufficient n, not a property.

CONSEQUENCE FOR THE MECHANISM ARGUMENT. FINDING 12 argued from CLAIM 3 that
"down-weighting KEY is not enough at the most aggressive budget while reserving
budget for VALUE is." That argument is now DEAD -- multipliers do beat SnapKV at
B=0.05. What survives is weaker and purely quantitative: at B=0.05 quotas beat
SnapKV 73-2 while multipliers beat SnapKV only 31-5, and quotas beat multipliers
head-to-head 56-11. Quotas are the stronger intervention at every budget; there
is no budget at which multipliers alone suffice. Do not write a qualitative
threshold claim. The reservation mechanism is still untested directly.

The int4 B=0.30 mult-vs-SnapKV cell that FINDING 12 flagged as heterogeneous
(carried by seed 1234) remains the weakest: 62-26, p=1.6e-04. It clears, but it
is the closest to the threshold anywhere in the table.

### What this does and does not settle
SETTLED: the Qwen quota-over-SnapKV result is not a single-prompt-draw artifact.
Three independent draws, 24/24 ordering, 8/8 pooled cells per contrast.
NOT SETTLED, unchanged by any number of seeds:
- 16k (Mandal) vs 4k (ours). Their role-density boundary argument still makes
  context the leading explanation for the disagreement. Item 4 is the test.
- Oracle labels. FINDING 2 / FINDING 8 bound what the probe delivers.
- Budget denominator unstated in both papers (FINDING 11).
- Do NOT compare this to Mandal's Table 4 seed spread; that table varies the
  over-baseline margin, a different quantity (see FINDING 12 and FINDING 11).

---

## FINDING 14 -- Long context (item 4). The advantage PERSISTS at 16k; it does not demonstrably grow.

Date 2026-12-07. Qwen2.5-7B-Instruct, L4, bf16, SDPA prefill with window-only
scoring (`window-v2`), oracle roles, fp storage, seed 1234, n=50 prompts/cell
(25 json + 25 xml). Files on Drive: `anchor_sdpa_4k.jsonl`,
`longctx_sdpa_16k.jsonl`, `longctx_sdpa_16k_matched.jsonl`.

### What made this measurable at all

Eager attention materialises the full (heads, q, k) matrix regardless of
`output_attentions`, so 16k was simply unreachable. Measured here, not assumed:
eager at 4096 on a 23 GB L4 already emits allocator OOM-retry warnings (failing
to place a 1.9 GB block with 1.9 GB free) and runs ~4 s/prompt; SDPA with window
scoring runs the same prompts at ~1.6 s and reaches 16k with no allocator
pressure. Two parity gates licence the swap:
* JOB 1, recompute correctness with internals held identical: 120/120 kept sets
  identical, worst RELATIVE score difference exactly 0.000e+00 -- bit-identical.
* JOB 2, SDPA vs eager eviction: Jaccard 1.0000 on all 120 comparisons.

Scope limit to state in the paper: window scoring produces `attn_window` only,
so `h2o`, `vatp` and `rc` are ABSENT at long context. The 16k results cover
four arms (full, snapkv, multipliers, quotas) where the 4k results cover eight.

### The confound, and why the headline table is the matched one

A FIXED FRACTION is not a fixed cache. At 5% a 4k prompt keeps ~207 tokens and a
16k prompt keeps ~819 -- 4x more. On the fixed-fraction table SnapKV's em at
B=0.05 rises 0.020 -> 0.420 from that alone and every arm crowds the full arm's
0.980 ceiling. That table conflates context length with cache size and must not
be used to argue anything about context. The matched run repeats 16k at
0.0126 / 0.0252 / 0.0504 / 0.0756, which hold the ABSOLUTE kept-token count equal
to 4k's 0.05 / 0.10 / 0.20 / 0.30. Internal check: the two independent 16k runs
overlap at one cell (0.05 vs 0.0504) and agree exactly (snapkv 0.420, quota 0.740).

### Matched-cache results (em, n=50)

| kept tok | 4k snap/mult/quota | 16k snap/mult/quota | quota-snap 4k | 16k |
|---|---|---|---|---|
| ~207  | 0.020 / 0.040 / 0.260 | 0.020 / 0.020 / 0.120 | +0.240 | +0.100 |
| ~414  | 0.320 / 0.400 / 0.640 | 0.140 / 0.220 / 0.280 | +0.320 | +0.140 |
| ~828  | 0.580 / 0.760 / 0.840 | 0.420 / 0.520 / 0.740 | +0.260 | +0.320 |
| ~1242 | 0.800 / 0.900 / 0.920 | 0.540 / 0.660 / 0.840 | +0.120 | +0.300 |

Exact McNemar at 16k, quota vs snapkv: ~207 p=0.0625 (ns), ~414 p=0.0391,
~828 p=0.0004, ~1242 p=0.0003. Quota vs multipliers: ~828 p=0.0074,
~1242 p=0.0225; the two smallest caches are not significant.

### CLAIM 1 (holds). The ordering survives at 16k.

At the two larger caches quotas beat SnapKV by +0.320 and +0.300 with
p=4e-04 and p=3e-04. Using FINDING 13's own correction family -- 4 budgets x 3
contrasts = 12 tests, Bonferroni threshold 0.0042 -- these two are the ONLY
long-context cells that survive.

What does NOT survive, stated because an earlier chat message of mine claimed
"the ordering is intact at long context":
* quota vs multipliers at 16k is p=0.0074 and p=0.0225. Both fail 0.0042, and
  p=0.0225 fails even a 4-test Bonferroni of 0.0125.
* multipliers vs SnapKV at 16k, run afterwards to close exactly this gap, is
  NOT significant at any matched cache: ~207 p=1.0000 (no discordant pairs),
  ~414 p=0.2891, ~828 p=0.1797, ~1242 p=0.0703. The multiplier arm's apparent
  lead over SnapKV in the table above (+0.000, +0.080, +0.100, +0.120) is
  within noise at n=50. This was the missing third contrast of the 12-test
  family and it completes it: of all 12 cells, exactly TWO survive 0.0042, and
  both are quota-vs-SnapKV.
So the supported statement is narrower: quotas beat SnapKV at 16k at caches of
~828 and ~1242 tokens. The full three-way ordering at long context is not
established, and the multiplier arm is not separable from SnapKV at 16k at all. The role-conditional result is not a short-context artefact, but
that is the whole of what these data show.

### CLAIM 2 (DOES NOT HOLD -- stated because it was our prior, and the
### antecedent work's). Context length does not demonstrably change the gain.

The means tempt the opposite reading (+0.120 -> +0.300 at ~1242 tokens), and
amplification is what I told the user in chat on first seeing this table,
before any test was run. That was reading means without testing them. (This
note itself was written once, after the test; the retracted claim lives in the
conversation, not in an earlier revision of this file.) "The gain grows with context" is a difference of
differences, which NEITHER within-context McNemar test addresses. Tested directly.

FIRST TEST, SUPERSEDED. I first treated the 4k and 16k prompts as independent
and used variance `(b+c-(b-c)^2/n)/n^2`. That assumption is FALSE: checking
`gold_answer` by index shows 50/50 index-matched prompts share the same answer,
so 4k and 16k are the same needle in a longer haystack -- linked items. The
check was run, and the test switched, AFTER the first analysis; disclosed here
because the switch could otherwise look like shopping for a result. It was not:
the conclusion is unchanged, as the two tables show.

SECOND TEST, OF RECORD. Prompt-level paired DiD,
`d_i = (quota16 - snap16)_i - (quota4 - snap4)_i`, with a 20,000-draw sign-flip
permutation test. n=50 pairs per cell.

| cache | gain 4k | gain 16k | DiD | t | perm p | (superseded z-test p) |
|---|---|---|---|---|---|---|
| ~207  | +0.240 | +0.100 | -0.140 | -1.85 | 0.116 | 0.058 |
| ~414  | +0.320 | +0.140 | -0.180 | -1.70 | 0.133 | 0.071 |
| ~828  | +0.260 | +0.320 | +0.060 | +0.53 | 0.724 | 0.574 |
| ~1242 | +0.120 | +0.300 | +0.180 | +2.44 | 0.033 | 0.033 |

One cell of four reaches p<0.05 uncorrected; with four tests the Bonferroni
threshold is 0.0125 and it fails. Two cells trend the OTHER way.
Signs that disagree across adjacent cells with nothing surviving correction are
noise, not a trend. CONCLUSION: at n=50 we cannot detect any effect of context
length on the size of the advantage, in either direction. The paper must say
that, not hint at amplification.

This matters for the premise, with a caveat on which table applies. Review 2's
risk 1 was that the 4k/16k gap might explain our disagreement with the
antecedent work. That explanation is NOT SUPPORTED -- not "ruled out", which is
stronger than one seed can carry. Note also that Mandal used FRACTIONAL budgets
at 16k, so the protocol-matched comparison against them is the fixed-fraction
table, not the matched-cache table; the fixed-fraction
table is invalid for the length claim but correct for this one. Tested on that
table (quota vs SnapKV, exact McNemar, n=50):

| budget | quota | snapkv | b/c | p |
|---|---|---|---|---|
| 0.05 | 0.740 | 0.420 | 18/2 | 0.0004 |
| 0.10 | 0.840 | 0.640 | 11/1 | 0.0063 |
| 0.20 | 0.960 | 0.880 | 4/0  | 0.1250 |
| 0.30 | 0.960 | 0.940 | 2/1  | 1.0000 |

Under the same 12-test 0.0042 threshold only B=0.05 survives; B=0.10 does not.
The two large budgets sit at the full arm's 0.980 ceiling, so they cannot
separate arms and are not negative evidence. The protocol-matched disagreement
with the antecedent work therefore rests on the single cell B=0.05, where it is
large and consistent (+0.320, 18 prompts to 2).
The budget-share mechanism of FINDING 13 remains the explanation the evidence
supports.

### What would be needed to claim amplification

Seeds 777 and 999 at 16k matched (~45 min of L4). n=150/cell would roughly
halve the DiD standard errors; at the observed +0.180 that is the difference
between p=0.033 and a result that survives correction. Until then CLAIM 2
stays negative. Single-seed is exactly what Mandal's own Table 4 withdrew as
"a lucky draw, not a property", and the same discipline applies to us.

---

## FINDING 15 -- EAGER ATTENTION DEGRADES ACCURACY. Every banked Qwen row is affected.

Date 2026-12-07. Found while checking why the item-4 SDPA anchor disagreed with
the banked study. It is not an item-4 problem; it reaches the whole Qwen result.

### The observation

The `full` arm evicts NOTHING. It is the uncompressed baseline. On 50 prompts
that are provably the SAME DOCUMENTS -- 50/50 identical `gold_answer` and 50/50
identical `full_kv_bytes`, which is a token count -- the full-cache score is:

| run | backend | score mode | full-cache em |
|---|---|---|---|
| `r2_qwen7b_main.jsonl` (banked) | eager | full | **0.680** |
| `anchor_sdpa_4k.jsonl` | sdpa | window | **0.960** |

Everything else in `run` metadata is identical: bfloat16, NVIDIA L4,
transformers 4.46.3, torch 2.14.1+cu130, sliding window not disabled, same
profile `kaggle_qwen7b`, same seed, same `target_tokens` 4096.

Per-prompt the disagreement is COMPLETELY ONE-SIDED: 14 prompts where SDPA is
correct and eager is wrong, 0 the other way. A tie-break or a noise effect
would split roughly evenly; 14-0 does not.

### The failure mode is digit corruption in verbatim copying

    gold  yankee-8560-juliet   eager  yankee-8565-juliet    (one digit wrong)
    gold  lima-2401-quebec     eager  lima-241-quebec       (a digit dropped)
    gold  victor-9403-victor   eager  95068                 (unrelated)
    gold  zulu-1088-oscar      eager  val_cf41dc            (unrelated)

MECHANISM, HYPOTHESIS NOT MEASURED: eager computes softmax in float32, casts
the probabilities back to bf16, then does `probs @ V` in bf16. SDPA's fused
kernel keeps the online-softmax accumulation in fp32 throughout. Copying a
digit span verbatim is precisely the behaviour that loses first when the
value-mixing loses precision. This explains the direction and the failure mode
but has NOT been isolated; doing so needs an eager run with the probs@V matmul
forced to fp32. Until then the mechanism is a conjecture and the 14-0 result
is the fact.

### What this does and does not invalidate

DOES NOT invalidate the arm contrasts. Every arm inside one results file shares
one backend, so quota-vs-SnapKV and quota-vs-multipliers are measured against
the same degraded reference. FINDING 13's pooled n=600 comparisons, the sign
tests and the arm ordering all stand.

DOES invalidate the absolute levels. The paper reports a Qwen full-cache em of
0.660. On this evidence the model's actual full-cache accuracy is ~0.96, and
0.660 is an artefact of the measurement backend. Every Qwen em in the paper is
depressed by an unknown amount, and the headroom between the compressed arms
and the baseline is therefore misstated.

PHI-3 IS CLEAN. MEASURED 2026-12-07, T4, float16, 1800 tokens, n=50, full arm
only via `score_mode=none` (no scores computed, so neither backend is forced
by the measurement itself). Documents identical, 50/50 `gold_answer` and 50/50
`full_kv_bytes`:

| run | em | disagreements vs eager |
|---|---|---|
| eager, score_mode none | 0.840 | -- |
| sdpa, score_mode none | 0.840 | **0 of 50** |
| eager, score_mode full (AttentionRecorder) | 0.840 | 0 of 50 |

Not "a small difference": every prompt agrees. Two things follow.

First, THE PHI-3 HEADLINE STUDY IS UNAFFECTED. The paper's main result does not
need re-measuring or re-qualifying. Only the Qwen cross-model section carries
the depressed baseline.

Second, `output_attentions` costs NOTHING. The recorder arm matches the
no-scoring arm exactly, so the recorder is not the cause on either model, and
the Qwen gap is eager-vs-SDPA numerics alone.

WHY THE TWO MODELS DIFFER IS NOT ISOLATED. Four things change at once:

| | Phi-3 (clean) | Qwen (0.680 vs 0.960) |
|---|---|---|
| dtype | float16, 10 mantissa bits | bfloat16, 7 |
| context | 1800 | 4096 |
| attention | 32/32, no GQA | 28/4, GQA n_rep=7 |
| size | 3.8B | 7B |

The precision conjecture PREDICTS the fp16 model shows the smaller gap, and it
shows none, so the conjecture survives this test. But so would "the gap needs
longer context" and "the gap needs GQA". Cheapest discriminator: run Qwen's
`backend_full` at 1800 AND 4096 under both backends -- if the gap vanishes at
1800, it is length, not dtype. ~16 min on an L4. Not required for the paper,
which needs the caveat rather than the cause, but it is the honest next step
before any mechanism is asserted in print.

Phi-3 at contexts beyond 1800 is still untested; the check covers the profile
length the main grid uses.

### Why this is a result and not only a bug

Attention-score eviction methods -- H2O, SnapKV, VATP and ours -- need the
attention matrix to rank tokens, and reading it forces eager. So the backend
that these methods require in order to be MEASURED is itself the one that
costs accuracy. A paper in this family that reports a full-cache baseline from
an eager run is comparing its compressed arms against a depressed reference.
Our window-only scoring path is what makes the comparison possible at all: it
produces `attn_window` without the matrix, so the eviction policy can run under
SDPA. That is a stronger argument for the window path than the memory argument
item 4 was originally about.

### Required before the paper goes out

1. Re-measure the Qwen headline under SDPA + window scoring so the reported
   baseline is not an artefact. The three window arms transfer directly; h2o,
   vatp and rc CANNOT (they need `attn_colsum`) and stay eager-only, which must
   be disclosed.
2. Test whether Phi-3 shows the same gap. One full-arm run, both backends.
3. State the eager caveat explicitly wherever an absolute em is quoted.

---

## FINDING 16 -- INT4 on a clean backend. The quota gain survives; multipliers still do not separate.

Date 2026-12-08. Qwen2.5-7B-Instruct, L4, bf16, 4096 tokens, oracle roles,
seed 1234, n=50/cell (25 json + 25 xml), budgets 0.05 / 0.10, fp and INT4.
File on Drive: `int4_sdpa_4k.jsonl`, 700 rows. Provenance CHECKED, not assumed:
all 700 rows carry `attn_backend=sdpa`, `score_mode=window`,
`window_scorer=window-v2`, `dtype=bfloat16` -- one `Counter` over the file, no
mixed-backend rows.

### Why this run existed

Every banked Qwen INT4 row was prefilled under EAGER, and FINDING 15 showed
eager depresses Qwen accuracy by ~0.28 em on an uncompressed cache. Arm
CONTRASTS are INTERNALLY VALID across backends -- both arms in one file share a
backend, and FINDING 14's job-2 gate showed the kept sets are identical
(Jaccard 1.0000) -- so the INT4 claim was never in danger; the absolute INT4
levels were. NOTE the limit of that argument, which an earlier version of this
note overstated as "backend-invariant": internal validity says the comparison
is fair within a file, NOT that the gain has the same MAGNITUDE under both
backends. The latter is a separate empirical question, testable by matching
`sample_id` between the banked eager rows and this file. PENDING. This re-measures
the low-budget INT4 cells on the clean backend.

### Two checks that came free

DETERMINISM. The fp cells here repeat the `anchor_sdpa_4k.jsonl` configuration
exactly. Independent process, different day, and the em values are identical:
snapkv/mult/quota = 0.020 / 0.040 / 0.260 at B=0.05 and 0.320 / 0.400 / 0.640 at
B=0.10, matching FINDING 14's matched-cache rows ~207 and ~414 to three decimals.
The pipeline is reproducible given the seed; this had not previously been shown.

KEPT-SET INVARIANCE UNDER QUANTIZATION. `needle_ret` is IDENTICAL between fp and
INT4 in all six arm/budget cells (0.241, 0.394, 0.284, 0.461, 0.383, 0.595).
Quantization changes how surviving entries are STORED, never which survive, so
retention must be invariant -- and it measures as exactly invariant. This is the
design claim of the method verified as an identity rather than argued.

### Results (em, n=50)

| budget | quant | snapkv | multipliers | quotas | compression |
|---|---|---|---|---|---|
| 0.05 | fp   | 0.020 | 0.040 | 0.260 | 19.95x |
| 0.05 | int4 | 0.040 | 0.080 | 0.280 | 35.84x |
| 0.10 | fp   | 0.320 | 0.400 | 0.640 |  9.99x |
| 0.10 | int4 | 0.340 | 0.400 | 0.600 | 24.88x |

Full cache: 0.960 fp, 0.920 int4. INT4 costs at most 2 prompts in 50 in any
cell and is positive in four of seven, i.e. indistinguishable from free, while
nearly doubling compression at B=0.05.

### Tests (exact McNemar on discordant pairs)

| contrast | quant | budget | A | B | b/c | p |
|---|---|---|---|---|---|---|
| quota vs snapkv | int4 | 0.05 | 0.280 | 0.040 | 12/0 | 0.0005 |
| quota vs snapkv | int4 | 0.10 | 0.600 | 0.340 | 14/1 | 0.0010 |
| quota vs snapkv | fp   | 0.05 | 0.260 | 0.020 | 12/0 | 0.0005 |
| quota vs snapkv | fp   | 0.10 | 0.640 | 0.320 | 19/3 | 0.0009 |
| mult  vs snapkv | int4 | 0.05 | 0.080 | 0.040 |  2/0 | 0.5000 |
| mult  vs snapkv | int4 | 0.10 | 0.400 | 0.340 |  4/1 | 0.3750 |

Correction family for this run: 2 budgets x 3 contrasts x 2 precisions = 12
tests, Bonferroni 0.0042. All four quota-vs-SnapKV cells clear it. Neither
multiplier cell comes close.

### What this establishes

1. The quota advantage over SnapKV holds under INT4 KV storage on a clean
   backend, at both low budgets, with the same effect size as fp. The INT4
   claim no longer rests on eager rows at these budgets.
2. Multipliers are NOT DETECTABLE above SnapKV at n=50, here under INT4 at 4k
   and in FINDING 14 at 16k. CORRECTION, 2026-12-08: an earlier version of this
   note called these "two independent settings" that "now agree", and concluded
   the paper should demote the multiplier arm. Both halves were wrong.
   * NOT INDEPENDENT. FINDING 14 established that the 4k and 16k prompts are
     LINKED -- 50/50 share the same `gold_answer`, the same needle in a longer
     haystack, same seed 1234. The fp and INT4 rows here are likewise the same
     50 prompts. These are one prompt set measured in three conditions, not
     independent replications.
   * UNDERPOWERED. The discordant counts are 2/0 and 4/1. Counts that small
     cannot distinguish "no effect" from "a small effect"; absence of
     significance at n=50 is not evidence of absence.
   RESOLVED, same day, from evidence already in the repository. The powered
   test was already run and is already in the paper: `paper/tab_seeds.tex`
   reports Qwen at n=600 per cell, where MULTIPLIERS BEAT SNAPKV AT EVERY
   BUDGET AND BOTH PRECISIONS -- fp16 0.087/0.273/0.480/0.575 against SnapKV's
   0.043/0.190/0.410/0.503, INT4 similarly, all cells clearing Bonferroni
   0.0021. `results.tex` already draws the correct lesson from it: "we read
   this as a power difference as much as a model difference: n=600 resolves an
   effect that n=50 could not."
   So the multiplier effect EXISTS and my n=50 nulls are simply underpowered,
   exactly as that sentence predicts. The demotion I proposed would have
   contradicted the project's own powered result. The paper's existing wording
   stands unchanged; this run adds one n=50 data point consistent with it and
   nothing more.
   Independently re-confirmed 2026-12-08 by pooling the banked files directly
   (n=650 fp, n=600 int4): multipliers over SnapKV is 31-5, 61-10, 66-18 and
   71-24 at B=0.05/0.10/0.20/0.30, every p < 1e-4, plus 11-2 at B=0.50
   (p=0.0225, n=150).
   Lesson recorded: before concluding anything from a null, check whether a
   powered version of the same test is already banked.
3. NOTHING NEW ABOUT EAGER. An earlier version of this note claimed the
   full-cache 0.960 here "corroborates FINDING 15 independently" as "a second
   observation at a different budget grid". That was empty. The `full` arm
   evicts nothing, so it does not depend on the budget at all, and the
   determinism check above shows this run REPEATS the anchor measurement rather
   than adding one -- set against the same banked 0.680. FINDING 15 still rests
   on its original evidence.

### Scope limits to state in the paper

* INT4 under SDPA covers budgets 0.05 and 0.10 ONLY. Budgets 0.20 and 0.30
  remain eager-only, so their absolute INT4 levels keep the FINDING 15 caveat.
  The contrasts there are unaffected.
* Multipliers vs SnapKV was tested here under INT4 but NOT under fp at these
  budgets. The fp means (0.040 vs 0.020, 0.400 vs 0.320) are close enough that
  a null is likely, but it is untested and must not be reported as tested. The
  rows are banked in `int4_sdpa_4k.jsonl` and the test is free to run.
* Single seed (1234), as everywhere else in this project.


---

## FINDING 17 -- RESOLVED. The eager deficit reaches `tab_seeds`, but only its LEVELS.

Date 2026-12-08. Raised while integrating FINDING 15 into the paper, not by a
new experiment. Recorded as OPEN because one check decides how severe it is.

### The collision

| source | backend | n | full-cache em |
|---|---|---|---|
| `tab_seeds.tex` (paper's main Qwen table) | eager | 600 (3 seeds) | **0.655** |
| `r2_qwen7b_main.jsonl` seed-1234 subset | eager | 50 | **0.680** |
| `anchor_sdpa_4k.jsonl` / `int4_sdpa_4k.jsonl` | sdpa | 50 | **0.960** |

The `full` arm evicts nothing, so all three measure the same quantity: how
often the model answers with its cache intact. The ~0.28 gap is FINDING 15,
and it therefore applies to EVERY absolute number in `tab_seeds` -- the
paper's cross-model replication table, 15,600 evaluations.

### What is and is not in question

NOT IN QUESTION: the CONTRASTS in `tab_seeds`. Both arms of every comparison
share one backend and one file, and the job-2 parity gate showed eager and SDPA
select identical kept sets (Jaccard 1.0000, 120/120). The quota-over-SnapKV
separation stands.

IN QUESTION: (a) every absolute em level in `tab_seeds`, which is depressed by
a backend artefact and must carry a label; (b) whether the EFFECT SIZE is also
distorted. (b) is the one that matters for the paper's claims, and it is not
settled by internal validity -- a shared backend makes a comparison fair, it
does not make the measured gap backend-independent. If eager depresses the
full cache by 0.28 it may compress or expand the spread between compressed
arms too.

### The deciding check (free, data already banked)

Match `sample_id` between the banked eager rows (seed 1234, 4096, fp,
B=0.05/0.10) and `int4_sdpa_4k.jsonl`'s fp rows, then compare the per-prompt
gain quota-minus-SnapKV under each backend with a sign-flip permutation test.
Both files hold the same 50 prompts at the same seed, so the pairing is exact.

* If the gain is the same magnitude: `tab_seeds` keeps its effect sizes and
  needs only a backend label on its absolute levels.
* If the gain differs: effect sizes are backend-dependent, which is a finding
  in its own right and a caveat on the paper's central quantitative claims.

### RESULT (2026-12-08). Levels are depressed; effect sizes are not detectably distorted.

Paired on the 50 prompts the two backends share at seed 1234 / 4096 / fp, by
`sample_id`, with a 20,000-draw sign-flip permutation test on the per-prompt
quota-minus-SnapKV gain.

| budget | gain eager | gain sdpa | diff | perm p |
|---|---|---|---|---|
| 0.05 | +0.100 | +0.240 | +0.140 | 0.0652 |
| 0.10 | +0.220 | +0.320 | +0.100 | 0.4313 |

Full-cache em on these prompts: 0.660 eager (n=200), 0.960 sdpa (n=50). The
eager figure matches `tab_seeds`' pooled 0.655, so the banked table is
internally consistent and the deficit is ~0.30.

CONCLUSION, at the strength the data support:
* ABSOLUTE LEVELS in `tab_seeds` are depressed by a backend artefact and must
  carry an explicit eager label.
* EFFECT SIZES are NOT detectably distorted. Neither cell approaches
  significance (0.0652, 0.4313; two tests, Bonferroni 0.025).
* The DIRECTION is favourable and worth stating plainly: both point estimates
  are LARGER under SDPA, so to the extent eager distorts the gain at all it
  UNDERSTATES it. `tab_seeds`' effect sizes are conservative, not inflated.
  A reviewer's natural worry -- that the headline advantage is a backend
  artefact -- is contradicted by the SIGN of the discrepancy, which is a
  stronger reply than a null would have been.
* POWER. n=50, two cells. "Not detected" is not "absent", and unlike
  FINDING 14's DiD (where signs disagreed across cells) both signs agree here,
  so a real modest difference is entirely compatible with these data. This
  bounds the worry; it does not eliminate it.

WORDING RULE for the paper, now settled: absolute Qwen numbers get an eager
label and the FINDING 15 caveat; contrasts are described as internally valid,
with effect sizes not detectably backend-dependent and conservative in
direction. The bare phrase "backend-invariant" stays banned -- it claims an
invariance n=50 cannot establish.

### Incidental checks that passed

* 0 value conflicts across 4,900 overlapping banked cells: where the banked
  Qwen files overlap, they agree exactly.
* The banked Qwen rows carry NO `attn_backend` field at all (None on all
  22,800) because they predate the provenance plumbing added for item 4. Their
  backend must be INFERRED -- `score_mode=full` requires eager -- not read off
  the row. Any future analysis that FILTERS on `attn_backend` silently drops
  every banked row, which is exactly the bug that produced "0 matched pairs"
  on the first attempt here.

## FINDING 18 — compression's throughput effect changes sign with context length and GPU

Review item 7 asks for computational overhead: prefill latency, probe latency,
quota-allocation time, quantization time, decoding tokens/sec and peak GPU
memory. All but peak memory are already recorded on every result row
(`prefill_seconds`, `compress_seconds`, `decode_seconds`,
`decode_tokens_per_second`), so this is an analysis, not a run. Peak memory is
not on the rows and remains open.

`paper/tab_seeds.tex` forbids pooling telemetry across GPUs: seed 1234 ran on
an L4 and seeds 777/999 on an A100. Obeying that is what produced the finding.

**Prefill is arm-invariant.** Within a run every arm records the same prefill
to three decimals (Qwen L4 4096: 3.728 s for full, SnapKV, multipliers and
quotas alike), because compression happens after the prefill. The allocator
therefore adds nothing to prefill by construction, and the measurement
confirms it rather than assuming it.

**Quota allocation costs 17-20 ms once per prompt.** Median
`compress_seconds`, fp cells:

| run | GPU | floor (full arm) | SnapKV | quotas | quota premium |
|---|---|---|---|---|---|
| Phi-3 1800 | T4 | 17.9 ms | 36.0 ms | 56.3 ms | +20.3 ms |
| Qwen-7B 4096 | L4 | 7.8 ms | 26.4 ms | 43.3 ms | +16.9 ms |
| Qwen-7B 4096 | A100 | 8.4 ms | 23.3 ms | 42.8 ms | +19.5 ms |

The floor is the full arm, which evicts nothing, so it measures bookkeeping
only. SnapKV's scoring and top-k costs 15-19 ms above that floor, and the role
quotas cost a further 17-20 ms. The premium is stable across three GPUs, which
is what a small fixed-cost sort-and-apportion step should look like.

**Probe latency is below measurement noise.** On 200 pairs matched on
(sample_id, arm, budget, precision), predicted labels against oracle labels
move prefill by a median of +7 ms and a mean of -0.3 ms, and compression by
+0.9 ms median. The two statistics disagree in sign, so the honest reading is
that a 9,219-parameter linear layer applied to one hidden state per token
costs less than the run-to-run spread of the prefill timer. We report it as
bounded, not as measured.

**Decode throughput: the sign flips.** Median per-prompt ratio of compressed
to full-cache `decode_tokens_per_second`, quota arm, paired on sample_id:

| run | GPU | B=0.05 | B=0.10 | B=0.20 | B=0.30 |
|---|---|---|---|---|---|
| Phi-3 1800 | T4 | -3.7% | -3.8% | -3.1% | -6.3% |
| Qwen-7B 4096 | A100 | -1.8% | -2.4% | -2.7% | -2.7% |
| Qwen-7B 4096 | L4 | --- | --- | +19.0% | +17.5% |
| Qwen-7B 16384 | L4 SDPA | +97.4% | +92.6% | +79.2% | +61.6% |

n = 200 per cell for the 4096 runs, 50 for Phi-3 and for 16k.

Compression only pays when the KV cache is the decode bottleneck. At 1,800
tokens on a T4 and at 4,096 on an A100 it is not, and the eviction bookkeeping
makes decoding 2-6% *slower*. On an L4 at 4,096 the cache begins to bind and
throughput rises 18%. At 16,384 on the same L4 it nearly doubles, and the gain
is largest at the smallest budget, which is the ordering the mechanism
predicts.

**Why this matters beyond item 7.** A single pooled number would have been
wrong in both directions. Had we pooled we would have reported something near
+19% as a flat property of the method; the honest result is that the
throughput benefit is a property of the deployment regime, is absent in the
regime our own headline Phi-3 experiments ran in, and becomes large only at
long context on a bandwidth-limited accelerator. We report the sign change,
including the cells where our own method is slower.

**Correction to a drafted sentence.** `paper/results.tex` said SDPA window
scoring runs the same prompts "at 1.6 s against eager's 4 s". Measured on the
same L4 at the same 4,096 tokens, the medians are 1.270 s (SDPA, window) and
3.728 s (eager), a 2.94x reduction. The drafted figures were recalled, not
read; they are replaced with the measured ones. Separately, the banked
4096-token Qwen rows that carry no `gpu` field have a prefill median of
3.734 s against the L4-labelled rows' 3.728 s, which is consistent with those
rows also being L4 and is weak evidence for treating them as such.

### FINDING 18, corrections and completion

Four claims above were checked properly and three of them were wrong or
unsupported. The sign-change result survives; the supporting reasoning did
not. Also: item 7's peak memory is **not** open. The row schema already
carries `probe_seconds`, `prefill_peak_memory_mb` and `peak_memory_mb`
(src/eval/needle.py:974-978, under a comment naming item 7), and every
Review-2 run records them. The earlier claim that peak memory "is not on the
rows" was read off the older headline file only.

**Correction 1 — probe latency is measured, not bounded.** The matched
probe-versus-oracle delta above was computed from
`results/ablation_Phi-3-mini-4k-instruct.jsonl`, which predates
`probe_seconds`. That delta measures prefill noise and says nothing about the
probe. Measured directly instead: median 5.36 ms on `r2_id_phi3.jsonl`
(n=1400, L4), 5.30 ms on `r2_probe_wide.jsonl` (n=2000), 5.29 ms on
`r2_probe_keyquota.jsonl` (n=1400). That is 0.6% of the prefill it rides on,
and the agreement to two decimals across three runs is what a fixed-cost
linear layer should look like.

**Correction 2 — prefill is not independently arm-invariant.** On the Qwen
runs `prefill_seconds` is byte-identical across all arms for all 200 prompts
(max spread 0.0000 s): it is measured once per prompt and copied to each arm's
row. So it cannot show a compression cost by construction, and the earlier
sentence claiming the measurement "confirms it rather than assuming it" was
false. The Phi-3 file differs, with only 90 of 140 prompts identical and a
spread up to 0.518 s, because prefill there is re-run per precision group;
that spread is prefill noise, not an arm effect. The defensible claim is the
structural one: compression runs after the prefill, so it cannot enter it.

**Correction 3 — the throughput sign change is not an output-length
artefact.** Compressed arms emit a median of 10 generated tokens against the
full arm's 11, so the tok/s ratio could have been a length artefact. Restricted
to pairs that generated *exactly* the same number of tokens, the pattern is
unchanged: Qwen L4 4096 +18.1% (354 pairs), Qwen L4 16k +79.4% (173 pairs),
Phi-3 T4 1800 -3.9% (146 pairs). Seconds-per-token ratios agree in sign and
magnitude (0.847, 0.557, 1.040). The finding stands.

**Correction 4 — context length is now isolated from backend.** The table
above compared an eager 4,096 run against an SDPA 16k run, so backend and
context moved together. `anchor_sdpa_4k.jsonl` is L4 + SDPA + 4,096 and has a
full arm, which fixes it:

| L4, SDPA | B=0.05 | B=0.10 | B=0.20 | B=0.30 |
|---|---|---|---|---|
| 4,096 tokens | +19.4% | +18.4% | +16.8% | +15.4% |
| 16,384 tokens | +97.4% | +92.6% | +79.2% | +61.6% |

n=50 per cell. Backend held fixed, the rise with context survives. And the
eager L4 4,096 cells (+19.0%, +17.5%) sit on top of the SDPA ones (+16.8%,
+15.4%), so the backend barely affects decode throughput even though it
strongly affects prefill.

**New: quantization time, matched on (sample_id, arm, budget, role source).**
INT4 adds a median +60.4 ms to the compression step on Qwen L4 (26.5 ms to
86.4 ms, 350 pairs) and +78.3 ms on Phi-3 T4 (39.0 ms to 124.6 ms, 400
pairs); INT2 adds +81.9 ms. Quantization is therefore the *dominant* cost of
the compression step, two to three times the eviction and allocation it
follows. Reported because item 7 asks for it, and it is the one overhead
component where our method's cheapest configuration is not the fastest.

**New: peak memory.** Median MB, fp cells:

| run | prefill peak | decode peak, full | decode peak, compressed | saved |
|---|---|---|---|---|
| Qwen-7B 4,096, L4 | 15376 | 15318 | 14883 | 435 MB (2.8%) |
| Qwen-7B 16,384, L4 | 17721 | 17512 | 15790 | 1721 MB (9.8%) |

`prefill_peak_memory_mb` is identical across every arm in both runs, which is
the quantitative form of the limitation the conclusion already states in
words: the method saves memory during decoding and spends none of it back,
but it does not lower the prefill high-water mark, and that mark is what
decides whether the model fits at all. The decode peak is identical across
SnapKV, multipliers and quotas (14883.3 MB at 4,096), as the matched-cache
design requires.

**New: the eager memory cost, quantified.** On the same 50 Phi-3 prompts at
1,800 tokens, eager prefill peaks at 9566.8 MB against SDPA's 8853.4 MB, so
eager costs 713 MB, or 8.1%, at a short context. The paper asserts that eager
"raises peak memory substantially" without a number; this is the number, and
at this context length "substantially" is an overstatement we should not keep.

### FINDING 18, memory corrections

Three further claims in the memory block above were wrong, and the first is a
repeat of Correction 2, which means the lesson had not actually been applied.

**Correction 5 — the prefill peak is copied, like the prefill time.**
`prefill_peak_memory_mb` is byte-identical across every arm for every prompt
in all three runs checked (spread 0.0 MB). Saying it "is identical across
every arm in both runs" as though that were a finding repeats exactly the
error corrected for `prefill_seconds`. The claim is structural: eviction
happens after the prompt is processed, so it cannot lower the prefill mark.

**Correction 6 — the peak saving is not the cache saving.** The KV cache at
4,096 tokens is 237 MB in total (`full_kv_bytes`), and at a 5% budget the
retained entries are 12 MB, so the cache shrinks by 225 MB. The measured
decode peak falls by 488 MB, which is more than twice as much, and the cache
cannot save more than it contains. The ratio is 2.164, 2.164, 2.164, 2.043
across the four budgets at 4,096 and 2.156, 2.147, 2.159, 2.159 at 16,384:
near-constant, so it is systematic rather than noise. The earlier text
reported 435 MB and 1,721 MB as memory "saved by compression", which
attributed to the cache an effect the cache cannot produce.

The table now reports the cache saving, which is exact by construction, and
the peak difference as a separate measured column. The regularity of the
ratio is consistent with decode-time working buffers that scale with cache
length being freed alongside the cache, which would roughly double the
apparent effect, but the allocator was not instrumented and the paper does
not claim it.

**Correction 7 — the eager memory premium is confounded on Qwen.** The Phi-3
pair is clean: the same 50 prompts, the same T4, `score_mode=none` in both
runs, so its +713 MB is the backend alone. The Qwen pair compared 200 eager
prompts against 50 SDPA ones, and the eager run also scored from the full
attention matrix while the SDPA run scored from a window. Restricted to the
50 shared prompts the figure is +4,202.8 MB rather than +4,213, and it prices
eager attention together with full-matrix scoring. The claim that the cost
"grows with context, as a quadratic object should" was drawn from two points
differing in model, score mode and context, and has been withdrawn.
`scripts/report_cost.py` now prints a CONFOUNDED marker whenever a backend
pair differs in score mode, so this cannot be stated cleanly again by
accident.
