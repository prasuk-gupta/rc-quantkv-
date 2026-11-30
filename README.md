# RC-QuantKV

**Role-Conditional KV-Cache Compression for Schema-Dense LLM Inputs: Budget
Reservation versus Score Reweighting**

Retraining-free KV-cache compression for prompts that are mostly structure —
JSON, XML, YAML, HTML tables, API payloads — evaluated under INT4 and INT2
cache quantization.

This repository holds the complete artefact: the generator, the policy
implementations, the configs, the seeds, the raw results file, the test suite,
and one command that regenerates every table and figure in the paper.

**Paper:** [`paper/main.pdf`](paper/main.pdf) · **Reproduction guide:**
[`REPRODUCE.md`](REPRODUCE.md)

---

## The problem

Heavy-hitter eviction policies such as H2O and SnapKV rank cached tokens by
accumulated attention and keep the top-k. On schema-dense input that ranking
competes against itself: on an HTML table nearly half of all tokens are markup,
so a role-blind policy spends roughly half its budget on punctuation. Under an
aggressive budget it discards answers and keeps braces.

Two fixes are available, and they are not the same fix:

| | Mechanism | Effect |
|---|---|---|
| **Score reweighting** | `S'_j = w_role · S_j`, then global top-k | Changes the *ordering* |
| **Budget reservation** | Per-role quotas, apportioned, then top-k within each role | Changes the *arena* |

Separating these two is the paper's central experiment, because they are
routinely conflated and only one of them works.

## What the method does

1. A **linear probe** — 9,219 parameters on frozen layer-1 hidden states —
   labels every token DELIMITER, KEY or VALUE. The base model is never
   modified and never retrained.
2. A **role-conditional allocator** reserves cache budget per role by
   largest-remainder apportionment with proportional water-filling, on top of
   the usual protected set (the first 4 attention-sink positions plus a recent
   window).
3. Eviction then runs **within** each role's quota using an unmodified scoring
   function, so the comparison against the baseline holds the score, the
   protected set and the total retained token count all fixed.
4. The whole policy is evaluated **under INT4 and INT2 KV storage** (KIVI-style:
   per-channel keys, per-token values, fp16 residual window) to test whether the
   two compression axes compose.

## Findings

All from 3,630 evaluations on Phi-3-mini-4k-instruct. Intervals are 95%
confidence intervals on paired per-prompt differences.

**Role-conditional eviction beats role-blind eviction on schema-dense prompts.**
Reserving budget by role answers `+0.520 ± 0.151` more questions than SnapKV at
a 30% budget and `+0.380 ± 0.136` more at 20%.

**The operative mechanism is budget reservation, not score reweighting.** Under
an identical scoring function, identical protected sets and an identical
retained token count, quotas beat multipliers by `+0.440 ± 0.160` at a 30%
budget. Multipliers beat SnapKV by only `+0.080 ± 0.094` — an interval that
includes zero.

**The gain composes with 4-bit storage but not with 2-bit.** At a 20% budget
INT4 costs `-0.020 ± 0.068` in accuracy, indistinguishable from zero, for
`13.08×` total compression. INT2 costs `-0.220 ± 0.140` and is not a viable
axis on this task.

**The benefit scales with schema density and vanishes without it.** Across
eight serialisations the retention advantage over SnapKV correlates with
delimiter density at `r = 0.72` (`ρ = 0.76`, `n = 8`) and falls to `-0.022` on
CSV, the least structured format. The method stops helping exactly where its
own premise stops applying.

### Two negative results, reported as such

**The per-token attention bias that motivates this literature does not
replicate on our model — yet the method works.** The antecedent work reports a
key-over-value retention ratio of 1.65–1.94× under H2O; under H2O we measure
0.81–0.84, the opposite sign. We attribute our gain instead to budget share: a
role-blind policy spends budget in proportion to how many tokens compete.

**Role-exact mixed precision is Pareto dominated.** Quantizing only delimiters
lifts INT2 accuracy from 0.200 to 0.240 at a 20% budget but drops compression
from `18.28×` to `10.38×`, which plain INT4 beats on both axes at once. This
was our own proposal and it did not work.

## Experimental configuration

| | |
|---|---|
| Headline model | Phi-3-mini-4k-instruct, 3.8 B, fp16 |
| Pilot model | Qwen2.5-0.5B-Instruct (CPU; pipeline validation only) |
| Hardware | single NVIDIA T4 (16 GB), free Colab tier |
| Attention | eager — every scoring policy needs a materialised attention matrix |
| Prompt length | 1,800 tokens |
| Budgets | 5%, 10%, 20%, 30%, 50% |
| Precisions | fp16, INT4, INT2, INT4+delim, INT2+delim |
| Formats | 8, delimiter fraction 0.119 (CSV) to 0.480 (HTML table) |
| Role source | oracle labels from the generator, and the learned probe |
| Evaluations | 3,630 rows |
| Test suite | 552 tests |

Baselines implemented and run, not quoted: full cache, H2O, SnapKV, VATP,
StreamingLLM-style sink protection.

## Repository layout

```
src/
  cache/          eviction policies, quantizers, the role-conditional allocator
  models/         model loading and the attention hooks the policies need
  probe/          dataset generator, role labelling, probe training
  eval/           needle-in-schema evaluation harness
  utils/          device handling, metrics, logging
scripts/
  run_ablation.py          the sweep that produces the results file (needs a GPU)
  report_numbers.py        statistics -> figures/week4/numbers_phi3.json
  make_paper_tables.js     emits all 12 LaTeX tables
  plot_results.py          emits the result figures
  make_report_figures.py   emits the DFD and flowchart
  reproduce.py             runs all of the above; --check diffs against committed
  measure_attention_bias.py, validate_probe.py   the GPU diagnostics
configs/        model and policy configurations, including every arm
results/        the raw results file, 3,630 rows, one row per evaluation
figures/week4/  the intermediate JSON every table reads from
paper/          LaTeX source, generated tables, figures, compiled PDF
notebooks/      Colab notebooks for the GPU stages
tests/          552 tests
video/          source for a walkthrough video (Remotion)
```

## Reproducing the paper

Everything except the GPU stages runs on a laptop CPU.

```bash
uv venv && uv pip install -r requirements.txt
npm install                        # for the table generator

python scripts/reproduce.py        # regenerate every table and figure
python scripts/reproduce.py --check  # regenerate into a scratch copy and diff
```

`--check` currently reports **all 20 artefacts reproduce byte for byte**. It is
the command to run before any submission: a difference means the paper has
drifted from the results file. This is not hypothetical — it caught a figure
generated at a 20% budget sitting under a caption that quoted the 30% numbers.

[`REPRODUCE.md`](REPRODUCE.md) documents every stage, maps each of the 12 tables
to the file that generates it, and gives the GPU command for regenerating the
results file itself.

```bash
python -m pytest -q               # 552 tests
```

Three of those tests guard the paper's claims rather than the code: one decodes
through an evicted cache and checks the logits against a full cache with the
same columns masked; one asserts every arm at a given budget retains an
identical token count; one asserts quantization does not alter the retained
token set.

## Known limitations

Stated here as they are in the paper, not softened.

- **One model.** Every headline number comes from Phi-3-mini-4k-instruct, the
  largest ungated checkpoint that fits a 16 GB T4 with eager attention. Our own
  attention-bias finding is direct evidence that these effects are
  model-dependent, so generality is not established. Replication on
  Llama-3.1-8B-Instruct is the most direct next step and needs either two
  accelerators or 4-bit weights.
- **Memory saved is measured; memory spent is not.** Every policy here — ours
  and the baselines alike — needs the attention matrix as an explicit tensor,
  which a fused FlashAttention-style kernel never materialises. A deployed
  system would need those scores from a kernel that computes them alongside
  fused attention, and no such kernel is implemented or benchmarked here. This
  is an algorithmic study, not a deployment-ready system, and we report no
  latency or throughput numbers.
- **Synthetic data.** A controlled generator was necessary to get ground-truth
  role labels for every token and to vary delimiter density while holding
  content fixed. No result here has been shown on a public benchmark.
- **The probe is the binding constraint.** With predicted rather than oracle
  labels we can show a significant retention advantage over SnapKV but not a
  significant end-to-end accuracy advantage. The deployable result is
  inconclusive.
- **Two tables are transcribed, not generated.** `figures/week4/bias_phi3.json`
  and `probe_phi3.json` were transcribed from a Colab run whose artefacts did
  not survive the runtime; both carry `_provenance` and `_verified` fields
  saying so. `notebooks/RC_QuantKV_Bias_Rerun.ipynb` recomputes both and saves
  every artefact. Until it is run, Tables XII and XIII are not reproducible and
  this README does not claim they are.

## Citation

```
@misc{rcquantkv2026,
  title  = {Role-Conditional KV-Cache Compression for Schema-Dense LLM Inputs:
            Budget Reservation versus Score Reweighting},
  author = {Mahajan, Pranav and Gupta, Prasuk and Singh, Shaurya Pratap
            and Iqbal, Touseef},
  year   = {2026},
  note   = {B.Tech CSE capstone, UPES Dehradun}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
