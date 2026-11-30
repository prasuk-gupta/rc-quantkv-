# RC-QuantKV — conference paper

## Build it

Overleaf → **New Project → Upload Project** → select this folder (or the zip).
Then set:

- **Compiler:** pdfLaTeX
- **Main document:** `main.tex`

No other configuration is needed. The template is IEEEtran in `conference`
mode; swap `\documentclass` in `main.tex` if the department requires ACM or
Springer LNCS.

## What you must fill in before submission

Two things, both marked in red in the compiled PDF:

1. **The author block** in `main.tex` (names, institution, city/country,
   emails). Left blank deliberately.
2. **The repository URL** in the Reproducibility section of
   `sections/conclusion.tex`, if the work is released. Optional — the
   sentence reads correctly without it.

To hide every red marker at once for a clean read-through, change line 32 of
`main.tex` to:

```latex
\newcommand{\TODO}[1]{}
```

## Structure

| File | Contents | State |
|---|---|---|
| `main.tex` | preamble, title, author block, section includes | author block blank |
| `sections/abstract.tex` | ~200 words | written |
| `sections/introduction.tex` | problem, approach, novelty, 5 contributions, roadmap | written, 1,195 words |
| `sections/related_work.tex` | 7 subsections + comparison table | written, 3,732 words |
| `sections/methodology.tex` | dataset, overview, architecture, setup, outputs, evaluation | written, 3,547 words |
| `sections/results.tex` | 7 subsections incl. comparative analysis | written |
| `sections/conclusion.tex` | 6 findings, limitations, future work, reproducibility | written |
| `references.bib` | 44 entries, all verified | complete |
| `sections/tab_*.tex` | 12 data tables | **generated — do not edit** |

## The generated tables

Twelve files matching `sections/tab_*.tex` are produced by script from the
results, and **must not be hand-edited**. To regenerate:

```bash
# from the repository root, not from paper/
python scripts/report_numbers.py results/ablation_Phi-3-mini-4k-instruct.jsonl \
    --out figures/week4/numbers_phi3.json > figures/week4/numbers_phi3.txt
python scripts/make_retention_table.py results/ablation_Phi-3-mini-4k-instruct.jsonl
node scripts/make_paper_tables.js
```

The chain is: results JSONL → `numbers_phi3.json` → `tab_*.tex`. No number in
the paper is transcribed by hand, with the two exceptions below.

### The two transcribed tables

`tab_bias.tex` and `tab_probequality.tex` read from
`figures/week4/bias_phi3.json` and `figures/week4/probe_phi3.json`. Those two
JSON files hold values **transcribed from a Colab run whose per-format
artefacts did not survive the runtime**, and each carries a `_provenance` and
`_verified` field saying so. The paper discloses this in
Section IV-G and in the Reproducibility statement. The Qwen pilot figures in
the same tables *are* reproducible, from
`results/bias_analysis_qwen05b.json` and `results/validate_hard.json`.

To put these on the same footing as everything else, re-run
`scripts/measure_attention_bias.py` and `scripts/validate_probe.py` on Phi-3
and replace the two JSON files with real outputs.

## Reporting defects fixed in this revision

Three things were corrected at the source rather than patched in the prose,
so re-running the pipeline keeps them fixed:

1. **Paired comparisons at a 20% budget** silently widened to 140 prompts
   across 8 formats while every other column used 50. That made the gap look
   *smaller* than the headline table (+0.171 vs +0.380) and the two tables
   contradicted each other. `report_numbers.py` now restricts all paired
   comparisons to the `json`+`xml` core.
2. **The probe table** compared an oracle mean over 140 prompts against a
   probe mean over 50. It now reports the matched oracle value (0.420, not
   0.214) and a genuine paired difference (−0.320 ± 0.142).
3. **Quantization cost** was reported on answer-NLL only, which supported a
   claim of "no quality cost" at INT4 that accuracy does not bear out. Both
   metrics are now reported. INT4 is free at a 20% budget (−0.020 ± 0.068)
   but **not** at 30% (−0.080 ± 0.076), and the paper says so.

## Verification performed

No LaTeX toolchain is installed locally, so the paper has **not been
compiled**. It was validated structurally instead:

- 19 files resolve, no missing `\input`
- no environment mismatch, brace balance 0, inline math balanced in every file
- 61 labels, all unique; 37 `\ref`s, none dangling
- 44 `\cite` keys, 44 bib entries, **none undefined and none uncited**
  (IEEEtran silently omits uncited entries, which would have cut the
  reference count)
- all 5 referenced figures present in `figures/`
- `algorithm` float package added — the `algorithm` environment was used with
  only `algorithmic` loaded, which fails to build under IEEEtran

**Compile it once on Overleaf before submitting** and check the reference
list length and float placement.

## References

44 entries, every one checked against an authoritative source, each carrying
a `% verified:` note naming it (arXiv's own `/bibtex/{id}` endpoint, the ACL
Anthology, or the MLSys proceedings page). Nothing is guessed. Note that
several entries are dated a year later than their citation key suggests,
because arXiv reports the latest revision — PyramidKV, Ada-KV, KVQuant and
MiniKV are all 2025, and "Lost in the Middle" is 2023.

One entry was **dropped** rather than guessed: a mixed-precision-by-
importance citation could not be verified to exist, and the sentence now
cites Su et al. (2025) on outlier-token tracing instead.
