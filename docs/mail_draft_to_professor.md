# Draft reply to the professor (Review 2 comments)

Reply **in his existing thread** ("Make these Changes Carefully before submitting it to me"),
so the comment list stays directly above the reply. Take his address from that thread.

Attachments:
- `build/RC-QuantKV_turnitin.docx`
- `docs/RC-QuantKV_status_vs_review2.docx`

---

Subject: Re: Make these Changes Carefully before submitting it to me

Dear Sir,

Thank you for the detailed comments. I have worked through your list point by
point. The paper on Overleaf is updated, and I am attaching two documents for
your review.

Research paper (Overleaf):
https://www.overleaf.com/project/6b03e912e66cf4e20d1ecb6d

Attached:

1. **RC-QuantKV_turnitin.docx** — a text-only version of the paper for the
   plagiarism and AI check. The images are stripped out so that it ingests
   quickly; all of the body text, every table and the algorithm are retained.
   It runs to about 22,800 words.

2. **RC-QuantKV_status_vs_review2.docx** — your twelve points, one per entry,
   each with what was done, the evidence it rests on, and the exact section
   and table in the paper where it now appears.

The main additions since the last version:

- **Random eviction** is now a quantitative baseline, in Section IV-C,
  Table VI.
- **The quota sweep** is in Section IV-G, Table X. Accuracy rises
  monotonically to the top of the range we swept, so the sweep locates no
  interior optimum; we have reported that rather than retune the headline
  numbers to the best cell.
- **INT4 across all eight formats** is in Section IV-I, Table XIII. INT4 is
  effectively free at a 20% budget, but at 30% the discordant pairs lean
  against it, which is the cost the abstract already reports.
- **The low-density control** is in Section IV-F, Table IX. The falsification
  is partial, not clean: a positive gain survives at a delimiter density of
  0.150, and the paper says so.
- **The Phi-3 attention-bias results** are recovered from the archived
  per-format outputs, with a sha256 per file, and the table is now derived
  from those artefacts by the build script rather than transcribed. A separate
  larger-sample re-run at n=48 confirms the same non-replication.
- **Computational overhead** — prefill latency, probe latency, allocation
  time, quantization time, decoding throughput and peak memory — is in
  Sections IV-M and IV-N.

<!-- REPLACE THIS PARAGRAPH ONCE THE RETRIEVE.KV RUN IS IN THE PAPER -->
On the public-benchmark validation, I did not want to report a number I could
not stand behind, so I have fixed every methodological choice in writing
before touching the data, rather than after. On InfiniteBench Retrieve.KV I
have measured the real file's format and found that its needle depth is a
deterministic sweep over the 500 examples, not random, so the obvious
"first 200 examples" subsample would have tested only the first 40% of each
document — a serious bias for an eviction paper. The sampling rule, the
role mapping and the pass/fail gate are all recorded. The run itself is
scheduled next and I will send you that result as soon as it is in the paper.
<!-- END REPLACE -->

I would be grateful for your comments on anything that still needs tightening.

Thank you,
Prasuk Gupta

---

## After the Retrieve.KV run lands, replace that paragraph with:

> **Public-benchmark validation** is in Section IV-?? , Table ??. The paper now
> reports InfiniteBench Retrieve.KV, subsampled to N key-value pairs from the
> official ~90k-token task, at n = 2xx examples selected by uniform stride over
> all 500 so that needle depth is covered evenly from 0.00 to 0.99. Depth is
> recorded per row. This also puts the sample size on public data well above
> the 200 you asked for.

and also fix, in the paper itself:
- `paper/related_work.tex:388` — "We did not run InfiniteBench, RULER or ..."
- `paper/conclusion.tex:195` — validating "would remove the synthetic-data ..."

then regenerate the status docx and the Turnitin docx, and re-sync Overleaf.
