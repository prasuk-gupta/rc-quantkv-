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

- **Public-benchmark validation** is in Section IV-G, Table X. We ran
  InfiniteBench Retrieve.KV on 200 examples, selected by uniform stride over
  all 500 rather than as a block, because the benchmark's needle depth turns
  out to be a deterministic sweep and the obvious "first 200" subsample would
  have tested only the front 40% of each document. That precaution mattered:
  retention correlates with depth at r = 0.45 for the scored arms while the
  random baseline is flat, so a contiguous sample would have distorted the
  comparison itself.

  I should be direct about the outcome, because it is a negative one. On this
  benchmark the role-conditional quota does not help; it costs 0.026 retention
  against SnapKV at both budgets, losing on 197 of 200 paired examples. That
  is what our own density claim predicts: Retrieve.KV's delimiter density is
  0.060, below every other cell in the paper, and we recorded that prediction
  in writing before running anything, together with what a positive result
  would have meant against us. Both arms still beat random eviction, so the
  scoring transfers to data we did not author. The paper reports this as a
  confirmation of the dose-response claim rather than as a success, and says
  plainly that a public task at high delimiter density — which is where the
  claim is strongest — is still missing.

I would be grateful for your comments on anything that still needs tightening.

Thank you,
Prasuk Gupta

---

## Status of the twelve items as this draft stands

Done: 1, 2, 6, 7, 8, 9, 10, 12.  Partial: 3, 4, 5, 11.  Open: none.

The four partials are named honestly in the attached status document:
three older tables stay at n = 50 by deliberate choice (item 3), the 8K
context point was never run (item 4), the span-level probe metrics and the
margin sweep are still owed (item 5), and the prose control is a low-density
structured set rather than genuine zero-markup prose (item 11).
