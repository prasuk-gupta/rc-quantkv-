Subject: Re: Make these Changes Carefully before submitting it to me

Dear Sir,

Thank you for the detailed comments. I have worked through your list point by point. The paper on Overleaf is updated, and I am attaching two documents for your review.

Research paper (Overleaf): see note below.

Overleaf (read-only): paste the project's sharing link here before sending.
Get it from Overleaf: Share -> Copy sharing link. It carries an access
token, so it is deliberately NOT stored in this repository, which is
public. The bare /project/<id> URL returns "Restricted" to anyone who is
not an invited collaborator -- do not send that one.

Attached:

1. RC-QuantKV_turnitin.docx - a text-only version of the paper for the plagiarism and AI check. The images are stripped out so that it ingests quickly; all of the body text, every table and the algorithm are retained. It runs to about 27,452 words.

2. RC-QuantKV_status_vs_review2.docx - your twelve points, one per entry, each with what was done, the evidence it rests on, and the exact section and table in the paper where it now appears.

THE FOUR POINTS IN YOUR LAST REPLY

1 and 2, the deployable probe and the margin sweep.

These turned out to be one piece of work, so I ran them together. The protocol, the selection rule and the statement that the test might fail were all committed to the repository before any of the data existed. The margin-0 setting is bit-identical to the argmax used everywhere else in the paper, so nothing previously reported changes.

The deployable probe now carries the result end to end, on Qwen2.5-0.5B-Instruct. We swept four decision margins on a validation set, froze the best by a stated rule before looking at the test data, and ran it once on held-out data. At a 30% budget the role-aware allocator answers 0.310 of the questions against SnapKV's 0.090: a paired difference of +0.220, 95% CI [+0.121, +0.319], exact two-sided sign test p = 5.9e-5, with 26 wins, 4 losses and 70 ties over 100 pairs. The 20% budget agrees, 0.230 against 0.020, 21 wins and no losses. This is answer accuracy from predicted labels, not needle retention and not the oracle.

Three things I want to flag rather than bury. First, the margin sweep showed accuracy falls as the margin rises, so the plain argmax was already the best of the four points and no new machinery was added. Second, the probe that succeeds here is the weaker classifier: 2,691 parameters at 0.875 macro F1, against the Phi-3 probe's 9,219 parameters at 0.947, which still does not clear SnapKV when it replaces the oracle. That is informative rather than embarrassing, because it means classifier accuracy is not what decides whether the allocator survives the substitution, and it points at span-level value recall instead. Third, that Phi-3 negative stays in the paper unchanged. So the claim is that a learned probe carries the method on one of the two models we tried, not that it will always do so.

This is in Section IV-K and Table XIX.

3, a genuine prose control.

This is now Section IV-G, and it is the control the earlier draft admitted it was missing. Records are rendered as English sentences with no markup at all: 0.072 delimiter share on the evaluation model's tokenizer and, decisively, zero KEY tokens. Our configuration sets the KEY quota to zero, so on every other format part of its effect is suppressing a role that exists; on prose there is none to suppress. That is the one confound the structured controls could not remove. The same pipeline reproduces the published csv, sentence_kv and json densities to within 0.006 on the Phi-3 tokenizer, so the measurement is calibrated rather than asserted.

At budgets of 0.5 and 0.7, both chosen because SnapKV has real headroom there (0.120 and 0.310 against 0.400 for the full cache), the role-aware arm does not beat SnapKV: -0.030 and -0.020 on accuracy, -0.042 and -0.019 on needle retention, with every upper bound below the +0.05 non-superiority threshold. The small negative is the honest result rather than a clean null, and we can now show why rather than assert it: the allocator's ratio of delimiter to value retention is 2.35 at the 50% budget and 1.53 at 70%, where SnapKV sits at about 1.02. It is spending budget protecting punctuation nothing asks about, and the size of the penalty tracks the size of that distortion. That is the same budget-share accounting that produces the gain on structured data, running in reverse because the reserved role is the useless one here.

Two caveats. The accuracy test is underpowered at n=100 - roughly 465 documents per budget would be needed - which I recorded in the pre-registration before running it, so needle retention was pre-registered as the measure carrying the claim. I also added a rule that a budget only counts if SnapKV scores between 0.10 and 0.90, because against a floored baseline a non-superiority test passes for free and proves nothing. And a 7% delimiter share with no keys leaves little for any mechanism to predict, so this result is consistent with the budget-share account rather than a clean test separating it from an attention-bias account.

One gap I closed after first writing this up: the prose control runs at budgets 0.5 and 0.7, while our other Qwen-0.5B structured numbers are at 0.2 and 0.3, so comparing them would have confounded density with budget. I re-ran json and xml at the prose control's own budgets, seed and model, leaving density as the only variable. At a 50% budget structured data gains +0.281 in accuracy, CI [+0.123, +0.440], against -0.030 on prose; at 70% it is the same +0.281 against -0.020. The structured intervals exclude zero and do not overlap the prose ones. That contrast was not pre-registered and is labelled exploratory in the paper, and its two sides carry different n (32 structured documents against 100 prose), but it is what lets us say the effect is absent at low density rather than just absent at a budget we had not measured.

4, length and the extra benchmark.

The manuscript is shortened: six secondary analyses are now Supplementary Material, which takes the main text from 31 pages to 27 pages, with the supplement following the references. They stay inside the same compile, so every cross-reference still resolves and the numbering is correct throughout.

On the additional structured benchmark I decided against it, and I would rather tell you why than quietly leave it out. Our model floors at 0.000 on the public benchmark already in the paper, so a second one would need a pilot, a full run and a written section, and I could not do that honestly in the time available. I would rather add it properly than add it badly.

EARLIER ITEMS, FOR COMPLETENESS

- Random eviction is now a quantitative baseline, Section IV-C, Table VI.
- The quota sweep is in the supplement, Table XXI. Accuracy rises monotonically to the top of the range we swept, so the sweep locates no interior optimum; we report that rather than retune the headline numbers to the best cell.
- INT4 across all eight formats is in the supplement, Table XXII. INT4 is effectively free at a 20% budget, but at 30% the discordant pairs lean against it, which is the cost the abstract already reports.
- The low-density control is in Section IV-E, Table IX. The falsification is partial, not clean: a positive gain survives at a delimiter density of 0.150, and the paper says so.
- The Phi-3 attention-bias results are recovered from the archived per-format outputs with a sha256 per file, and the table is derived from those artefacts by the build script rather than transcribed. A separate larger-sample re-run at n=48 confirms the same non-replication.
- Computational overhead - prefill latency, probe latency, allocation time, quantization time, decoding throughput and peak memory - is in the supplement, Tables XXV, XXVI and XXVII.
- Public-benchmark validation is in Section IV-H, Table XII. We ran InfiniteBench Retrieve.KV on 200 examples, selected by uniform stride over all 500 rather than as a block, because the benchmark's needle depth turns out to be a deterministic sweep and the obvious "first 200" subsample would have tested only the front 40% of each document. That precaution mattered: retention correlates with depth at r = 0.45 for the scored arms while the random baseline is flat. The outcome is negative and I should be direct about it: on this benchmark the role-conditional quota does not help, costing 0.026 retention against SnapKV at both budgets and losing on 197 of 200 paired examples. That is what our own density claim predicts - Retrieve.KV's delimiter density is 0.060, below every other cell in the paper - and we recorded that prediction in writing before running anything. Both arms still beat random eviction, so the scoring transfers to data we did not author. The paper reports this as a confirmation of the dose-response claim rather than as a success, and says plainly that a public task at high delimiter density is still missing.
- Span-level probe evaluation is in Section IV-J, Table XVIII, covering VALUE-span recall, span-level F1, complete-answer-span recall and the decision-margin sweep you asked for, over 100 held-out documents. The three measures disagree about where the margin belongs, and that disagreement is the point: token-level recall is monotone and so can only say "higher", which is why this parameter had been set by eye; span F1 peaks at margin 1.5; and complete-answer-span recall reaches 1.000 only at margin 3.0, where span fidelity has collapsed because the probe secures the answer by labelling almost everything VALUE. We report the operating range rather than a single tuned number.

I would be grateful for your comments on anything that still needs tightening.

Thank you,
Prasuk Gupta
