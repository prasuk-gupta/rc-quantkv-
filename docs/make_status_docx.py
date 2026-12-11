"""Build the per-item status document for the professor's 12-point email.

Every status below was checked against the compiled paper, not against
docs/review2_tracking.md, whose top tables are stale.
"""
import io
import os
import re
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Inches, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "RC-QuantKV_status_vs_review2.docx")


def commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"



# ------------------------------------------------------------------ labels
# Section and table numbers are READ FROM paper/main.aux, never typed here.
# They shift whenever a subsection is inserted -- adding item 2's section moved
# six of them at once -- and a stale number in a status report sent to a
# reviewer is worse than no number at all.
_AUX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "paper", "main.aux")


def _labels():
    txt = io.open(_AUX, encoding="utf8", errors="replace").read()
    out = {}
    for m in re.finditer(r"newlabel\{([^}]*)\}\{\{([^}]*)\}", txt):
        v = m.group(2).replace(chr(92) + "mbox", "").replace("{", "").replace("}", "")
        out[m.group(1)] = v.replace(chr(92), "").strip()
    if "tab:retrievekv" not in out:
        raise SystemExit("main.aux has no tab:retrievekv -- rebuild the paper first")
    return out


def _loc(template, labels):
    """Fill {label} placeholders from main.aux, failing loudly on a typo.

    Supplementary sections resolve to a bare letter (A..F) because IEEEtran
    numbers appendices that way, so "Section {x}" would read "Section A" and
    send the reader to the wrong place. Those are rewritten to "Appendix A".
    """
    def sub(m):
        key = m.group(1)
        if key not in labels:
            raise SystemExit("no such label in main.aux: " + key)
        return labels[key]
    out = re.sub(r"\{([^}]+)\}", sub, template)
    out = re.sub(r"Sections? ([A-F])(?![-\w])", lambda m: "Appendix " + m.group(1), out)
    return out


# ------------------------------------------------------------------ content
# (number, ask, status, evidence, paper location, what is still owed)
ITEMS = [
    (1,
     "Experiments on at least one more serious LLM (Llama-3.1-8B or "
     "Qwen2.5-7B), at 20% and 30%, fp16 and INT4",
     "Done",
     "artifacts/r2_qwen7b_main.jsonl, r2_qwen7b_seeds.jsonl, "
     "r2_qwen7b_seed999.jsonl",
     "Section {sec:results:seeds}, Table {tab:seeds}",
     "Nothing owed. Qwen2.5-7B-Instruct at 4,096 tokens, three prompt seeds, "
     "n = 600 per cell, both precisions, budgets 10/20/30%. Quotas beat SnapKV "
     "in every budget-precision cell. Llama was not run; your wording offered "
     "it as an alternative, so this satisfies the ask."),

    (2,
     "Validation on a public benchmark (InfiniteBench KV retrieval or RULER)",
     "Done",
     "results/retrieve_kv_Qwen2.5-0.5B-Instruct_mapD_t2048.jsonl, 1,800 rows, "
     "n = 200 examples, 14.6 h on CPU. Pre-registration and both predictions "
     "recorded in docs/review2_tracking.md before the run.",
     "Section {sec:results:retrievekv}, Table {tab:retrievekv}",
     "The result is a null and is reported as one: the quota costs 0.026 "
     "retention against SnapKV at both budgets, losing on 197 of 200 paired "
     "examples. That is what the paper's own density claim predicts at "
     "Retrieve.KV's delimiter density of 0.060, which is below every other "
     "cell in the paper, and the prediction was recorded in writing before "
     "the run. Both arms still beat random eviction, so the scoring itself "
     "transfers to data we did not author. Reported on needle retention "
     "rather than accuracy, because the largest model that fits the available "
     "hardware answers nothing correctly even with a full cache; teacher-"
     "forced answer loss is given alongside and orders the arms identically. "
     "What is still owed is a public task at HIGH delimiter density, which is "
     "where the claim makes its strongest prediction; Retrieve.KV cannot "
     "supply it."),

    (3,
     "Increase evaluation samples to 200-500 on the principal comparisons",
     "Partial",
     "r2_qwen7b_seeds (n = 600), r2_random, r2_quota_sweep, r2_sentence_kv "
     "(n = 200-300), r2_quant_formats (n = 480)",
     "Tables {tab:seeds}, {tab:random}, {tab:quotasweep}, {tab:lowdensity} and {tab:int4formats}",
     "The principal comparison is at n = 600 and four further tables are at "
     "n = 200 or more. Three older tables stay at n = 50: the Phi-3 headline, "
     "the paired-difference table and the long-context table. They were left "
     "unchanged deliberately rather than regenerated, so that no previously "
     "reported number moved."),

    (4,
     "Long-context experiments at 4K, 8K and 16K or beyond",
     "Partial",
     "artifacts/anchor_sdpa_4k.jsonl, longctx_sdpa_16k_matched.jsonl",
     "Section {sec:results:longctx}, Table {tab:longctx}, Figure {fig:longctx}",
     "8K was never run. 4,096 and 16,384 are both done at n = 50 on a single "
     "backend, with the absolute kept-token count held equal across the two so "
     "that context length is isolated from cache size. The advantage persists "
     "at 16,384 but does not demonstrably grow."),

    (5,
     "Improve and properly evaluate the learned role classifier: VALUE-span "
     "recall, complete-answer-span recall, span-level F1, tune the decision "
     "margin, show whether improved VALUE recall improves answer accuracy",
     "Partial",
     "artifacts/r2_probe_wide.jsonl, r2_probe_keyquota.jsonl, r2_id_phi3.jsonl, "
     "r2_probe_spans.json (100 held-out documents, scripts/probe_span_metrics.py)",
     "Section {sec:results:probe}, Tables {tab:probequality}, {tab:probe}, "
     "{tab:probesnap} and {tab:probespans}",
     "Four of the five asks are now done: VALUE-span recall, span-level F1, "
     "complete-answer-span recall and the decision-margin sweep, all at span "
     "level over 100 held-out documents. The result is that the three metrics "
     "disagree about the margin, which is why it could not be set before: "
     "token recall is monotone and says only 'higher', span F1 peaks at margin "
     "1.5, and answer-span recall only reaches 1.000 at margin 3.0 -- where "
     "span fidelity has collapsed to 0.284 because the probe secures the "
     "answer by labelling almost everything VALUE. The paper reports the "
     "operating range rather than one tuned number. STILL OWED, and the reason "
     "this stays Partial: whether moving along that range changes downstream "
     "answer ACCURACY. That needs the eviction evaluation re-run at several "
     "margins with probe labels. The mechanism result stands unchanged -- the "
     "specific casualty under a learned probe is the queried identifier span, "
     "not a general VALUE deficit."),

    (6,
     "Re-run the Phi-3 attention-bias experiments; preserve raw outputs, "
     "seeds, configs and scripts",
     "Done",
     "artifacts/attention_bias_Phi-3-mini-4k-instruct_*.json (six formats), "
     "r2_bias_phi3.json",
     "Section {sec:results:bias}, Table {tab:bias}",
     "Nothing owed. All 42 published values regenerate from the preserved "
     "artifacts, which carry config, per-layer detail, per-sample spread and "
     "token counts. The table generator now asserts every value against the "
     "artifacts on each run and fails on any mismatch, so the table cannot "
     "drift from its source."),

    (7,
     "Computational-overhead experiments: prefill latency, probe latency, "
     "quota-allocation time, quantization time, decoding throughput, peak "
     "memory",
     "Done",
     "All review-2 sweeps carry per-row timing and memory fields; "
     "scripts/report_cost.py reproduces every figure and fails on drift",
     "Section {sec:results:cost}, Tables {tab:cost}, {tab:throughput} and {tab:memory}",
     "Nothing owed. All six quantities are reported. One caution is stated in "
     "the text rather than hidden: peak memory is recorded once per process "
     "and so is shared across arms within a run, so the per-arm memory "
     "comparison is made across runs and the limits of that are spelled out."),

    (8,
     "Proper quota sensitivity: sweep the VALUE quota from 0.5 to 0.9 and "
     "report accuracy and needle retention",
     "Done",
     "artifacts/r2_quota_sweep.jsonl, n = 200 per cell",
     "Section {sec:results:quotasweep}, Table {tab:quotasweep}",
     "Nothing owed within the sweep's scope, which is Phi-3, json and xml, "
     "full precision, oracle labels, one seed. A wider sweep would be needed "
     "to locate the turnover point, since accuracy rises to the top of the "
     "swept range without turning over."),

    (9,
     "Random eviction as a quantitative baseline",
     "Done",
     "artifacts/r2_random.jsonl, n = 200 per cell, five budgets",
     "Section {sec:results:random}, Table {tab:random}",
     "One seed only. For an arm whose entire content is a random draw this is "
     "the place a second seed would most obviously help, and the paper says "
     "so rather than attaching an interval to a single draw. The comparison "
     "itself is complete at five budgets."),

    (10,
     "Expand INT4 to all eight serialisation formats",
     "Done",
     "artifacts/r2_quant_formats.jsonl, n = 60 per format per cell",
     "Section {sec:results:int4formats}, Table {tab:int4formats}",
     "Nothing owed. All eight formats at both precisions. The result is "
     "budget-dependent and reported that way: INT4 is free at a 20% budget "
     "across every format, while at 30% a small cost appears that agrees with "
     "the main sweep's 0.080 and that neither sample size can separate from "
     "zero."),

    (11,
     "A prose or unstructured-text negative control",
     "Partial",
     "artifacts/r2_sentence_kv.jsonl, three formats in one sweep, n = 100 per "
     "format per cell",
     "Section {sec:results:lowdensity}, Table {tab:lowdensity}",
     "A genuine zero-markup set is still owed. What exists is a low-density "
     "structured control at 0.150 delimiter density, where the advantage falls "
     "to about a third of json's but does not disappear. The paper now says "
     "the benefit scales with density rather than that it vanishes without "
     "structure."),

    (12,
     "Strengthen the recent-work comparison, emphasising semantic role-based "
     "budget reservation against score reweighting",
     "Done",
     "Both antecedent PDFs read in full and every quoted figure checked "
     "against them",
     "Section {sec:related:table}, Table {tab:related}",
     "Nothing owed. Table I gains a column recording how structure enters the "
     "retention budget, with values reserve, reweight, both, or not "
     "applicable. Only three of twenty-two rows are non-empty, which is the "
     "point of including it."),
]

NOVELTY = [
    ("The mechanism separation, which is the contribution the rest rests on",
     "The antecedent's allocator already reserves budget per role, so "
     "reservation is not ours and the paper says so in three places. What we "
     "have not found reported anywhere is the controlled comparison: holding "
     "the scoring function, the budget and the prefill cache fixed and varying "
     "only whether the role label reserves budget or reweights the score. "
     "Reweighting recovers a small part of the benefit and reservation recovers "
     "the rest, and the gap between them is the paper's central number."),

    ("Composition with 4-bit and 2-bit storage",
     "The antecedent reports fp16 only and names 4-bit KV quantization as "
     "future work in its own conclusion. We measure it, and the result is not "
     "automatic: quantization cannot change which tokens are kept, so the open "
     "question is whether the advantage of a better-chosen kept set survives "
     "lossy reconstruction of the values. At a 20% budget it does, across all "
     "eight formats. At 30% a small cost appears. INT2 is not viable here."),

    ("The density dose-response, measured rather than assumed",
     "Delimiter density is treated as a variable to control rather than a "
     "property of whichever corpus was at hand. Eight serialisations spanning "
     "0.119 to 0.480 measured density, with records, answer and prompt length "
     "held fixed. The retention advantage correlates with density at 0.72 and "
     "falls to nothing on the least structured format. We know of no prior "
     "entry that varies this deliberately."),

    ("A disagreement with the antecedent on a shared model",
     "They report the gain of role-conditional allocation over SnapKV at a 5% "
     "budget as +0.36 on Llama, +0.24 on Mistral and +0.00 on Qwen, and "
     "attribute the Qwen null to SnapKV's max-pool having already cancelled the "
     "key bias. On the same model and the same 16,384-token context we measure "
     "+0.320. Both sides rest on 50 prompts at one seed, and the tasks differ: "
     "theirs is leaf-value exact match, ours is record-id retrieval."),

    ("The attention bias does not replicate on our model, and the method works "
     "anyway",
     "The per-token delimiter-over-value bias that motivates this whole "
     "literature is weak on Phi-3 and falls as density rises, while the gain "
     "rises. The mechanism that survives is budget share rather than per-token "
     "bias. We resisted calling this model-dependence: the antecedent reports "
     "the bias replicating on Phi-3 at 1.98x, so this is a disagreement on a "
     "shared model with causes we have not resolved."),

    ("The oracle-to-probe gap, reported in full",
     "A linear probe at 94.7% macro-F1 drops the gain from 0.70 to 0.055, "
     "below SnapKV. The finer diagnosis is ours: the specific casualty is the "
     "queried record's identifier span rather than a general VALUE deficit. We "
     "report this as the practical bottleneck rather than presenting the oracle "
     "numbers as a deployable result, because they are not one."),

    ("A cost study the antecedent explicitly does not have",
     "That work states it measures no memory or latency saving, because its "
     "harness masks rather than compacts. We measure both, and the headline is "
     "a sign change: compression costs throughput on Phi-3 at 1,800 tokens and "
     "gains 62 to 97% on Qwen at 16,384. Honouring the rule against pooling "
     "across GPUs is what made the sign change visible at all."),
]

OWED = [
    ("InfiniteBench Retrieve.KV (item 2)", "GPU run",
     "Design and role mapping pre-registered; nothing executed."),
    ("8K context (item 4)", "GPU run",
     "4,096 and 16,384 exist; the middle point was never run."),
    ("Probe span metrics and margin sweep (item 5)", "Analysis code",
     "Runs over predictions already stored; no new GPU time."),
    ("Zero-markup prose control (item 11)", "Generator plus GPU run",
     "The present control is structured at 0.150 density."),
    ("Extra seeds for random eviction (item 9)", "GPU run",
     "Currently seed 1234 only."),
    ("Regenerate three n=50 tables (item 3)", "Decision, then a run",
     "Deliberately left unchanged so no reported number moves."),
]


# ------------------------------------------------------------------- styling
def setup(doc):
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(8)
    st.paragraph_format.line_spacing = 1.15
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.9)


def para(doc, text, size=11, after=8, italic=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.italic = italic
    p.paragraph_format.space_after = Pt(after)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def shade(cell, hexcolor):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    el = OxmlElement("w:shd")
    el.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


def cell_text(cell, text, bold=False, size=10):
    cell.text = ""
    p = cell.paragraphs[0]
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.space_before = Pt(3)


STATUS_FILL = {"Done": "DFF0D8", "Partial": "FCF2CC", "Open": "F8D7DA"}


# ---------------------------------------------------------------------- build
def main():
    doc = Document()
    setup(doc)

    h = doc.add_heading("RC-QuantKV: status against the twelve requested changes", level=0)
    h.runs[0].font.size = Pt(20)

    para(doc,
         "Snapshot of commit %s, %s. Every status below was checked against "
         "the compiled paper rather than against our internal tracking file, "
         "because an audit this week found four items recorded as complete on "
         "the strength of a results file existing when in fact none of the four "
         "appeared anywhere in the paper. All four are now written up. The "
         "paper stands at 29 pages." % (commit(), "8 December 2026"),
         after=14)

    doc.add_heading("Summary", level=1)
    para(doc,
         "Eight of the twelve are complete. Three are partial, and in each case "
         "the missing piece is named below rather than described as finished. "
         "One, validation on a public benchmark, has not been started and is "
         "the largest remaining risk to acceptance. Where a result came out "
         "against what we expected, the paper reports the result and not the "
         "expectation; the quota sweep and the low-density control are both of "
         "that kind and are described as such in the table.")

    t = doc.add_table(rows=1, cols=4)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = ["Status", "Items", "Count", "Meaning"]
    for i, x in enumerate(hdr):
        cell_text(t.rows[0].cells[i], x, bold=True)
        shade(t.rows[0].cells[i], "D9D9D9")
    rows = [
        ("Done", "1, 6, 7, 8, 9, 10, 12", "7",
         "Fully addressed and written up in the paper."),
        ("Partial", "3, 4, 5, 11", "4",
         "Substantially addressed; the specific gap is stated."),
        ("Open", "2", "1", "Not started. Design pre-registered only."),
    ]
    for r in rows:
        c = t.add_row().cells
        for i, x in enumerate(r):
            cell_text(c[i], x)
        shade(c[0], STATUS_FILL[r[0]])
    for w, col in zip([Inches(0.9), Inches(1.6), Inches(0.6), Inches(3.6)], t.columns):
        for cell in col.cells:
            cell.width = w

    para(doc, "")

    doc.add_heading("Item by item", level=1)
    labels = _labels()
    for num, ask, status, evidence, where, owed in ITEMS:
        where = _loc(where, labels)
        doc.add_heading("%d. %s" % (num, ask), level=2)
        tt = doc.add_table(rows=0, cols=2)
        tt.style = "Table Grid"
        for label, value in (("Status", status),
                             ("Evidence", evidence),
                             ("In the paper", where),
                             ("Still owed", owed)):
            c = tt.add_row().cells
            cell_text(c[0], label, bold=True)
            cell_text(c[1], value)
            shade(c[0], STATUS_FILL[status] if label == "Status" else "F2F2F2")
        for col, w in zip(tt.columns, [Inches(1.2), Inches(5.5)]):
            for cell in col.cells:
                cell.width = w
        para(doc, "")

    doc.add_page_break()
    doc.add_heading("What is new in this work", level=1)
    para(doc,
         "Stated as precisely as we can. Where a component is taken from "
         "earlier work we name the source, and where we believe something is "
         "unreported we say that we are not aware of it having been reported "
         "rather than claiming to be first.")
    for title, body in NOVELTY:
        doc.add_heading(title, level=2)
        para(doc, body)

    doc.add_heading("Work still owed", level=1)
    para(doc,
         "None of the remaining work is writing. Each line needs either GPU "
         "time or new analysis code.")
    t2 = doc.add_table(rows=1, cols=3)
    t2.style = "Table Grid"
    for i, x in enumerate(["Task", "Needs", "Note"]):
        cell_text(t2.rows[0].cells[i], x, bold=True)
        shade(t2.rows[0].cells[i], "D9D9D9")
    for r in OWED:
        c = t2.add_row().cells
        for i, x in enumerate(r):
            cell_text(c[i], x)
    for col, w in zip(t2.columns, [Inches(2.5), Inches(1.5), Inches(2.7)]):
        for cell in col.cells:
            cell.width = w

    para(doc, "")
    doc.add_heading("A note on reproducibility", level=1)
    para(doc,
         "Every table that reports numbers from a results file is now emitted "
         "by a script that re-derives those numbers from the file and exits "
         "with an error if the committed table and the data have drifted apart. "
         "That covers the attention-bias table, the three cost tables, and the "
         "four tables added this week. The results files themselves are in the "
         "repository rather than on Drive, which they were not a week ago.")

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
