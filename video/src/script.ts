/**
 * The whole video, as data.
 *
 * Each scene names a layout `kind` (rendered by scenes.tsx), the narration spoken
 * over it, and the caption burned in underneath. `seconds` must exceed the
 * synthesised clip length; `node scripts/make-narration.mjs` checks that and refuses
 * to pass otherwise.
 *
 * Every measured figure quoted here comes from figures/week4/numbers_phi3.json or
 * figures/eval_Phi-3-mini-4k-instruct/summary.json. Nothing is approximated.
 */

export const FPS = 30;
export const WIDTH = 1920;
export const HEIGHT = 1080;

export type Scene = {
  id: string;
  seconds: number;
  chapter: string;
  narration: string;
  caption: string;
  kind:
    | "cover" | "statement" | "formula" | "steps" | "figure"
    | "table" | "bars" | "grouped" | "tokens" | "twocol" | "scatter";
  /** Layout-specific payload; see scenes.tsx. */
  data?: any;
};

const C = {
  problem: "The problem",
  prior: "How eviction works today",
  roles: "Structural roles",
  mech: "The two mechanisms",
  quant: "Low-bit storage",
  design: "Experimental design",
  results: "Results",
  close: "Conclusions",
};

export const SCENES: Scene[] = [
  // ============================================================= cover
  {
    id: "cover", seconds: 10, chapter: "", kind: "cover",
    narration:
      "Role conditional key value cache filtering, under low bit quantization. A detailed walkthrough of the method, the mathematics, and the results.",
    caption: "B.Tech CSE capstone · Phi-3-mini-4k-instruct · 3,630 evaluations · 552 tests",
    data: { title: "RC-QuantKV", subtitle: "Role-conditional KV-cache filtering\nunder low-bit quantization" },
  },

  // ============================================================= the problem
  {
    id: "kvcache", seconds: 22, chapter: C.problem, kind: "statement",
    narration:
      "Start with what the model actually stores. When a transformer reads a prompt, every token it has seen is kept as two vectors. A key, which says what that token offers. And a value, which says what it contributes if it gets selected. That store is the key value cache. It exists so the model does not recompute the whole prompt at every single step.",
    caption: "Every token read is stored as a key vector and a value vector. That store is the KV cache.",
    data: {
      heading: "What the model keeps while it reads",
      body: [
        "A transformer compares what it is producing now against every token it has already read. That comparison is attention.",
        "To make it possible, each earlier token is held as two vectors — a key and a value. Without them, every step would recompute the entire prompt.",
      ],
      note: { tone: "neutral", title: "In one line", text: "The KV cache is the model's working memory of the prompt — and the first thing to exhaust GPU memory." },
    },
  },
  {
    id: "memformula", seconds: 26, chapter: C.problem, kind: "formula",
    narration:
      "And it is expensive. The size is two, for key and value, times layers, times key value heads, times head dimension, times tokens, times bytes per number. For Phi three mini that is thirty two layers, thirty two heads, head dimension ninety six, in sixteen bit floats. An eighteen hundred token prompt costs about six hundred and seventy five megabytes. Double the prompt, double that.",
    caption: "the cache grows linearly in prompt length — and nothing ever frees it",
    data: {
      heading: "The cost, exactly",
      lines: ["cache_bytes = 2 · L · H_kv · d · T · b"],
      symbols: [
        ["2", "one key and one value"], ["L", "layers — 32 on Phi-3-mini"],
        ["H_kv", "key/value heads — 32"], ["d", "head dimension — 96"],
        ["T", "tokens in the prompt"], ["b", "bytes per number — 2 in fp16"],
      ],
      after: "2 × 32 × 32 × 96 × 1800 × 2  ≈  675 MB   for one 1,800-token prompt",
    },
  },
  {
    id: "structure", seconds: 26, chapter: C.problem, kind: "tokens",
    narration:
      "Now, what is in those prompts? Increasingly, not prose. They are A P I responses, database rows, tool outputs. JSON, X M L, C S V, tables. And in those formats a large share of every token is pure structure. Braces. Quotes. Colons. Commas. Tags. Tokens that carry no information whatsoever.",
    caption: "schema-dense prompts: a large share of tokens is punctuation and tags",
    data: { heading: "Most of a structured prompt is not information", mode: "roles", legend: true },
  },
  {
    id: "density", seconds: 16, chapter: C.problem, kind: "bars",
    narration:
      "We measured it across eight formats. In C S V, about twelve percent of tokens are structure. In JSON, forty percent. In an H T M L table, forty eight percent — nearly half the cache spent on tag names and angle brackets.",
    caption: "measured delimiter token fraction across the eight formats tested",
    data: {
      heading: "How much of each format is structure",
      rows: [
        ["csv", 0.119, "11.9%"], ["logfmt", 0.121, "12.1%"], ["json_compact", 0.176, "17.6%"],
        ["markdown_table", 0.193, "19.3%"], ["yaml", 0.265, "26.5%"], ["xml", 0.365, "36.5%"],
        ["json", 0.401, "40.1%"], ["html_table", 0.480, "48.0%"],
      ],
      color: "delim", max: 0.52,
    },
  },

  // ============================================================= prior art
  {
    id: "attention", seconds: 24, chapter: C.prior, kind: "formula",
    narration:
      "So we evict. Throw most of the cache away, keep what matters. To decide what matters, every existing method starts from the attention matrix. Queries times keys, scaled, through a softmax. Entry i j says how much token i attended to token j. Sum down a column and you get the total attention one cached token received. That column sum is the raw material for every policy that follows.",
    caption: "A[i][j] = how much token i attended to token j · the column sum scores token j",
    data: {
      heading: "Where every eviction score begins",
      lines: ["A = softmax( Q Kᵀ / √d )", "output = A · V", "", "S_j = Σ_i A[i][j]"],
      symbols: [
        ["Q", "queries — the tokens being produced now"],
        ["K, V", "keys and values of everything read so far"],
        ["√d", "keeps dot products from growing with dimension"],
        ["S_j", "total attention received by cached token j"],
      ],
    },
  },
  {
    id: "h2o", seconds: 24, chapter: C.prior, kind: "formula",
    narration:
      "The first method, H two O, is the simplest. Keep the tokens with the largest accumulated attention. But there is a structural flaw. A token present since position zero has had T opportunities to accumulate attention. A token near the end has had ten. So the score rewards age as much as importance. And in a JSON document, the oldest tokens are the opening braces.",
    caption: "H2O — keep the top-k by accumulated attention",
    data: {
      heading: "H2O — accumulated attention",
      lines: ["S_j = Σ_i A[i][j]", "", "keep the top-k by S_j"],
      note: { tone: "bad", title: "The flaw", text: "A token present since position 0 has had T chances to accumulate attention; one near the end has had a handful. The score rewards age — and the oldest tokens in a JSON document are its opening braces." },
    },
  },
  {
    id: "exposure", seconds: 20, chapter: C.prior, kind: "formula",
    narration:
      "There is a known correction for that, called exposure normalisation. Divide each score by the number of queries that could have attended to it, which is T minus j. This is not ours — it is ZipCache's published normalisation. We use it as a measurement control, to separate delimiters genuinely attracting attention from delimiters simply being old.",
    caption: "exposure normalisation (ZipCache) — divide by how long a token has been visible",
    data: {
      heading: "Separating role from age",
      lines: ["S′_j = S_j / (T − j)"],
      symbols: [["T − j", "how many queries could ever have attended to token j"]],
      note: { tone: "neutral", title: "Not our idea", text: "This is ZipCache's published nnz normalisation, and we do not claim it. On Qwen it cuts the apparent delimiter bias from 1.86× to 1.43× — a quarter of it was position, not role." },
    },
  },
  {
    id: "snapkv", seconds: 16, chapter: C.prior, kind: "formula",
    narration:
      "SnapKV makes two changes. First, it scores only from the last thirty two queries, which removes most of the age bias. Second, it max pools the scores over a window of seven, so a token survives if any of its neighbours scored well.",
    caption: "SnapKV — a recent-query window, then max-pooling so neighbours survive together",
    data: {
      heading: "SnapKV — windowed, then pooled",
      lines: ["S_j = Σ_{i ∈ last W queries} A[i][j]      W = 32", "", "S   = maxpool1d(S, kernel = 7)"],
      symbols: [["W", "window of recent queries — removes most of the age bias"], ["kernel 7", "a token survives if a neighbour scored well"]],
    },
  },
  {
    id: "whypool", seconds: 23, chapter: C.prior, kind: "statement",
    narration:
      "Why does pooling matter so much? Because an answer is not one token. In our task the answers are nine or ten tokens long. Without pooling, a policy can keep the word papa and discard dash five four five nine dash kilo. That scores as partial retention, and produces a completely wrong answer. Pooling is why SnapKV is the strongest role blind baseline in our results.",
    caption: "an answer is a span — keeping part of it is worth nothing",
    data: {
      heading: "Why pooling matters here",
      body: ["Our planted answers are 9–10 tokens long. Without pooling, a policy can retain “papa” and evict “-5459-kilo”."],
      note: { tone: "bad", title: "The consequence", text: "That counts as partial retention and produces a wrong answer. Pooling is why SnapKV is the strongest role-blind baseline we measured." },
    },
  },
  {
    id: "vatp", seconds: 21, chapter: C.prior, kind: "formula",
    narration:
      "The third method, V A T P, multiplies attention by the L one norm of the value vector. A token must be both attended to and carry magnitude. Measured on Phi three, delimiters carry about point eight seven to point nine four times the value norm of real values. So it shaves a little off the structural over ranking, but only a little.",
    caption: "VATP — attention × ‖v‖₁, so a token must be attended AND carry magnitude",
    data: {
      heading: "VATP — attention weighted by value norm",
      lines: ["S_j = ( Σ_i A[i][j] ) · ‖v_j‖₁"],
      symbols: [["‖v_j‖₁", "the L1 norm of token j's value vector"]],
      after: "measured on Phi-3: delimiters carry 0.87–0.94× the value norm of value tokens",
    },
  },
  {
    id: "common", seconds: 13, chapter: C.prior, kind: "statement",
    narration:
      "Here is what all of them share, and it is the whole opening for this project. Every one reduces a token to a single number and sorts by it. Not one of them knows whether a token is a comma or a customer I D.",
    caption: "H2O · SnapKV · VATP · StreamingLLM — all role-blind",
    data: {
      heading: "What they all share",
      body: ["Every method above reduces a token to one scalar and ranks by it."],
      note: { tone: "bad", title: "The gap", text: "None of them knows whether a token is a comma or a customer ID. On prose that is fine. On a document that is 40% punctuation, it is not." },
    },
  },
  {
    id: "whatkeeps", seconds: 20, chapter: C.prior, kind: "grouped",
    narration:
      "And you can see the consequence directly. At a thirty percent budget, SnapKV keeps thirty three and a half percent of the delimiters, twenty seven percent of the keys, and only twenty three point eight percent of the values. It preferentially keeps punctuation and discards data. That is the problem this project attacks.",
    caption: "SnapKV at a 30% budget — measured retention per role",
    data: {
      heading: "What a role-blind policy actually keeps",
      groups: [{ name: "SnapKV @ 30% budget", bars: [["delimiter", 0.335], ["key", 0.270], ["value", 0.238]] }],
    },
  },

  // ============================================================= roles
  {
    id: "threeroles", seconds: 15, chapter: C.roles, kind: "tokens",
    narration:
      "So we give the cache a notion of what a token is. Three roles. Delimiter — the punctuation and tags holding the document together. Key — the field names. And value — the actual data, which is what a question will ask about.",
    caption: "three structural roles: delimiter · key · value",
    data: { heading: "Three roles", mode: "roles", legend: true },
  },
  {
    id: "labelling", seconds: 21, chapter: C.roles, kind: "steps",
    narration:
      "Ground truth labels come from the generator, not from guessing. We build the document character by character, so the role of every character is known exactly. Then we map those onto tokens using the tokenizer's offsets, and each token takes the role held by the majority of its characters. Ties break toward the higher role — value beats key beats delimiter.",
    caption: "character-level roles, mapped onto tokens by majority vote",
    data: {
      heading: "How a token gets its true label",
      steps: [
        { label: "Generate the document character by character", note: "the generator knows every character's role exactly" },
        { label: "Ask the tokenizer for each token's character span", expr: "offset_mapping → (start, end)" },
        { label: "Count the roles of the characters in that span", expr: "counts[r] for r in span" },
        { label: "Take the majority; ties break value > key > delimiter", expr: "role = argmax over (count, role_id)" },
      ],
    },
  },
  {
    id: "probe", seconds: 22, chapter: C.roles, kind: "formula",
    narration:
      "At inference time there is no generator, so the role has to be predicted. We use a probe. One linear layer reading the model's first layer hidden states, with three outputs. On Phi three that is three thousand and seventy two inputs times three, plus three biases. Nine thousand two hundred and nineteen parameters. Thirty eight and a half kilobytes.",
    caption: "the probe — one linear layer on frozen layer-1 hidden states",
    data: {
      heading: "The probe",
      lines: ["role_logits = W · h + b", "", "W : 3 × hidden        h : layer-1 hidden state"],
      symbols: [["h", "the frozen model's layer-1 hidden state for one token"], ["W, b", "the only trained parameters in this project"]],
      after: "Phi-3:  3072 × 3 + 3  =  9,219 parameters  ·  38.5 KB on disk",
    },
  },
  {
    id: "whylinear", seconds: 25, chapter: C.roles, kind: "twocol",
    narration:
      "Two design choices worth defending. Why layer one? Because syntax resolves early — by the first layer the representation already separates structure from content, and reading it there means the probe runs inside the prefill pass that is happening anyway. Why linear? Because if one linear map suffices, the information is already linearly present, and anything deeper would just fit noise. It also keeps the claim retraining free.",
    caption: "layer 1 because syntax resolves early · linear because it is sufficient",
    data: {
      heading: "Two choices to defend",
      leftTitle: "Why layer 1?",
      left: "Syntax is resolved early. By layer 1 the representation already separates structure from content — and reading it there means the probe runs inside the prefill pass that happens anyway, at no extra cost.",
      rightTitle: "Why linear?",
      right: "If one linear map suffices, the information is already linearly present and a deeper probe would only fit noise. It also keeps the method retraining-free: 9,219 new parameters, and the 3.8B model is never modified.",
      rightAccent: true,
    },
  },
  {
    id: "training", seconds: 21, chapter: C.roles, kind: "steps",
    narration:
      "Training has two details that matter. The three roles are unbalanced, so the loss is weighted by inverse class frequency — otherwise the probe learns to answer value every time and still looks accurate. And the split is at document level, not token level, because tokens from one JSON document are near duplicates of each other and splitting by token leaks.",
    caption: "inverse-frequency class weighting · document-level split to prevent leakage",
    data: {
      heading: "Training the probe",
      steps: [
        { label: "Class-weighted cross entropy", expr: "weight = 1 / class_frequency", note: "support 3,940 / 2,804 / 6,092 — unweighted, it would just predict “value”" },
        { label: "Document-level train/validation split", note: "tokens from one document are near-duplicates; a token-level split leaks" },
        { label: "Early stopping on macro-F1", note: "stopped at epoch 70" },
        { label: "Features cached to disk", note: "so retraining costs about a minute, not a full forward pass" },
      ],
    },
  },
  {
    id: "probescore", seconds: 17, chapter: C.roles, kind: "table",
    narration:
      "Here is how it does on held out documents. Delimiters, almost perfect. Keys are hardest at point eight seven. Values — the ones that matter — score point nine three five, with recall of point nine three. Macro F one, point nine three three.",
    caption: "held out, 8 formats · the probe never sees the documents it is scored on",
    data: {
      heading: "Probe accuracy",
      head: ["role", "precision", "recall", "F1", "support"],
      rows: [
        ["delimiter", "0.9877", "0.9987", "0.9932", "3940"],
        ["key", "0.8660", "0.8738", "0.8699", "2804"],
        ["value", "0.9404", "0.9297", "0.9350", "6092"],
      ],
      highlight: 2,
      after: "macro-F1 0.9327 · accuracy 0.9387",
    },
  },
  {
    id: "valuerecall", seconds: 18, chapter: C.roles, kind: "statement",
    narration:
      "And one metric matters more than the rest. Value recall. A value token misclassified as a delimiter is exactly the error that destroys an answer. A delimiter misread as a value merely wastes one cache slot. Those errors are not symmetric, so we tune on value recall, not accuracy.",
    caption: "the two error directions are not symmetric",
    data: {
      heading: "Why value recall, not accuracy",
      body: ["A value token misread as a delimiter is the error that loses an answer. A delimiter misread as a value wastes one cache slot."],
      note: { tone: "good", title: "Consequence", text: "The probe is tuned on value recall (0.9297), and ships with a margin sweep that trades value precision for recall at inference time — with no retraining. At margin 2.0, value recall reaches 0.9957." },
    },
  },
  {
    id: "lookup", seconds: 26, chapter: C.roles, kind: "statement",
    narration:
      "An obvious objection: why not just use a rule — braces are delimiters? We tested that baseline. On an H T M L table the probe beats a lexical lookup by twenty two and a half points, because structure there is spelled with letters, tag names, and because real values legitimately contain punctuation. Timestamps. U R Ls. Identifiers in braces. A lookup cannot use context. The probe can.",
    caption: "probe versus a free lexical lookup table",
    data: {
      heading: "Why not just a tokenizer rule?",
      body: ["Because structure is not always punctuation, and punctuation is not always structure."],
      note: { tone: "good", title: "Measured on html_table", text: "lexical lookup 0.7738 accuracy · linear probe 0.9994 · +0.2256, and 12 more content tokens rescued from eviction. Tag names are letters; values contain timestamps, URLs and identifiers like {a1b2}." },
    },
  },

  // ============================================================= mechanisms
  {
    id: "twoways", seconds: 15, chapter: C.mech, kind: "statement",
    narration:
      "Now we have labels. The question is what to do with them, and this is where the project's main finding lives. There are two quite different ways to make eviction role aware. They are not variations of each other, and the difference between them is large.",
    caption: "two mechanisms — and the choice between them is the main result",
    data: {
      heading: "Two ways to use a role label",
      body: ["Having a label is not a method. There are two genuinely different ways to act on one — and they are not variations of each other."],
      note: { tone: "neutral", title: "Preview", text: "One of them barely helps. The other is worth +0.440 answers at a 30% budget. Knowing which, and why, is the contribution." },
    },
  },
  {
    id: "multipliers", seconds: 20, chapter: C.mech, kind: "formula",
    narration:
      "Mechanism A. Score multipliers. Take each token's score and multiply it by a weight that depends on its role. Give delimiters a weight of nought point two, say. Then re rank everything together and keep the global top k. It is soft — a genuinely important delimiter can still earn its place. It nudges structure down one single ranking.",
    caption: "Mechanism A — reweight scores, then rank everything on one list",
    data: {
      heading: "Mechanism A — score multipliers",
      lines: ["S′_j = w_role(j) · S_j", "", "then keep the global top-k by S′"],
      symbols: [["w_role", "a per-role weight, e.g. w_delimiter = 0.2"]],
      note: { tone: "neutral", title: "Character", text: "Soft. One global ranking, structure pushed down it. A genuinely important delimiter can still win a slot on merit." },
    },
  },
  {
    id: "quotadef", seconds: 24, chapter: C.mech, kind: "formula",
    narration:
      "Mechanism B. Quotas. And this is the one worth understanding properly. A quota does not change any score. It decides, before scoring matters at all, how many cache slots each role is allowed to occupy. Then each role ranks only its own tokens, and fills only its own allocation. A value token is never compared against a brace, because they are not competing for the same slots.",
    caption: "Mechanism B — a quota reserves slots per role, before any ranking happens",
    data: {
      heading: "Mechanism B — what a quota actually is",
      lines: ["n_role = quota_role · budget", "", "within each role: keep that role's own top-n_role by S"],
      symbols: [["quota_role", "the share of the budget reserved for one role"], ["budget", "total slots kept, e.g. 0.3 × prompt length"]],
      note: { tone: "good", title: "The key difference", text: "A quota changes no score. It decides how many slots each role may occupy, before ranking. A value is never ranked against a brace — they are not competing for the same slots." },
    },
  },
  {
    id: "quotawork", seconds: 35, chapter: C.mech, kind: "steps",
    narration:
      "Let us work one through with real numbers. Take an eighteen hundred token prompt at a thirty percent budget. That is five hundred and forty slots. Four are reserved as attention sinks and thirty two for the recent window, leaving five hundred and four to allocate. The paper's quota gives nothing to keys, so suppose the split is twenty five percent delimiters and seventy five percent values. Twenty five percent of five hundred and four is one hundred and twenty six. Seventy five percent is three hundred and seventy eight. Those happen to be whole numbers. Usually they are not — and that is where it gets interesting.",
    caption: "a worked allocation — 1,800 tokens at a 30% budget",
    data: {
      heading: "Working one allocation through",
      step: 26,
      steps: [
        { label: "Prompt length and budget", expr: "1800 tokens × 0.30  =  540 slots" },
        { label: "Reserve the attention sinks and the recent window", expr: "540 − 4 − 32  =  504 to allocate" },
        { label: "Apply the quota shares", expr: "delimiter 25%   ·   key 0%   ·   value 75%" },
        { label: "Which gives", expr: "126 delimiters   ·   0 keys   ·   378 values" },
        { label: "Each role now ranks only its own tokens", note: "a value is never compared against a brace" },
      ],
    },
  },
  {
    id: "remainder", seconds: 38, chapter: C.mech, kind: "steps",
    narration:
      "Because quotas produce fractions. Suppose the shares give you one hundred and twenty six point four delimiters and three hundred and seventy seven point six values. You cannot keep point four of a token. And if you round each independently, the total changes — you might keep five hundred and three, or five hundred and five. That breaks the whole comparison. So we use largest remainder apportionment, the same method used to allocate parliamentary seats. Take the whole part of each allocation. Count what is left over. Then hand those out, one at a time, to whichever role has the largest fractional remainder. The total comes out exact, by construction.",
    caption: "largest-remainder apportionment — the rounding must sum exactly",
    data: {
      heading: "Largest-remainder apportionment",
      step: 26,
      steps: [
        { label: "The shares give fractional counts", expr: "126.4 delimiters        377.6 values" },
        { label: "Take the whole part of each", expr: "126 + 377 = 503,  but 504 are available" },
        { label: "One slot is left over", expr: "504 − 503 = 1" },
        { label: "Give it to the largest remainder", expr: "0.6 (values)  >  0.4 (delimiters)", note: "the same rule used to allocate parliamentary seats" },
        { label: "The allocation now sums exactly", expr: "126 + 378 = 504  ✓" },
      ],
    },
  },
  {
    id: "whyexact", seconds: 20, chapter: C.mech, kind: "statement",
    narration:
      "Why be so fussy? Because if role conditional eviction keeps five hundred and five tokens while SnapKV keeps five hundred and three, any advantage it shows might just be the extra two tokens. The comparison has to hold cache size exactly constant, or it proves nothing. This is a fairness requirement, not a tidiness one.",
    caption: "if two arms hold different numbers of tokens, the comparison measures nothing",
    data: {
      heading: "Why the counts must match exactly",
      body: ["If quotas kept 505 tokens while SnapKV kept 503, any advantage might simply be the extra two tokens."],
      note: { tone: "bad", title: "A fairness requirement", text: "Every arm in every experiment holds exactly the same number of cached tokens. Without that, the comparison measures cache size, not policy." },
    },
  },
  {
    id: "waterfill", seconds: 26, chapter: C.mech, kind: "steps",
    narration:
      "There is one more problem. What if a role cannot use its allocation? Suppose the quota grants sixty delimiter slots, but this document only contains forty delimiters. Twenty slots would go unused, the cache would be smaller than the budget allows, and again the comparison breaks. So we water fill. Any slots a role cannot use are handed back and redistributed to roles that still have candidates waiting. The budget is always spent in full.",
    caption: "water-filling — spare slots are redistributed, never wasted",
    data: {
      heading: "Water-filling the leftovers",
      step: 24,
      steps: [
        { label: "A role may not have enough tokens to fill its quota", expr: "quota grants 60 slots  ·  document has 40 delimiters" },
        { label: "Twenty slots would go unused", note: "the cache ends up smaller than the budget — wasteful, and unfair to compare" },
        { label: "Hand the unusable slots back", expr: "60 − 40  =  20 returned" },
        { label: "Redistribute to roles with candidates left", expr: "values absorb the 20" },
        { label: "Repeat until no role can take more", note: "the budget is always spent in full" },
      ],
    },
  },
  {
    id: "protected", seconds: 19, chapter: C.mech, kind: "statement",
    narration:
      "Two things are protected from all of this, regardless of role. The first four tokens, which are known attention sinks and whose removal destabilises the model. And the recent window, extended to cover the question itself. Otherwise a policy could score brilliantly by deleting the question — which is not compression, it is cheating.",
    caption: "attention sinks and the question itself are never evicted",
    data: {
      heading: "What is never evicted",
      body: ["The first 4 tokens are attention sinks — removing them destabilises the model regardless of their role."],
      note: { tone: "bad", title: "And the question", text: "recent_window is raised to cover the question text, so no policy can score well by evicting the thing it is being asked." },
    },
  },
  {
    id: "mechcompare", seconds: 14, chapter: C.mech, kind: "twocol",
    narration:
      "So, side by side. Multipliers are soft, and change the ranking. Quotas are hard, and change the allocation. They sound similar. They are not — and the experiment separates them clearly.",
    caption: "soft reweighting versus hard reservation",
    data: {
      heading: "The two mechanisms, side by side",
      leftTitle: "Multipliers — soft",
      left: "Scores are reweighted; everything is then ranked on one list. Structure is pushed down, but still competes with data for the same slots. A useful delimiter can win.",
      rightTitle: "Quotas — hard",
      right: "Scores are untouched; the budget is divided first. Each role ranks only itself and fills only its own allocation. A value is never ranked against a brace.",
      rightAccent: true,
    },
  },

  // ============================================================= quantization
  {
    id: "secondaxis", seconds: 17, chapter: C.quant, kind: "statement",
    narration:
      "Eviction is one axis — how many tokens you keep. There is a second, independent axis. How precisely you store the ones that survive. And the question nobody had asked is whether role conditional eviction still works when the survivors are also squeezed down to four or two bits.",
    caption: "two independent axes: how many tokens, and how precisely stored",
    data: {
      heading: "The second axis",
      body: ["Eviction decides how many tokens to keep. Quantization decides how precisely to store the ones that survive."],
      note: { tone: "neutral", title: "The open question", text: "Eviction plus quantization has been combined before (Q-Hitter, MiniKV). Role-conditional eviction under INT4/INT2 had not been measured. That is the gap this project fills." },
    },
  },
  {
    id: "kivi", seconds: 26, chapter: C.quant, kind: "formula",
    narration:
      "The scheme is KIVI style asymmetric quantization. Take the minimum of the block as a zero point. Take the range, divided by two to the b minus one, as a scale. Then each number becomes a small integer: x minus z, over s, rounded. To read it back, multiply by the scale and add the zero point. Worst case error is half a scale step. Four bits gives sixteen levels. Two bits gives four.",
    caption: "KIVI-style asymmetric quantization, with a bounded error",
    data: {
      heading: "How the numbers get smaller",
      lines: [
        "z = min(X)                            zero point",
        "s = (max(X) − min(X)) / (2^b − 1)     scale",
        "q = round( (x − z) / s )              stored, b bits",
        "x̂ = q · s + z                         recovered",
        "",
        "|x − x̂|  ≤  s / 2                     worst case",
      ],
      symbols: [["b", "bits per number — 4 gives 16 levels, 2 gives 4"]],
    },
  },
  {
    id: "perchannel", seconds: 20, chapter: C.quant, kind: "twocol",
    narration:
      "One detail that matters. Keys are quantized per channel, values per token. The reason is that key vectors vary systematically along channels — some dimensions are consistently larger — so sharing one scale across channels would waste most of the range. Value vectors have no such structure, so per token is the right grouping for them.",
    caption: "keys per channel · values per token · the most recent 32 tokens stay fp16",
    data: {
      heading: "Grouping, and the residual window",
      leftTitle: "Keys — per channel",
      left: "Key vectors vary systematically along channels; some dimensions are consistently larger. One shared scale would waste most of the range, so each channel gets its own.",
      rightTitle: "Values — per token",
      right: "Value vectors have no such structure, so grouping per token fits better. The most recent 32 tokens stay in fp16 entirely — they are being actively attended to and have no settled statistics yet.",
    },
  },
  {
    id: "mixedprec", seconds: 18, chapter: C.quant, kind: "statement",
    narration:
      "And here we tested an idea of our own. If delimiters are the problem, what if we keep them at full precision and quantize everything else? Same eviction decision, same budget — only the storage precision differs by role. We called it int four plus delim. We will come back to whether it worked.",
    caption: "int4+delim — same eviction, same budget, delimiters kept at full precision",
    data: {
      heading: "Our own variant: role-exact precision",
      body: ["Hold the eviction decision and the budget fixed. Change only how precisely each role is stored — delimiters in fp16, everything else quantized."],
      note: { tone: "neutral", title: "Testing a hunch", text: "If structural tokens are what the low-bit error damages most, protecting their precision should buy back what INT2 costs. The results section reports whether it did." },
    },
  },
  {
    id: "compose", seconds: 21, chapter: C.quant, kind: "formula",
    narration:
      "The two axes multiply. Keeping a fraction beta of tokens multiplies the token count by beta. Quantizing to q bits multiplies the bytes per number by q over sixteen. So a twenty percent budget at four bits is not five times smaller, it is about thirteen times smaller. The open question is whether the quality cost multiplies too.",
    caption: "compression composes — the open question is whether quality loss does too",
    data: {
      heading: "Why the two compose",
      lines: ["memory  ∝  β · (q / 16)", "", "β = 0.20,  q = 4   →   0.20 × 0.25   =   13.1× smaller"],
      symbols: [["β", "fraction of tokens kept"], ["q", "bits per stored number"]],
    },
  },

  // ============================================================= design
  {
    id: "task", seconds: 23, chapter: C.design, kind: "statement",
    narration:
      "How do we measure any of this? One sample is a synthetic structured document with a single planted fact, and a question about that fact. The document is grown until the whole prompt is exactly eighteen hundred tokens. The answer is a value, buried deep in the structure. So there is exactly one place in the cache where the answer lives, and we know precisely which token positions those are.",
    caption: "one sample = one document, one planted fact, one question",
    data: {
      heading: "The measurement task",
      code: [
        '{"records": [ … {"id": "rec_41", "owner_email": "papa-5459-kilo"} … ]}',
        "",
        "Q:  In the record with id rec_41, what is the value of owner_email?",
        "A:  papa-5459-kilo",
      ],
      note: { tone: "good", title: "Why this task", text: "There is exactly one place in the cache where the answer lives, and we know which token positions those are. That lets us measure the eviction rule separately from the model's ability to read." },
    },
  },
  {
    id: "whysynthetic", seconds: 26, chapter: C.design, kind: "steps",
    narration:
      "Why synthetic rather than a real benchmark? Three reasons, and this is the most likely question in a viva. One: we need ground truth roles, or we cannot tell whether we are measuring the policy or the probe. Two: we need to control delimiter density, because that is the independent variable of the main hypothesis. Three: we need the answer's location to measure retention, which is model independent. Real corpora give none of those.",
    caption: "three reasons synthetic data is required, not merely convenient",
    data: {
      heading: "Why synthetic data",
      steps: [
        { label: "We need ground-truth roles", note: "otherwise the policy and the probe cannot be separated" },
        { label: "We need to control delimiter density", note: "it is the independent variable of the main hypothesis" },
        { label: "We need the answer's exact location", note: "so retention is measurable independently of the model's reading ability" },
      ],
      note: { tone: "bad", title: "And the matching weakness", text: "Synthetic data can be too easy. Our first generator had delimiter and content character sets that never overlapped — a lookup table would have scored 1.000. Values now contain timestamps, URLs and identifiers like {a1b2}." },
    },
  },
  {
    id: "arms", seconds: 20, chapter: C.design, kind: "table",
    narration:
      "Every sample runs through every arm. An arm is a method, optionally a role variant, optionally exposure normalised. Each runs at five budgets and five precisions. Every one of those cells compresses the same prefill cache, so arms differ only in which tokens they keep and how those are stored. Nothing else varies.",
    caption: "the arm grammar · every cell compresses the same prefill cache",
    data: {
      heading: "What gets compared",
      head: ["axis", "values"],
      rows: [
        ["arms", "full · h2o · snapkv · vatp · rc · rc_snapkv · rc_quota ×2 · +en variants"],
        ["budgets", "5% · 10% · 20% · 30% · 50%"],
        ["precisions", "fp16 · INT4 · INT2 · INT4+delim · INT2+delim"],
        ["formats", "json · json_compact · xml · yaml · csv · markdown · html · logfmt"],
        ["role source", "oracle (generator) · probe (predicted)"],
      ],
      widths: [1, 3.4],
      after: "3,630 rows · one per (sample × arm × budget × precision × role source)",
    },
  },
  {
    id: "harness", seconds: 25, chapter: C.design, kind: "statement",
    narration:
      "Two rules in the harness are load bearing, and both were bugs before they were rules. First: the prefill runs on everything except the last prompt token, and that token is fed as the first decode step. Without it, every arm shares an identical first token distribution and the comparison measures nothing — while looking like it works. Second: the protected window is extended to cover the question, so no policy can evict what it is being asked.",
    caption: "two harness rules that every result depends on",
    data: {
      heading: "Two rules everything depends on",
      note: { tone: "bad", title: "The last-prompt-token rule", text: "Prefill runs on input_ids[:, :-1]; the final prompt token is fed as the first decode step. Without this, every arm shares an identical first-token distribution — the comparison measures nothing, and it looks like it works." },
      note2: { tone: "bad", title: "The protected window", text: "recent_window is raised to cover the question, so no policy can score well by evicting the thing being asked." },
    },
  },
  {
    id: "dfd", seconds: 15, chapter: C.design, kind: "figure",
    narration:
      "Here is the whole system as a data flow. Document generation, prefill, role labelling, scoring, eviction, quantization, decode, metrics. Everything to the left of eviction is shared by every arm.",
    caption: "data-flow diagram — everything left of eviction is shared by every arm",
    data: { heading: "The system end to end", src: "figures/dfd.png", maxH: 560 },
  },
  {
    id: "flowchart", seconds: 8, chapter: C.design, kind: "figure",
    narration:
      "And the control flow for a single evaluated sample, from prompt construction through to the row written to disk.",
    caption: "control flow for one evaluated sample",
    data: { heading: "One sample, step by step", src: "figures/flowchart.png", maxH: 580 },
  },

  // ============================================================= results
  {
    id: "mainresult", seconds: 30, chapter: C.results, kind: "table",
    narration:
      "Here is the headline. Fifty prompts, full precision, oracle labels, the same prompts in every single cell. Read down the thirty percent column. H two O, zero. V A T P, zero. SnapKV, point two four. Role multipliers, point three two. Role quotas, point seven six. And a full uncompressed cache answers point eight four. So quotas at thirty percent of the cache recover ninety percent of what keeping everything achieves.",
    caption: "fraction of questions answered · full precision · oracle roles · 50 prompts",
    data: {
      heading: "Which policy keeps the answer",
      head: ["arm", "5%", "10%", "20%", "30%", "50%"],
      rows: [
        ["H2O", "0.000", "0.000", "0.000", "0.000", "0.180"],
        ["SnapKV", "0.000", "0.000", "0.040", "0.240", "0.440"],
        ["VATP", "0.000", "0.000", "0.000", "0.000", "0.260"],
        ["role multipliers", "0.000", "0.000", "0.120", "0.320", "0.680"],
        ["role quotas", "0.000", "0.060", "0.420", "0.760", "0.860"],
      ],
      highlight: 4,
      after: "full uncompressed cache = 0.840 ± 0.103",
    },
  },
  {
    id: "accfig", seconds: 13, chapter: C.results, kind: "figure",
    narration:
      "The same thing as curves, one panel per storage precision. The dashed line is the full cache at that precision. Notice the quota curve reaching the dashed line by a fifty percent budget in full precision.",
    caption: "answer accuracy against budget · dashed line = full cache at that precision",
    data: { heading: "Accuracy against budget", src: "figures/core_accuracy_vs_budget.png", maxH: 400 },
  },
  {
    id: "paired", seconds: 28, chapter: C.results, kind: "table",
    narration:
      "But means alone are not evidence. Every arm sees the same prompts, so we take the difference per prompt and report a confidence interval on that. Prompt difficulty cancels. Quotas beat SnapKV by point five two, plus or minus point one five. They beat V A T P by point seven six. And critically, they beat multipliers by point four four, while multipliers beat SnapKV by only point zero eight. A star marks an interval that excludes zero.",
    caption: "paired per-prompt differences · 95% confidence intervals · ★ = excludes zero",
    data: {
      heading: "Paired comparisons at a 30% budget",
      head: ["comparison", "difference in answers"],
      rows: [
        ["quotas vs SnapKV", "+0.520 ± 0.151  ★"],
        ["quotas vs VATP", "+0.760 ± 0.120  ★"],
        ["quotas vs H2O", "+0.760 ± 0.120  ★"],
        ["quotas vs multipliers", "+0.440 ± 0.160  ★"],
        ["multipliers vs SnapKV", "+0.080 ± 0.094"],
      ],
      widths: [2, 1],
      highlight: 3,
      after: "the last two rows are the result: reserving budget works, reweighting scores barely does",
    },
  },
  {
    id: "inversion", seconds: 22, chapter: C.results, kind: "grouped",
    narration:
      "And here is the mechanism in one picture. SnapKV at a thirty percent budget keeps thirty three and a half percent of delimiters and twenty three point eight percent of values. Quotas keep nineteen percent of delimiters and sixty percent of values. Zero keys — the paper's allocation gives keys nothing, and the data says that is correct. The profile is completely inverted.",
    caption: "measured retention per role at a 30% budget",
    data: {
      heading: "The mechanism, in one picture",
      groups: [
        { name: "SnapKV", bars: [["delimiter", 0.335], ["key", 0.270], ["value", 0.238]] },
        { name: "Role quotas", accent: true, bars: [["delimiter", 0.188], ["key", 0.0], ["value", 0.600]] },
      ],
    },
  },
  {
    id: "rolefig", seconds: 11, chapter: C.results, kind: "figure",
    narration:
      "The same measurement across every arm we ran, with the key over value ratio printed above each one. Quotas are the only arm where that ratio is exactly zero.",
    caption: "every arm · K/V retention ratio printed above each group",
    data: { heading: "Role retention across all arms", src: "figures/core_role_retention.png", maxH: 520 },
  },
  {
    id: "quanttable", seconds: 24, chapter: C.results, kind: "table",
    narration:
      "Now the second axis. Same prompts, same eviction decision, only the storage precision changes. Full precision quotas at thirty percent answer point seven six, at three and a third times smaller. In four bit, point six eight at nine and a half times smaller. In two bit, point three six. So four bit costs almost nothing, and two bit costs half the answers.",
    caption: "same eviction decision in every row · only storage precision differs",
    data: {
      heading: "What each precision costs, and buys",
      head: ["arm", "budget", "precision", "answers", "memory"],
      rows: [
        ["full cache", "100%", "fp16", "0.840", "1.00×"],
        ["full cache", "100%", "INT4", "0.880", "3.19×"],
        ["full cache", "100%", "INT2", "0.680", "5.18×"],
        ["role quotas", "30%", "fp16", "0.760", "3.33×"],
        ["role quotas", "30%", "INT4", "0.680", "9.45×"],
        ["role quotas", "30%", "INT2", "0.360", "14.00×"],
      ],
      highlight: 4,
    },
  },
  {
    id: "quantpaired", seconds: 23, chapter: C.results, kind: "table",
    narration:
      "Paired against the same arm at full precision, the picture is unambiguous. Four bit on a full cache costs minus point zero zero four, plus or minus point zero zero seven — an interval straddling zero. Four bit on quotas at thirty percent, the same. Two bit costs point two six four, plus or minus point zero nine. Four bit is free. Two bit is not.",
    caption: "answer loss, quantized minus fp16, paired per prompt · above zero means it hurt",
    data: {
      heading: "The cost of quantizing, paired",
      head: ["arm", "budget", "INT4", "INT2"],
      rows: [
        ["full cache", "100%", "−0.004 ± 0.007", "+0.102 ± 0.043"],
        ["role quotas", "20%", "−0.022 ± 0.020", "+0.343 ± 0.133"],
        ["role quotas", "30%", "−0.004 ± 0.027", "+0.264 ± 0.090"],
        ["role multipliers", "30%", "+0.002 ± 0.026", "+0.340 ± 0.116"],
      ],
      highlight: 2,
      after: "every INT4 interval straddles zero · no INT2 interval does",
    },
  },
  {
    id: "pareto", seconds: 11, chapter: C.results, kind: "figure",
    narration:
      "Plotted as quality against memory. A point is only interesting if nothing sits above and to the right of it. And this is where our own mixed precision idea dies.",
    caption: "quality against memory — only the upper-right frontier matters",
    data: { heading: "The quality–memory frontier", src: "figures/core_quality_vs_memory.png", maxH: 520 },
  },
  {
    id: "mixedfail", seconds: 24, chapter: C.results, kind: "statement",
    narration:
      "Protecting delimiters at full precision does help a little. Two bit goes from point two zero to point two four. But delimiters are thirty to fifty percent of these documents, so compression falls from eighteen point three times to ten point four. Plain four bit beats it on both axes at once. The idea fails, and we report it — because a negative result we predicted and measured is worth more than a positive one we went looking for.",
    caption: "int4+delim and int2+delim — the idea does not survive its own Pareto test",
    data: {
      heading: "Our mixed-precision idea fails",
      body: ["Protecting delimiters lifts INT2 from 0.200 to 0.240 answers — a real improvement."],
      note: { tone: "bad", title: "But", text: "Delimiters are 30–50% of these documents, so compression drops from 18.3× to 10.4×. Plain INT4 gives more accuracy AND more compression. Mixed precision is dominated on both axes, so it is not worth adopting." },
    },
  },
  {
    id: "densityplot", seconds: 25, chapter: C.results, kind: "scatter",
    narration:
      "Now the hypothesis the whole project rests on. Does the benefit grow with how structured the document is? Across eight formats the correlation is zero point seven two. On X M L and JSON, the two densest text formats, the gain is over point three. On C S V, the least structured, the gain is minus point zero two — it vanishes entirely, exactly where the premise says it should stop applying.",
    caption: "quota − SnapKV retention gain against delimiter density, 8 formats",
    data: { heading: "Does the benefit track structure?" },
  },
  {
    id: "densityclaim", seconds: 18, chapter: C.results, kind: "statement",
    narration:
      "That last part matters more than the correlation itself. A result that works everywhere is hard to distinguish from a bug. This one makes a specific prediction — that it should stop helping on unstructured text — and that prediction is visible in the data. It could have failed in a particular place. It did not.",
    caption: "r = 0.72 · Spearman ρ = 0.76 · and it vanishes exactly where predicted",
    data: {
      heading: "Why this is the strongest result",
      body: ["A method that helps everywhere is hard to distinguish from a measurement artefact."],
      note: { tone: "good", title: "This one predicts its own failure", text: "The hypothesis says the benefit should disappear on unstructured text. On csv — the least structured format tested — it does: −0.022. A prediction that could have failed visibly, and did not." },
    },
  },
  {
    id: "probecost", seconds: 18, chapter: C.results, kind: "table",
    narration:
      "Now the honest part about deployment. Everything so far used ground truth labels. Swap in the probe and the gain shrinks substantially. Quotas at twenty percent drop from point four two with oracle labels to point one zero with predicted ones — despite a macro F one of point nine three.",
    caption: "the same cells, with roles predicted instead of known",
    data: {
      heading: "What the probe costs",
      head: ["arm", "budget", "oracle", "probe", "cost"],
      rows: [
        ["role quotas", "10%", "0.060", "0.020", "−0.040"],
        ["role quotas", "20%", "0.420", "0.100", "−0.320"],
        ["role multipliers", "10%", "0.000", "0.000", "0.000"],
        ["role multipliers", "20%", "0.120", "0.000", "−0.120"],
      ],
      highlight: 1,
      after: "label quality, not the allocation policy, is the binding constraint",
    },
  },
  {
    id: "probelesson", seconds: 19, chapter: C.results, kind: "statement",
    narration:
      "Think about why. An answer is ten tokens. If the probe misclassifies even one of them as a delimiter, that token loses its reserved slot and the answer breaks. Ninety three percent token accuracy is not ninety three percent answer accuracy — the errors compound across the span. That is where the remaining work is.",
    caption: "token accuracy does not translate to answer accuracy across a 10-token span",
    data: {
      heading: "Why 93% is not enough",
      body: ["An answer is ten tokens. One of them misclassified as a delimiter loses its reserved slot, and the answer breaks."],
      note: { tone: "neutral", title: "Where the next work is", text: "The margin sweep already trades value precision for recall at inference with no retraining — at margin 2.0, value recall reaches 0.9957. Tuning that, not the allocator, is the obvious next step." },
    },
  },
  {
    id: "biasmeasure", seconds: 25, chapter: C.results, kind: "table",
    narration:
      "Finally, the measurement that did not go as planned. The whole premise says delimiters attract disproportionate attention. So we measured it, exposure normalised, with attention sinks excluded. On Qwen, one point four three times. On Phi three JSON, one point one three. On an H T M L table, nought point eight — below one. Delimiters there receive less attention than values, not more.",
    caption: "exposure-normalised delimiter/value attention ratio · sinks excluded",
    data: {
      heading: "Testing our own premise",
      head: ["model and format", "raw", "exposure-normalised", "delimiter fraction"],
      rows: [
        ["Qwen2.5-0.5B · json", "1.86×", "1.43×", "0.39"],
        ["Phi-3 · csv", "1.45×", "1.46×", "0.12"],
        ["Phi-3 · json", "1.17×", "1.13×", "0.43"],
        ["Phi-3 · xml", "1.03×", "1.06×", "0.37"],
        ["Phi-3 · html_table", "0.78×", "0.80×", "0.50"],
      ],
      widths: [2, 1, 1.4, 1.3],
      highlight: 4,
    },
  },
  {
    id: "surprise", seconds: 14, chapter: C.results, kind: "statement",
    narration:
      "Look at the direction. As delimiter density goes up, the attention bias goes down. That is the exact opposite of what the premise predicts. The premise did not replicate on this model, and we are not going to hide that.",
    caption: "the bias falls as structure rises — the opposite of the prediction",
    data: {
      heading: "The premise did not replicate",
      body: ["As delimiter density rises from 0.12 to 0.50, the measured attention bias falls from 1.46× to 0.80×."],
      note: { tone: "bad", title: "Stated plainly", text: "Delimiters on Phi-3 are not over-attended per token. The mechanism proposed in the literature — and in our own Week 3 and Week 4 reports — is not what is happening here." },
    },
  },
  {
    id: "realmech", seconds: 38, chapter: C.results, kind: "steps",
    narration:
      "So why does the method work? Here is the explanation the evidence actually supports, and it is a better one. Delimiters are not individually over attended. But a denser document simply contains more of them. A policy ranking every token on one scale therefore spends a larger share of a fixed budget on structure as density rises — not because each delimiter scores highly, but because there are so many competing. A quota caps that share structurally, regardless of any attention bias. And this explains the earlier result: multipliers exist to correct a per token bias that is largely absent, which is why they barely help, while quotas address the share of budget problem that is genuinely there.",
    caption: "the mechanism the evidence supports — share of budget, not per-token bias",
    data: {
      heading: "What is actually happening",
      step: 26,
      steps: [
        { label: "Delimiters are not individually over-attended", expr: "1.13× on json  ·  0.80× on html_table" },
        { label: "But a denser document simply contains more of them", expr: "12% of csv  ·  48% of html_table" },
        { label: "A single-scale ranking spends budget in proportion to how many compete", note: "not because each scores highly — because there are so many" },
        { label: "A quota caps that share structurally", note: "independently of any attention bias" },
        { label: "Which is why quotas help (+0.440) and multipliers barely do (+0.080)", note: "multipliers correct a bias that is largely absent" },
      ],
    },
  },

  // ============================================================= close
  {
    id: "conclusions", seconds: 26, chapter: C.close, kind: "steps",
    narration:
      "To summarise. Role conditional eviction beats role blind eviction on structured prompts. The mechanism is budget reservation, not score reweighting. The gain composes with four bit storage but not two bit. The benefit scales with schema density and vanishes where the premise stops applying. The premise in the literature does not hold on this model, and the method works anyway for a reason we can measure. And protecting delimiter precision is not worth it.",
    caption: "six findings, each with a paired interval behind it",
    data: {
      heading: "What we found",
      step: 18,
      steps: [
        { label: "Role-conditional eviction beats role-blind eviction", expr: "+0.520 ± 0.151 over SnapKV at a 30% budget" },
        { label: "The mechanism is budget reservation, not score reweighting", expr: "quotas +0.440 over multipliers; multipliers only +0.080 over SnapKV" },
        { label: "The gain composes with INT4, but not INT2", expr: "13.08× less memory at a 20% budget, free" },
        { label: "The benefit scales with schema density", expr: "r = 0.72, and it vanishes on csv" },
        { label: "The literature's premise does not hold here — the method works anyway", expr: "for a different, measured reason" },
        { label: "Protecting delimiter precision is not worthwhile", expr: "plain INT4 dominates it on both axes" },
      ],
    },
  },
  {
    id: "limits", seconds: 18, chapter: C.close, kind: "steps",
    narration:
      "And the limitations, stated before anyone has to ask. Every headline number comes from one model. The data is synthetic. The probe, not the policy, is the binding constraint on a deployable system. And prompt length was capped at eighteen hundred tokens by Phi three's sliding window.",
    caption: "stated before they are asked",
    data: {
      heading: "Limitations",
      steps: [
        { label: "One model for every headline number", note: "Phi-3-mini was the largest ungated model that fits a single free T4 with eager attention" },
        { label: "Synthetic data", note: "necessary for ground-truth roles and controlled density — but not a public benchmark" },
        { label: "Probe quality is the binding constraint", note: "the deployable pipeline loses most of the oracle gain at tight budgets" },
        { label: "Prompt length capped at 1,800 tokens", note: "by Phi-3's 2,047-token sliding window" },
      ],
    },
  },
  {
    id: "future", seconds: 19, chapter: C.close, kind: "steps",
    narration:
      "Which gives a clear next list. Replicate on Llama three point one eight B, which is where the base paper reports the largest effect and where the weak bias finding should be retested. Validate on a real benchmark. Improve the probe. And test it on prose, where by its own logic the method should do nothing at all.",
    caption: "four next steps, in order of what each would settle",
    data: {
      heading: "What comes next",
      steps: [
        { label: "Replicate on Llama-3.1-8B-Instruct", note: "the base paper's own model — a config for it already exists in the repo" },
        { label: "Validate on InfiniteBench key-value retrieval", note: "removes the synthetic-data exposure" },
        { label: "Improve the probe", note: "the results show this, not the allocator, is the limit" },
        { label: "Test on prose", note: "where delimiter density approaches zero and the method should, by its own logic, do nothing" },
      ],
    },
  },
  {
    id: "repro", seconds: 15, chapter: C.close, kind: "table",
    narration:
      "Everything here is reproducible. Three thousand six hundred and thirty rows in one results file. Every number in the report derived from it by script. Five hundred and fifty two tests passing. No figure was transcribed by hand.",
    caption: "no number in the report or this video was typed by hand",
    data: {
      heading: "Reproducibility",
      head: ["artifact", "path"],
      rows: [
        ["Results, 3,630 rows", "results/ablation_Phi-3-mini-4k-instruct.jsonl"],
        ["Every reported number", "scripts/report_numbers.py"],
        ["Figures", "scripts/plot_results.py"],
        ["GPU run", "notebooks/RC_QuantKV_finish.ipynb"],
        ["Tests", "pytest tests/ — 552 passing"],
        ["This video", "video/src/script.ts"],
      ],
      widths: [1, 1.7],
    },
  },
];

export const TOTAL_SECONDS = SCENES.reduce((a, s) => a + s.seconds, 0);
export const TOTAL_FRAMES = Math.round(TOTAL_SECONDS * FPS);
