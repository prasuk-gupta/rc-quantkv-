# RC-QuantKV explainer video

A 21-minute, 1920×1080 technical walkthrough — 61 slides, rendered with
[Remotion](https://remotion.dev). The animation is React, so every number on screen
traces to the results file rather than to a drawing tool.

```
npm install                               # once
node scripts/make-narration.mjs --autofit # speech + fit each slide to it
python ../.venv/Scripts/python.exe scripts/make_music.py
npx remotion render Walkthrough out/RC-QuantKV-Walkthrough.mp4
```

Preview with a timeline and live reload:

```
npx remotion studio
```

## Changing the video

**Everything you are likely to change is in `src/script.ts`** — the 61 scenes, their
durations, the narration and the captions. Each scene names a layout `kind`; the
layouts live in `src/scenes.tsx`.

After editing, always run:

```
node scripts/make-narration.mjs --autofit
```

`--autofit` re-synthesises the speech and then **rewrites every scene's `seconds` to
its spoken length plus 1.6 s**. That is what keeps the slides matched to the voice with
no dead air and no sentence cut off. Without `--autofit` it only reports the fit and
exits non-zero if a clip overruns.

Narrate only some scenes again with `--only probe,kivi`.

## Using your own voice instead

The Windows voices are intelligible but flat. Your own recording would be better, and
nothing in the code needs to change:

1. Record one clip per scene, named after the scene `id` — `kvcache.wav`,
   `quotawork.wav`, and so on. The ids are the first field of each entry in
   `src/script.ts`.
2. Put them in `public/narration/`, replacing the generated files.
3. **Do not run `make-narration.mjs` again** — it would overwrite them.
4. Match the slide timings to your clips by setting each scene's `seconds` to your
   clip length plus about 1.5 s, or ask for the script to be pointed at your
   recordings instead of generating its own.

## Voices

| Voice | Reachable via | Notes |
|---|---|---|
| Microsoft Mark | WinRT (`speak-onecore.ps1`) | the default here |
| Microsoft Ravi | WinRT | Indian English |
| Microsoft Heera | WinRT | Indian English |
| Microsoft Zira / David Desktop | System.Speech | flatter; the automatic fallback |

The OneCore voices are invisible to `System.Speech`, which is why synthesis goes
through `scripts/speak-onecore.ps1`. Prosody is set with SSML; note that `pitch`
rejects a bare number like `1.0` and fails the whole call, so it is omitted by default.

## Files

| Path | What |
|---|---|
| `src/script.ts` | the 61 scenes — **edit this** |
| `src/scenes.tsx` | one component per layout kind, plus the measured constants |
| `src/primitives.tsx` | `Slide`, `Heading`, `Formula`, `Steps`, `Table`, `Bars`, `Chip`, `Note` … |
| `src/theme.ts` | the paper palette; role colours match `scripts/plot_results.py` |
| `src/Walkthrough.tsx` | sequences the scenes, adds captions and audio |
| `scripts/make-narration.mjs` | synthesis, the fit check, and `--autofit` |
| `scripts/speak-onecore.ps1` | WinRT speech, for the better voices |
| `scripts/make_music.py` | the ambient bed — generated, so there is nothing to licence |
| `public/figures/` | the real figures, copied from `figures/` |

## Where the numbers come from

The constants at the top of `src/scenes.tsx` (`BY_FORMAT`) and every figure quoted in
`src/script.ts` are copied from:

- `figures/week4/numbers_phi3.json` — written by `scripts/report_numbers.py`
- `figures/eval_Phi-3-mini-4k-instruct/summary.json` — written by `scripts/plot_results.py`

They are **copied, not imported**, because Remotion bundles for the browser and reading
a 5 MB JSONL at render time would ship it inside the bundle. If the experiments are
re-run, update those constants by hand — otherwise the video will quietly keep showing
the old results.

The embedded figures in `public/figures/` are likewise copies. Re-run
`scripts/plot_results.py` and copy them across again if the results change.
