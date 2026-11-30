/**
 * A printed-paper palette, not a screen one.
 *
 * Two reasons it is light. The project's real figures are matplotlib charts on white,
 * and on a dark slide each one becomes a glaring rectangle; here they sit in the page.
 * And a warm off-white with serif headings reads as a document rather than as a deck.
 *
 * The three role colours are copied from scripts/plot_results.py so a delimiter is the
 * same grey in the video, the figures and the report.
 */

export const COLORS = {
  paper: "#F6F3EE",
  panel: "#FFFFFF",
  panelEdge: "#E3DCD1",

  ink: "#1B1B18",
  soft: "#434340",
  muted: "#8B897F",
  rule: "#D6CEC1",

  // Role colours -- must match plot_results.py.
  delim: "#6B7884",
  key: "#A06C1E",
  value: "#0E7C6B",

  accent: "#1F5C8B",
  good: "#0E7C6B",
  bad: "#A6382A",

  // Tints for callout blocks.
  tintGood: "#E7F1EE",
  tintBad: "#F7EAE6",
  tintNeutral: "#EFEBE3",
} as const;

export const FONT = {
  /** Headings and body prose. Georgia ships with Windows and renders in Chrome. */
  serif: 'Georgia, "Cambria", "Times New Roman", serif',
  /** Labels, axis text, small print. */
  sans: '"Segoe UI", system-ui, sans-serif',
  /** Formulae, code, numbers in tables. */
  mono: '"Consolas", "Cascadia Mono", monospace',
} as const;

export const easeOut = (t: number) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

export const easeInOut = (t: number) => {
  const x = Math.min(1, Math.max(0, t));
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};

/** Item i of a list appears `step` frames after item i-1. */
export const stagger = (frame: number, i: number, step = 4, dur = 14) =>
  easeOut((frame - i * step) / dur);
