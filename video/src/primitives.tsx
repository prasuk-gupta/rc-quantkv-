import React from "react";
import { Img, staticFile, useCurrentFrame } from "remotion";
import { COLORS, FONT, easeOut, stagger } from "./theme";

// --------------------------------------------------------------------- chrome

/** Page furniture shared by every slide: rules, chapter, slide number. */
export const Slide: React.FC<{
  chapter?: string;
  n?: number;
  total?: number;
  children: React.ReactNode;
}> = ({ chapter = "", n, total, children }) => (
  <div
    style={{
      width: "100%",
      height: "100%",
      background: COLORS.paper,
      padding: "76px 104px 196px",
      boxSizing: "border-box",
      display: "flex",
      flexDirection: "column",
      position: "relative",
    }}
  >
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 10 }}>
      <div style={{ fontFamily: FONT.sans, fontSize: 21, letterSpacing: 2.4, textTransform: "uppercase", color: COLORS.muted }}>
        {chapter}
      </div>
      {n !== undefined && (
        <div style={{ fontFamily: FONT.mono, fontSize: 19, color: COLORS.muted }}>
          {n} / {total}
        </div>
      )}
    </div>
    <div style={{ height: 1, background: COLORS.rule, marginBottom: 40 }} />
    {/* Centred, so a short slide does not sit in the top third with a void beneath it. */}
    <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center", minHeight: 0 }}>
      {children}
    </div>
  </div>
);

export const Heading: React.FC<{ children: React.ReactNode; size?: number; color?: string }> = ({
  children,
  size = 60,
  color = COLORS.ink,
}) => {
  const frame = useCurrentFrame();
  const a = easeOut(frame / 15);
  return (
    <div
      style={{
        fontFamily: FONT.serif,
        fontSize: size,
        fontWeight: 700,
        color,
        lineHeight: 1.14,
        letterSpacing: -0.5,
        marginBottom: 30,
        opacity: a,
        transform: `translateY(${(1 - a) * 12}px)`,
        maxWidth: 1660,
      }}
    >
      {children}
    </div>
  );
};

export const Body: React.FC<{ children: React.ReactNode; delay?: number; size?: number; color?: string }> = ({
  children,
  delay = 8,
  size = 33,
  color = COLORS.soft,
}) => {
  const frame = useCurrentFrame();
  const a = easeOut((frame - delay) / 16);
  return (
    <div
      style={{
        fontFamily: FONT.serif,
        fontSize: size,
        lineHeight: 1.52,
        color,
        maxWidth: 1560,
        marginBottom: 20,
        opacity: a,
        transform: `translateY(${(1 - a) * 8}px)`,
      }}
    >
      {children}
    </div>
  );
};

// --------------------------------------------------------------------- blocks

/** A boxed formula with an optional list of what each symbol means. */
export const Formula: React.FC<{
  lines: string[];
  symbols?: [string, string][];
  delay?: number;
}> = ({ lines, symbols = [], delay = 10 }) => {
  const frame = useCurrentFrame();
  const a = easeOut((frame - delay) / 18);
  return (
    <div style={{ opacity: a, transform: `translateY(${(1 - a) * 10}px)` }}>
      <div
        style={{
          background: COLORS.panel,
          border: `1px solid ${COLORS.panelEdge}`,
          borderLeft: `4px solid ${COLORS.accent}`,
          padding: "28px 36px",
          display: "inline-block",
          minWidth: 760,
        }}
      >
        {lines.map((l, i) => (
          <div
            key={i}
            style={{
              fontFamily: FONT.mono,
              fontSize: 36,
              color: COLORS.ink,
              lineHeight: 1.65,
              whiteSpace: "pre",
            }}
          >
            {l}
          </div>
        ))}
      </div>
      {symbols.length > 0 && (
        <div style={{ marginTop: 26, display: "flex", flexWrap: "wrap", gap: "14px 56px", maxWidth: 1620 }}>
          {symbols.map(([sym, mean], i) => (
            <div key={sym} style={{ display: "flex", gap: 14, opacity: stagger(frame - delay - 14, i, 4, 12) }}>
              <span style={{ fontFamily: FONT.mono, fontSize: 28, color: COLORS.accent, minWidth: 54 }}>{sym}</span>
              <span style={{ fontFamily: FONT.serif, fontSize: 27, color: COLORS.soft }}>{mean}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

/** Numbered steps that appear one at a time -- for working an algorithm through. */
export const Steps: React.FC<{
  steps: { label: string; expr?: string; note?: string }[];
  delay?: number;
  step?: number;
}> = ({ steps, delay = 10, step = 22 }) => {
  const frame = useCurrentFrame();
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {steps.map((s, i) => {
        const a = easeOut((frame - delay - i * step) / 16);
        return (
          <div
            key={i}
            style={{
              display: "flex",
              gap: 24,
              alignItems: "baseline",
              opacity: a,
              transform: `translateX(${(1 - a) * -14}px)`,
            }}
          >
            <div
              style={{
                fontFamily: FONT.mono,
                fontSize: 22,
                color: COLORS.panel,
                background: COLORS.accent,
                width: 34,
                height: 34,
                borderRadius: 17,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flexShrink: 0,
              }}
            >
              {i + 1}
            </div>
            <div>
              <div style={{ fontFamily: FONT.serif, fontSize: 31, color: COLORS.ink }}>{s.label}</div>
              {s.expr && (
                <div style={{ fontFamily: FONT.mono, fontSize: 28, color: COLORS.accent, marginTop: 6 }}>{s.expr}</div>
              )}
              {s.note && (
                <div style={{ fontFamily: FONT.serif, fontSize: 25, color: COLORS.muted, marginTop: 4, fontStyle: "italic" }}>
                  {s.note}
                </div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
};

/** A real figure from figures/, with its caption. */
export const Figure: React.FC<{ src: string; caption?: string; maxH?: number; delay?: number }> = ({
  src,
  caption,
  maxH = 620,
  delay = 8,
}) => {
  const frame = useCurrentFrame();
  const a = easeOut((frame - delay) / 20);
  return (
    <div style={{ opacity: a, transform: `scale(${0.985 + a * 0.015})`, transformOrigin: "top center" }}>
      <div
        style={{
          background: COLORS.panel,
          border: `1px solid ${COLORS.panelEdge}`,
          padding: 18,
          display: "inline-block",
          maxWidth: 1700,
        }}
      >
        <Img src={staticFile(src)} style={{ maxHeight: maxH, maxWidth: 1660, objectFit: "contain", display: "block" }} />
      </div>
      {caption && (
        <div style={{ fontFamily: FONT.serif, fontSize: 25, fontStyle: "italic", color: COLORS.muted, marginTop: 14, maxWidth: 1620 }}>
          {caption}
        </div>
      )}
    </div>
  );
};

/** A data table. `highlight` marks a row index to tint. */
export const Table: React.FC<{
  head: string[];
  rows: (string | number)[][];
  delay?: number;
  highlight?: number;
  widths?: number[];
  size?: number;
}> = ({ head, rows, delay = 10, highlight, widths, size = 28 }) => {
  const frame = useCurrentFrame();
  const col = (i: number) => (widths ? `${widths[i]}fr` : "1fr");
  const grid = head.map((_, i) => col(i)).join(" ");
  return (
    <div style={{ display: "inline-block", minWidth: 1100 }}>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: grid,
          borderBottom: `2px solid ${COLORS.ink}`,
          paddingBottom: 10,
          marginBottom: 4,
          opacity: easeOut((frame - delay) / 14),
        }}
      >
        {head.map((h, i) => (
          <div
            key={i}
            style={{
              fontFamily: FONT.sans,
              fontSize: size - 4,
              fontWeight: 600,
              color: COLORS.ink,
              textAlign: i === 0 ? "left" : "right",
              paddingRight: i === 0 ? 0 : 18,
            }}
          >
            {h}
          </div>
        ))}
      </div>
      {rows.map((r, ri) => (
        <div
          key={ri}
          style={{
            display: "grid",
            gridTemplateColumns: grid,
            padding: "9px 0",
            borderBottom: `1px solid ${COLORS.rule}`,
            background: highlight === ri ? COLORS.tintGood : undefined,
            opacity: stagger(frame - delay - 10, ri, 4, 12),
          }}
        >
          {r.map((c, ci) => (
            <div
              key={ci}
              style={{
                fontFamily: ci === 0 ? FONT.serif : FONT.mono,
                fontSize: size,
                color: highlight === ri && ci > 0 ? COLORS.value : COLORS.soft,
                fontWeight: highlight === ri ? 700 : 400,
                textAlign: ci === 0 ? "left" : "right",
                paddingRight: ci === 0 ? 0 : 18,
                fontVariantNumeric: "tabular-nums",
              }}
            >
              {c}
            </div>
          ))}
        </div>
      ))}
    </div>
  );
};

/** Horizontal bars, one per row. */
export const Bars: React.FC<{
  rows: { label: string; value: number; display?: string; color?: string }[];
  max?: number;
  width?: number;
  delay?: number;
  labelW?: number;
}> = ({ rows, max, width = 940, delay = 10, labelW = 300 }) => {
  const frame = useCurrentFrame();
  const top = max ?? Math.max(...rows.map((r) => r.value));
  return (
    <div>
      {rows.map((r, i) => {
        const g = easeOut((frame - delay - i * 5) / 20);
        return (
          <div key={r.label} style={{ display: "flex", alignItems: "center", gap: 20, marginBottom: 13 }}>
            <div style={{ width: labelW, textAlign: "right", fontFamily: FONT.sans, fontSize: 27, color: COLORS.soft }}>
              {r.label}
            </div>
            <div style={{ width, height: 30, background: COLORS.tintNeutral }}>
              <div style={{ width: (width * r.value * g) / top, height: 30, background: r.color ?? COLORS.accent }} />
            </div>
            <div style={{ fontFamily: FONT.mono, fontSize: 27, color: COLORS.ink, opacity: g, fontVariantNumeric: "tabular-nums" }}>
              {r.display ?? r.value.toFixed(3)}
            </div>
          </div>
        );
      })}
    </div>
  );
};

/** Grouped vertical bars -- used for the role-retention comparison. */
export const GroupedBars: React.FC<{
  groups: { name: string; color?: string; bars: { label: string; value: number; color: string }[] }[];
  height?: number;
  delay?: number;
}> = ({ groups, height = 300, delay = 10 }) => {
  const frame = useCurrentFrame();
  return (
    <div style={{ display: "flex", gap: 96 }}>
      {groups.map((g, gi) => (
        <div key={g.name}>
          <div style={{ fontFamily: FONT.sans, fontSize: 30, fontWeight: 600, color: g.color ?? COLORS.ink, marginBottom: 18 }}>
            {g.name}
          </div>
          <div style={{ display: "flex", alignItems: "flex-end", gap: 22, height }}>
            {g.bars.map((b, i) => {
              const a = easeOut((frame - delay - gi * 18 - i * 5) / 20);
              return (
                <div key={b.label} style={{ textAlign: "center" }}>
                  <div style={{ fontFamily: FONT.mono, fontSize: 24, color: COLORS.ink, marginBottom: 7, opacity: a }}>
                    {(b.value * 100).toFixed(0)}%
                  </div>
                  <div style={{ width: 88, height: (height - 50) * b.value * a, background: b.color }} />
                  <div style={{ fontFamily: FONT.sans, fontSize: 21, color: COLORS.muted, marginTop: 9 }}>{b.label}</div>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
};

// --------------------------------------------------------------------- tokens

export type ChipRole = "delim" | "key" | "value" | "none";

export const Chip: React.FC<{
  text: string;
  role?: ChipRole;
  dim?: boolean;
  ring?: boolean;
  index?: number;
  delay?: number;
  size?: number;
}> = ({ text, role = "none", dim, ring, index = 0, delay = 0, size = 28 }) => {
  const frame = useCurrentFrame();
  const a = stagger(frame - delay, index, 1.3, 10);
  const colour =
    role === "delim" ? COLORS.delim : role === "key" ? COLORS.key : role === "value" ? COLORS.value : COLORS.muted;
  return (
    <span
      style={{
        display: "inline-block",
        padding: `${size * 0.2}px ${size * 0.42}px`,
        margin: 3.5,
        background: dim ? COLORS.paper : COLORS.panel,
        border: `2px solid ${dim ? COLORS.rule : colour}`,
        color: dim ? COLORS.rule : COLORS.ink,
        fontFamily: FONT.mono,
        fontSize: size,
        opacity: Math.max(0, a) * (dim ? 0.5 : 1),
        transform: `translateY(${(1 - a) * 8}px)`,
        boxShadow: ring ? `0 0 0 3px ${COLORS.bad}` : undefined,
        textDecoration: dim ? "line-through" : undefined,
      }}
    >
      {text}
    </span>
  );
};

/** A tinted note box. */
export const Note: React.FC<{ title?: string; children: React.ReactNode; tone?: "good" | "bad" | "neutral"; delay?: number }> = ({
  title,
  children,
  tone = "neutral",
  delay = 10,
}) => {
  const frame = useCurrentFrame();
  const a = easeOut((frame - delay) / 18);
  const bg = tone === "good" ? COLORS.tintGood : tone === "bad" ? COLORS.tintBad : COLORS.tintNeutral;
  const edge = tone === "good" ? COLORS.value : tone === "bad" ? COLORS.bad : COLORS.muted;
  return (
    <div
      style={{
        background: bg,
        borderLeft: `4px solid ${edge}`,
        padding: "22px 30px",
        maxWidth: 1620,
        opacity: a,
        transform: `translateY(${(1 - a) * 10}px)`,
      }}
    >
      {title && (
        <div style={{ fontFamily: FONT.sans, fontSize: 25, fontWeight: 700, color: edge, marginBottom: 8, letterSpacing: 0.3 }}>
          {title}
        </div>
      )}
      <div style={{ fontFamily: FONT.serif, fontSize: 30, lineHeight: 1.45, color: COLORS.ink }}>{children}</div>
    </div>
  );
};

/** Two side-by-side panels. */
export const TwoCol: React.FC<{
  left: React.ReactNode;
  right: React.ReactNode;
  leftTitle?: string;
  rightTitle?: string;
  rightAccent?: boolean;
  delay?: number;
}> = ({ left, right, leftTitle, rightTitle, rightAccent, delay = 10 }) => {
  const frame = useCurrentFrame();
  const a1 = easeOut((frame - delay) / 18);
  const a2 = easeOut((frame - delay - 18) / 18);
  const panel = (title: string | undefined, body: React.ReactNode, a: number, accent: boolean) => (
    <div
      style={{
        flex: 1,
        background: COLORS.panel,
        border: `1px solid ${accent ? COLORS.value : COLORS.panelEdge}`,
        borderTop: `3px solid ${accent ? COLORS.value : COLORS.muted}`,
        padding: "30px 34px",
        opacity: a,
        transform: `translateY(${(1 - a) * 14}px)`,
      }}
    >
      {title && (
        <div style={{ fontFamily: FONT.sans, fontSize: 31, fontWeight: 700, color: accent ? COLORS.value : COLORS.ink, marginBottom: 16 }}>
          {title}
        </div>
      )}
      <div style={{ fontFamily: FONT.serif, fontSize: 28, lineHeight: 1.45, color: COLORS.soft }}>{body}</div>
    </div>
  );
  return (
    <div style={{ display: "flex", gap: 40, alignItems: "stretch" }}>
      {panel(leftTitle, left, a1, false)}
      {panel(rightTitle, right, a2, !!rightAccent)}
    </div>
  );
};
