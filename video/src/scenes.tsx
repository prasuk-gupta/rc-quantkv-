import React from "react";
import { useCurrentFrame } from "remotion";
import { COLORS, FONT, easeOut, stagger } from "./theme";
import {
  Bars, Body, Chip, ChipRole, Figure, Formula, GroupedBars, Heading, Note, Slide, Steps, Table, TwoCol,
} from "./primitives";
import { Scene } from "./script";

// The eight formats, measured. x = delimiter token fraction, y = quota minus SnapKV
// needle retention at a 20% budget. Straight from figures/week4/numbers_phi3.json.
const BY_FORMAT: [string, number, number][] = [
  ["csv", 0.119, -0.022],
  ["logfmt", 0.121, 0.098],
  ["json_compact", 0.176, 0.168],
  ["markdown_table", 0.193, 0.035],
  ["yaml", 0.265, 0.238],
  ["xml", 0.365, 0.33],
  ["json", 0.401, 0.303],
  ["html_table", 0.48, 0.186],
];

// A short JSON record, hand-tokenised into (text, role) so a scene can colour it
// without running a tokenizer at render time.
const DOC: [string, ChipRole][] = [
  ["{", "delim"], ['"id"', "key"], [":", "delim"], ['"rec_41"', "value"], [",", "delim"],
  ['"owner_email"', "key"], [":", "delim"], ['"papa-5459-kilo"', "value"], [",", "delim"],
  ['"tier"', "key"], [":", "delim"], ['"gold"', "value"], ["}", "delim"],
];

const ROLE_COLOR = { delimiter: COLORS.delim, key: COLORS.key, value: COLORS.value } as const;

// --------------------------------------------------------------------- layouts

const Cover: React.FC<{ d: any }> = ({ d }) => {
  const frame = useCurrentFrame();
  const a = easeOut(frame / 24);
  const rule = easeOut((frame - 16) / 30);
  return (
    <div
      style={{
        width: "100%", height: "100%", background: COLORS.paper,
        padding: "0 120px", boxSizing: "border-box",
        display: "flex", flexDirection: "column", justifyContent: "center",
      }}
    >
      <div style={{ opacity: a, transform: `translateY(${(1 - a) * 18}px)` }}>
        <div style={{ fontFamily: FONT.serif, fontSize: 126, fontWeight: 700, color: COLORS.ink, letterSpacing: -2.5 }}>
          {d.title}
        </div>
        <div style={{ height: 3, background: COLORS.value, width: 820 * rule, margin: "30px 0 34px" }} />
        <div style={{ fontFamily: FONT.serif, fontSize: 44, color: COLORS.soft, lineHeight: 1.34, whiteSpace: "pre-line" }}>
          {d.subtitle}
        </div>
      </div>
    </div>
  );
};

const Statement: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading>{d.heading}</Heading>
    {(d.body ?? []).map((p: string, i: number) => (
      <Body key={i} delay={10 + i * 10}>{p}</Body>
    ))}
    {d.code && (
      <div
        style={{
          background: COLORS.panel, border: `1px solid ${COLORS.panelEdge}`,
          padding: "24px 30px", margin: "10px 0 26px", display: "inline-block",
        }}
      >
        {d.code.map((l: string, i: number) => (
          <div key={i} style={{ fontFamily: FONT.mono, fontSize: 27, color: COLORS.ink, lineHeight: 1.6, whiteSpace: "pre" }}>
            {l || " "}
          </div>
        ))}
      </div>
    )}
    {d.note && (
      <div style={{ marginTop: 14 }}>
        <Note tone={d.note.tone} title={d.note.title} delay={d.body ? 10 + d.body.length * 10 + 8 : 16}>
          {d.note.text}
        </Note>
      </div>
    )}
    {d.note2 && (
      <div style={{ marginTop: 22 }}>
        <Note tone={d.note2.tone} title={d.note2.title} delay={52}>{d.note2.text}</Note>
      </div>
    )}
  </>
);

const FormulaScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading>{d.heading}</Heading>
    <Formula lines={d.lines} symbols={d.symbols} delay={10} />
    {d.after && (
      <div style={{ marginTop: 26 }}>
        <Body delay={34} size={30} color={COLORS.ink}>
          <span style={{ fontFamily: FONT.mono }}>{d.after}</span>
        </Body>
      </div>
    )}
    {d.note && (
      <div style={{ marginTop: 20 }}>
        <Note tone={d.note.tone} title={d.note.title} delay={38}>{d.note.text}</Note>
      </div>
    )}
  </>
);

const StepsScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading>{d.heading}</Heading>
    <Steps steps={d.steps} delay={10} step={d.step ?? 22} />
    {d.note && (
      <div style={{ marginTop: 30 }}>
        <Note tone={d.note.tone} title={d.note.title} delay={10 + d.steps.length * (d.step ?? 22) + 6}>
          {d.note.text}
        </Note>
      </div>
    )}
  </>
);

const FigureScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading size={52}>{d.heading}</Heading>
    <Figure src={d.src} maxH={d.maxH ?? 540} delay={10} />
  </>
);

const TableScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading size={54}>{d.heading}</Heading>
    <Table head={d.head} rows={d.rows} widths={d.widths} highlight={d.highlight} delay={10} size={d.size ?? 28} />
    {d.after && (
      <div style={{ marginTop: 26 }}>
        <Body delay={10 + d.rows.length * 4 + 14} size={28} color={COLORS.muted}>{d.after}</Body>
      </div>
    )}
  </>
);

const BarsScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading>{d.heading}</Heading>
    <Bars
      rows={d.rows.map(([label, value, display]: [string, number, string]) => ({
        label, value, display, color: d.color === "delim" ? COLORS.delim : COLORS.accent,
      }))}
      max={d.max}
      delay={10}
      width={880}
      labelW={290}
    />
  </>
);

const GroupedScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading>{d.heading}</Heading>
    <GroupedBars
      delay={12}
      height={330}
      groups={d.groups.map((g: any) => ({
        name: g.name,
        color: g.accent ? COLORS.value : COLORS.ink,
        bars: g.bars.map(([label, value]: [string, number]) => ({
          label, value, color: ROLE_COLOR[label as keyof typeof ROLE_COLOR] ?? COLORS.accent,
        })),
      }))}
    />
  </>
);

const TokensScene: React.FC<{ d: any }> = ({ d }) => {
  const frame = useCurrentFrame();
  const coloured = frame > 34;
  return (
    <>
      <Heading>{d.heading}</Heading>
      <div style={{ lineHeight: 2.15, marginBottom: 38, maxWidth: 1700 }}>
        {DOC.map(([t, role], i) => (
          <Chip key={i} text={t} role={coloured ? role : "none"} index={i} size={32} />
        ))}
      </div>
      {d.legend && (
        <div style={{ display: "flex", gap: 54, opacity: easeOut((frame - 54) / 20) }}>
          {([["delimiter", COLORS.delim, "punctuation and tags"],
             ["key", COLORS.key, "field names"],
             ["value", COLORS.value, "the data itself"]] as const).map(([n, c, desc], i) => (
            <div key={n} style={{ opacity: stagger(frame - 54, i, 6, 14) }}>
              <div style={{ display: "flex", alignItems: "center", gap: 13 }}>
                <div style={{ width: 24, height: 24, background: c }} />
                <span style={{ fontFamily: FONT.sans, fontSize: 31, fontWeight: 600, color: COLORS.ink }}>{n}</span>
              </div>
              <div style={{ fontFamily: FONT.serif, fontSize: 25, color: COLORS.muted, marginTop: 7, marginLeft: 37 }}>
                {desc}
              </div>
            </div>
          ))}
        </div>
      )}
    </>
  );
};

const TwoColScene: React.FC<{ d: any }> = ({ d }) => (
  <>
    <Heading>{d.heading}</Heading>
    <TwoCol
      leftTitle={d.leftTitle} left={d.left}
      rightTitle={d.rightTitle} right={d.right}
      rightAccent={d.rightAccent} delay={10}
    />
  </>
);

const ScatterScene: React.FC<{ d: any }> = ({ d }) => {
  const frame = useCurrentFrame();
  const W = 1240, H = 400;
  const x = (v: number) => (v / 0.53) * W;
  const y = (g: number) => H - ((g + 0.07) / 0.42) * H;
  const line = easeOut((frame - 86) / 34);
  return (
    <>
      <Heading size={54}>{d.heading}</Heading>
      <div style={{ position: "relative", width: W, height: H, marginTop: 10, marginLeft: 40 }}>
        {/* zero line */}
        <div style={{ position: "absolute", left: -20, top: y(0), width: W + 20, height: 1, background: COLORS.rule }} />
        <div style={{ position: "absolute", left: -74, top: y(0) - 15, fontFamily: FONT.mono, fontSize: 22, color: COLORS.muted }}>
          0.00
        </div>
        {/* least-squares fit: slope 0.659, through (mean density 0.265, mean gain 0.167) */}
        <svg width={W} height={H} style={{ position: "absolute", inset: 0 }}>
          <line
            x1={x(0.1)} y1={y(0.659 * 0.1 - 0.0076)}
            x2={x(0.1 + 0.4 * line)} y2={y(0.659 * (0.1 + 0.4 * line) - 0.0076)}
            stroke={COLORS.accent} strokeWidth={2.5} strokeDasharray="9 8"
          />
        </svg>
        {BY_FORMAT.map(([name, d0, g], i) => {
          const a = stagger(frame - 16, i, 7, 16);
          const neg = g < 0;
          return (
            <div key={name} style={{ position: "absolute", left: x(d0) - 10, top: y(g) - 10, opacity: a, transform: `scale(${a})` }}>
              <div style={{ width: 20, height: 20, borderRadius: 10, background: neg ? COLORS.bad : COLORS.value }} />
              {/* Label sits ABOVE the dot on a paper-coloured chip: to the right it
                  collided with neighbouring labels, and the dashed fit line struck
                  through the text. */}
              <div
                style={{
                  position: "absolute", left: -4, bottom: 26, whiteSpace: "nowrap",
                  fontFamily: FONT.mono, fontSize: 21, color: neg ? COLORS.bad : COLORS.soft,
                  background: COLORS.paper, padding: "1px 6px",
                }}
              >
                {name} <span style={{ color: COLORS.muted }}>{g >= 0 ? "+" : ""}{g.toFixed(3)}</span>
              </div>
            </div>
          );
        })}
        <div style={{ position: "absolute", left: 0, bottom: -52, fontFamily: FONT.sans, fontSize: 25, color: COLORS.muted }}>
          delimiter density  →
        </div>
      </div>
      <div style={{ marginTop: 78, display: "flex", gap: 58, alignItems: "center", opacity: easeOut((frame - 126) / 24) }}>
        <div style={{ fontFamily: FONT.mono, fontSize: 46, color: COLORS.value }}>r = 0.72</div>
        <div style={{ fontFamily: FONT.serif, fontSize: 31, color: COLORS.soft }}>
          and on <span style={{ fontFamily: FONT.mono, color: COLORS.bad }}>csv</span>, the least structured format, it vanishes
        </div>
      </div>
    </>
  );
};

// --------------------------------------------------------------------- dispatch

const LAYOUTS: Record<Scene["kind"], React.FC<{ d: any }>> = {
  cover: Cover,
  statement: Statement,
  formula: FormulaScene,
  steps: StepsScene,
  figure: FigureScene,
  table: TableScene,
  bars: BarsScene,
  grouped: GroupedScene,
  tokens: TokensScene,
  twocol: TwoColScene,
  scatter: ScatterScene,
};

export const SceneView: React.FC<{ scene: Scene; index: number; total: number }> = ({ scene, index, total }) => {
  const Layout = LAYOUTS[scene.kind];
  if (!Layout) throw new Error(`no layout for kind "${scene.kind}" (scene ${scene.id})`);
  if (scene.kind === "cover") return <Layout d={scene.data ?? {}} />;
  return (
    <Slide chapter={scene.chapter} n={index + 1} total={total}>
      <Layout d={scene.data ?? {}} />
    </Slide>
  );
};
