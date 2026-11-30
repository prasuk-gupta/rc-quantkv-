import React from "react";
import { AbsoluteFill, Audio, Sequence, staticFile, useCurrentFrame } from "remotion";
import { FPS, SCENES } from "./script";
import { SceneView } from "./scenes";
import { COLORS, FONT, easeOut } from "./theme";

/** Burned-in caption, pinned under the content area on every slide. */
const Caption: React.FC<{ text: string; durationInFrames: number }> = ({ text, durationInFrames }) => {
  const frame = useCurrentFrame();
  const inA = easeOut(frame / 14);
  const outA = easeOut((durationInFrames - frame) / 12);
  const a = Math.min(inA, outA, 1);
  return (
    <div style={{ position: "absolute", left: 104, right: 104, bottom: 64, opacity: a }}>
      <div style={{ height: 1, background: COLORS.rule, marginBottom: 20 }} />
      <div
        style={{
          fontFamily: FONT.sans,
          fontSize: 28,
          lineHeight: 1.4,
          color: COLORS.muted,
          whiteSpace: "pre-line",
        }}
      >
        {text}
      </div>
    </div>
  );
};

export const Walkthrough: React.FC<{ narrationIds?: string[]; music?: boolean }> = ({
  narrationIds = [],
  music = false,
}) => {
  let at = 0;
  const have = new Set(narrationIds);
  const total = SCENES.length;

  return (
    <AbsoluteFill style={{ background: COLORS.paper }}>
      {music && <Audio src={staticFile("music/bed.wav")} volume={0.085} loop />}

      {SCENES.map((scene, i) => {
        const dur = Math.round(scene.seconds * FPS);
        const from = at;
        at += dur;
        return (
          <Sequence key={scene.id} from={from} durationInFrames={dur} name={`${i + 1} ${scene.id}`}>
            <AbsoluteFill>
              <SceneView scene={scene} index={i} total={total} />
              <Caption text={scene.caption} durationInFrames={dur} />
              {have.has(scene.id) && <Audio src={staticFile(`narration/${scene.id}.wav`)} volume={1} />}
            </AbsoluteFill>
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
