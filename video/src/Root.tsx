import React from "react";
import { Composition } from "remotion";
import { FPS, HEIGHT, SCENES, TOTAL_FRAMES, WIDTH } from "./script";
import { Walkthrough } from "./Walkthrough";

// Which narration clips exist is decided at bundle time by scripts/make-narration.mjs,
// which writes this list. A scene with no clip simply plays silent.
import manifest from "./narration-manifest.json";

export const RemotionRoot: React.FC = () => (
  <Composition
    id="Walkthrough"
    component={Walkthrough}
    durationInFrames={TOTAL_FRAMES}
    fps={FPS}
    width={WIDTH}
    height={HEIGHT}
    defaultProps={{
      narrationIds: manifest.narration as string[],
      music: manifest.music as boolean,
    }}
  />
);
