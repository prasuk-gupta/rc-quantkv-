/**
 * Synthesise one narration clip per scene, then check each clip fits its scene.
 *
 * Voices: the modern OneCore voices (Mark, Ravi, Heera) are only reachable through
 * WinRT, which speak-onecore.ps1 wraps. The legacy System.Speech voices ("… Desktop")
 * are flatter; they are the fallback if WinRT fails.
 *
 *     node scripts/make-narration.mjs
 *     node scripts/make-narration.mjs --voice "Microsoft Ravi" --rate 1.12
 *     node scripts/make-narration.mjs --autofit        # rewrite scene durations to fit
 *     node scripts/make-narration.mjs --only probe,kivi
 *
 * --autofit is the one to use after editing script.ts: it sets every scene's
 * `seconds` to its spoken length plus PAD, so there is no dead air and no clipping.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(HERE, "..");
const OUT = path.join(ROOT, "public", "narration");
const SCRIPT = path.join(ROOT, "src", "script.ts");

/** Seconds of silence left after the narration ends, so slides do not cut dead. */
const PAD = 1.6;

const argv = process.argv.slice(2);
const flag = (n) => argv.includes(`--${n}`);
const argOf = (n, d) => {
  const i = argv.indexOf(`--${n}`);
  return i >= 0 && argv[i + 1] ? argv[i + 1] : d;
};

const VOICE = argOf("voice", "Microsoft Mark");
const RATE = argOf("rate", "1.06");
const ONLY = argOf("only", null)?.split(",").map((s) => s.trim());
const AUTOFIT = flag("autofit");

// --------------------------------------------------------------- parse scenes
const src = fs.readFileSync(SCRIPT, "utf8");
const scenes = [];
const re = /\{\s*id:\s*"([A-Za-z0-9_]+)",\s*seconds:\s*(\d+)[\s\S]*?narration:\s*((?:"(?:[^"\\]|\\.)*"\s*\+?\s*)+),/g;
for (const m of src.matchAll(re)) {
  const text = [...m[3].matchAll(/"((?:[^"\\]|\\.)*)"/g)]
    .map((s) => s[1].replace(/\\"/g, '"').replace(/\\\\/g, "\\"))
    .join("");
  scenes.push({ id: m[1], seconds: Number(m[2]), text });
}
if (!scenes.length) {
  console.error("No scenes parsed from src/script.ts — has its shape changed?");
  process.exit(1);
}

// --------------------------------------------------------------- synthesis
fs.mkdirSync(OUT, { recursive: true });

const psFile = (args) =>
  execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
    "-File", path.join(HERE, "speak-onecore.ps1"), ...args],
    { encoding: "utf8", maxBuffer: 1 << 26 });

const psInline = (script) =>
  execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", script],
    { encoding: "utf8", maxBuffer: 1 << 26 });

const legacy = (text, file) => {
  const esc = (s) => s.replace(/'/g, "''");
  psInline(
    `Add-Type -AssemblyName System.Speech
     $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
     $s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 0
     $s.SetOutputToWaveFile('${esc(file)}'); $s.Speak('${esc(text)}'); $s.Dispose()`
  );
};

/** Seconds of audio in a PCM wav, by walking its chunk list. */
const wavSeconds = (file) => {
  const b = fs.readFileSync(file);
  const byteRate = b.readUInt32LE(28);
  let off = 12;
  while (off + 8 <= b.length) {
    const id = b.toString("ascii", off, off + 4);
    const size = b.readUInt32LE(off + 4);
    if (id === "data") return size / byteRate;
    off += 8 + size + (size % 2);
  }
  return 0;
};

let usedFallback = false;
const results = [];

for (const [i, scene] of scenes.entries()) {
  const file = path.join(OUT, `${scene.id}.wav`);
  const skip = ONLY && !ONLY.includes(scene.id);
  if (skip && fs.existsSync(file)) {
    results.push({ ...scene, spoken: wavSeconds(file), skipped: true });
    continue;
  }
  try {
    psFile(["-Text", scene.text, "-Out", file, "-Voice", VOICE, "-Rate", RATE]);
  } catch {
    legacy(scene.text, file);
    usedFallback = true;
  }
  results.push({ ...scene, spoken: wavSeconds(file) });
  process.stdout.write(`\r  synthesised ${i + 1}/${scenes.length}   `);
}
process.stdout.write("\r" + " ".repeat(40) + "\r");

// --------------------------------------------------------------- autofit
if (AUTOFIT) {
  const lines = fs.readFileSync(SCRIPT, "utf8").split(/\r?\n/);
  const want = new Map(results.map((r) => [r.id, Math.max(6, Math.ceil(r.spoken + PAD))]));
  let n = 0;
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(\s*id: ")([A-Za-z0-9_]+)(", seconds: )(\d+)/);
    if (m && want.has(m[2])) {
      lines[i] = lines[i].replace(/seconds: \d+/, `seconds: ${want.get(m[2])}`);
      n++;
    }
  }
  fs.writeFileSync(SCRIPT, lines.join("\n"));
  console.log(`autofit: rewrote ${n} scene durations to spoken length + ${PAD}s\n`);
  for (const r of results) r.seconds = want.get(r.id);
}

// --------------------------------------------------------------- report
console.log(`voice "${VOICE}", rate ${RATE}${usedFallback ? "   (some clips fell back to System.Speech)" : ""}\n`);
console.log("scene              scene_s  spoken_s  headroom");
console.log("-".repeat(52));
let worst = Infinity;
for (const r of results) {
  const head = r.seconds - r.spoken;
  worst = Math.min(worst, head);
  const flag = head < 0 ? "  <-- TOO LONG" : head < 0.6 ? "  <-- tight" : "";
  console.log(
    `${r.id.padEnd(18)}${String(r.seconds).padStart(7)}${r.spoken.toFixed(1).padStart(10)}` +
    `${head.toFixed(1).padStart(10)}${flag}`
  );
}
const total = results.reduce((a, r) => a + r.seconds, 0);
console.log("-".repeat(52));
console.log(`${results.length} scenes · ${Math.floor(total / 60)}m ${total % 60}s`);

fs.writeFileSync(
  path.join(ROOT, "src", "narration-manifest.json"),
  JSON.stringify(
    { narration: results.map((r) => r.id), music: fs.existsSync(path.join(ROOT, "public/music/bed.wav")) },
    null, 2
  ) + "\n"
);

if (worst < 0) {
  console.log("\nSome narration overruns its scene. Re-run with --autofit, or shorten the text.");
  process.exit(2);
}
console.log("\nnarration-manifest.json written.");
