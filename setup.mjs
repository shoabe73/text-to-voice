// Downloads the voice model and libraries from npm into docs/. Run once: node setup.mjs
import { execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, mkdirSync, copyFileSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const app = join(dirname(fileURLToPath(import.meta.url)), "docs");
const tmp = mkdtempSync(join(tmpdir(), "voice-"));
const VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "bf_emma", "am_michael", "am_fenrir", "am_puck", "bm_george", "bm_fable"];
const SHA = "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478";
try {
  console.log("Downloading about 150 MB from npm...");
  writeFileSync(join(tmp, "package.json"), "{}");
  execSync("npm install --ignore-scripts --no-audit --no-fund --legacy-peer-deps --omit=optional kokoro-q8-shards@1.0.0 onnxruntime-web@1.31.1 kokoro-js@1.2.1 phonemizer@1.2.1 @breezystack/lamejs@1.2.7", { cwd: tmp, stdio: "inherit" });
  const from = p => join(tmp, "node_modules", p);
  for (const d of ["lib", "model", "voices"]) mkdirSync(join(app, d), { recursive: true });
  const hash = createHash("sha256");
  for (let i = 0; i < 6; i++) {
    const f = `kokoro-q8.part${i}.bin`;
    hash.update(readFileSync(from("kokoro-q8-shards/" + f)));
    copyFileSync(from("kokoro-q8-shards/" + f), join(app, "model", f));
  }
  if (hash.digest("hex") !== SHA) throw new Error("The model file does not match its checksum");
  for (const v of VOICES) copyFileSync(from(`kokoro-js/voices/${v}.bin`), join(app, "voices", v + ".bin"));
  copyFileSync(from("onnxruntime-web/dist/ort.wasm.bundle.min.mjs"), join(app, "lib/ort.js"));
  copyFileSync(from("onnxruntime-web/dist/ort-wasm-simd-threaded.wasm"), join(app, "lib/ort.wasm"));
  copyFileSync(from("phonemizer/dist/phonemizer.js"), join(app, "lib/phonemizer.js"));
  writeFileSync(join(app, "lib/lame.js"), readFileSync(from("@breezystack/lamejs/dist/lamejs.iife.js"), "utf8") + "\n;globalThis.lamejs=lamejs;\n");
  console.log("Done. Now run: node serve.mjs");
} finally { rmSync(tmp, { recursive: true, force: true }); }
