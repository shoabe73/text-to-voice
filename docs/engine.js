// Speech engine. Runs in a Web Worker: text -> phonemes -> Kokoro-82M -> audio -> MP3.
// Messages in:  {type:"load"} | {type:"speak", id, text, voice, speed} | {type:"stop"}
// Messages out: loading, ready, progress, done, stopped, error
import * as ort from "./lib/ort.js";
import "./lib/lame.js";
import { phonemize } from "./lib/phonemizer.js";

const PARTS = [17825792, 17825792, 17825792, 17825792, 17825792, 3232156];
const WASM_BYTES = 14848852;
const RATE = 24000;
const CALM_LENGTH = 110, CALM_FROM = 20, CALM_SPEED = 0.92;
const CACHE = "voice-model-v1";
const TOTAL = PARTS.reduce((a, b) => a + b, WASM_BYTES);

let ready = null, session = null, vocab = null, current = 0;
let got = 0;
const voices = {};

const url = p => new URL(p, import.meta.url).href;

// Read a file into `target` at `offset`, reporting bytes as they arrive.
async function readInto(path, target, offset, size) {
  let cache = null, res = null;
  try { cache = await caches.open(CACHE); res = await cache.match(url(path)); } catch { cache = null; }
  const saved = !!res;
  if (!res) res = await fetch(url(path));
  if (!res.ok) throw new Error("Could not download " + path);
  const reader = res.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw new Error("Unexpected size for " + path);
    target.set(value, offset + at);
    at += value.length; got += value.length;
    postMessage({ type: "loading", got, total: TOTAL });
  }
  if (at !== size) throw new Error("The download was cut short");
  if (cache && !saved) {
    try { await cache.put(url(path), new Response(target.slice(offset, offset + size))); } catch { /* no room: download next time */ }
  }
}

async function load() {
  got = 0;
  vocab = await (await fetch(url("vocab.json"))).json();
  const wasm = new Uint8Array(WASM_BYTES);
  await readInto("lib/ort.wasm", wasm, 0, WASM_BYTES);
  let model = new Uint8Array(PARTS.reduce((a, b) => a + b, 0));
  let offset = 0;
  for (let i = 0; i < PARTS.length; i++) {
    await readInto(`model/kokoro-q8.part${i}.bin`, model, offset, PARTS[i]);
    offset += PARTS[i];
  }
  postMessage({ type: "loading", got: TOTAL, total: TOTAL });
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = wasm.buffer;
  ort.env.logLevel = "error";
  session = await ort.InferenceSession.create(model, {
    executionProviders: ["wasm"], enableCpuMemArena: false, enableMemPattern: false
  });
  model = null;
}

function ensure() {
  if (!ready) ready = load().catch(e => { ready = null; throw e; });
  return ready;
}

async function voice(id) {
  if (!voices[id]) voices[id] = new Float32Array(await (await fetch(url(`voices/${id}.bin`))).arrayBuffer());
  return voices[id];
}

// Write numbers, money, times and titles the way they are said.
function normalise(t) {
  const money = (m, sign, whole, cents) => {
    const [one, many, c1, c2] = sign === "$" ? ["dollar", "dollars", "cent", "cents"] : ["pound", "pounds", "penny", "pence"];
    const c = cents ? parseInt(cents.padEnd(2, "0"), 10) : 0;
    return `${whole} ${whole === "1" ? one : many}` + (c ? ` and ${c} ${c === 1 ? c1 : c2}` : "");
  };
  return t
    .replace(/[‘’]/g, "'").replace(/[“”«»]/g, '"').replace(/[^\S\n]+/g, " ")
    .replace(/\bDr\.(?= [A-Z])/g, "Doctor").replace(/\bMr\.(?= [A-Z])/g, "Mister")
    .replace(/\bMrs\.(?= [A-Z])/g, "Missus").replace(/\bMs\.(?= [A-Z])/g, "Miss")
    .replace(/\be\.g\./gi, "for example").replace(/\bi\.e\./gi, "that is").replace(/\betc\./gi, "etcetera")
    .replace(/(\d),(?=\d{3}\b)/g, "$1")
    .replace(/([$£])(\d+)(?:\.(\d{1,2}))?(?!\d)(?! ?(?:thousand|million|billion))/g, money)
    .replace(/([$£])(\d+(?:\.\d+)?) ?(thousand|million|billion)/g, (m, s, n, w) => `${n} ${w} ${s === "$" ? "dollars" : "pounds"}`)
    .replace(/\b(\d{1,2}):(\d\d)\b/g, (m, h, n) => n === "00" ? `${h} o'clock` : n[0] === "0" ? `${h} oh ${n[1]}` : `${h} ${n}`)
    .replace(/\b(1[1-9]|20)(\d\d)\b(?!\.\d)/g, (m, a, b) => b === "00" ? (a === "20" ? m : `${a} hundred`) : b[0] === "0" ? (a === "20" ? m : `${a} oh ${b[1]}`) : `${a} ${b}`)
    .replace(/(\d+)\.(\d+)/g, (m, a, b) => `${a} point ${b.split("").join(" ")}`)
    .replace(/(\d)\s*%/g, "$1 percent").replace(/(\d)\s*[-–]\s*(?=\d)/g, "$1 to ").replace(/ & /g, " and ");
}

// Pieces of about 220 characters, cut at sentence ends, then commas, then spaces.
function split(text) {
  const out = [];
  for (const para of text.split(/\n+/)) {
    const sentences = para.match(/[^.!?…]+(?:[.!?…]+["')\]]*|$)\s*/g) || [];
    let buf = "";
    const flush = () => { if (/[\p{L}\p{N}]/u.test(buf)) out.push(buf.trim()); buf = ""; };
    for (let s of sentences) {
      if (buf.length + s.length > 220) flush();
      while (s.length > 220) {
        let cut = Math.max(s.lastIndexOf(", ", 220), s.lastIndexOf("; ", 220)) + 1;
        if (cut < 60) cut = s.lastIndexOf(" ", 220);
        if (cut < 1) cut = 220;
        out.push(s.slice(0, cut).trim()); s = s.slice(cut);
      }
      buf += s;
    }
    flush();
  }
  return out;
}

async function toPhonemes(text, british) {
  const bits = text.split(/(\s*[;:,.!?—…"()]+\s*)/);
  let s = "";
  for (let i = 0; i < bits.length; i++) {
    if (i % 2) s += bits[i];
    else if (bits[i].trim()) s += (await phonemize(bits[i], british ? "en" : "en-us")).join(" ");
  }
  s = s.replace(/ʲ/g, "j").replace(/r/g, "ɹ").replace(/x/g, "k").replace(/ɬ/g, "l")
    .replace(/(?<=[a-zɹː])(?=hˈʌndɹɪd)/g, " ").replace(/ z(?=[;:,.!?—…" ]|$)/g, "z");
  if (!british) s = s.replace(/(?<=nˈaɪn)ti(?!ː)/g, "di");
  return s.trim();
}

function toMp3(chunks, length) {
  const enc = new lamejs.Mp3Encoder(1, RATE, 96);
  const pcm = new Int16Array(length);
  // Same loudness for every voice
  let peak = 0.01;
  for (const c of chunks) for (const x of c) peak = Math.max(peak, Math.abs(x));
  const gain = 0.9 / peak;
  let at = 0;
  for (const c of chunks) { for (let i = 0; i < c.length; i++) pcm[at + i] = Math.max(-1, Math.min(1, c[i] * gain)) * 32767; at += c.length; }
  const out = [];
  for (let i = 0; i < pcm.length; i += 1152) { const b = enc.encodeBuffer(pcm.subarray(i, i + 1152)); if (b.length) out.push(new Uint8Array(b)); }
  const end = enc.flush(); if (end.length) out.push(new Uint8Array(end));
  // 64 loudness values for the picture of the sound
  const peaks = [], step = pcm.length / 64;
  for (let i = 0; i < 64; i++) { let sum = 0, n = 0; for (let j = i * step | 0; j < (i + 1) * step; j += 8) { sum += pcm[j] ** 2; n++; } peaks.push(Math.sqrt(sum / (n || 1))); }
  const top = Math.max(...peaks, 1);
  return { blob: new Blob(out, { type: "audio/mpeg" }), peaks: peaks.map(p => p / top) };
}

async function speak({ id, text, voice: v, speed }) {
  current = id;
  await ensure();
  if (current !== id) return;
  const styles = await voice(v), pieces = split(normalise(text)), chunks = [];
  let length = 0;
  if (!pieces.length) throw new Error("There is nothing to read in this text");
  for (let i = 0; i < pieces.length; i++) {
    postMessage({ type: "progress", id, done: i, of: pieces.length });
    const ph = await toPhonemes(pieces[i], v[0] === "b");
    const ids = [...ph].map(c => vocab[c]).filter(n => n !== undefined).slice(0, 510);
    if (!ids.length) continue;
    // The model rushes short text. Reading it in the manner of a longer one, a little slower, sounds calmer.
    // Below about four words that adds stray sounds, so those keep their own manner.
    const at = Math.min(ids.length < CALM_FROM ? ids.length : Math.max(ids.length, CALM_LENGTH), 509) * 256;
    const out = await session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from([0, ...ids, 0], BigInt), [1, ids.length + 2]),
      style: new ort.Tensor("float32", styles.slice(at, at + 256), [1, 256]),
      speed: new ort.Tensor("float32", [speed * CALM_SPEED], [1])
    });
    await new Promise(r => setTimeout(r)); // let a stop message in
    if (current !== id) return;
    const wave = Object.values(out)[0].data;
    chunks.push(wave); length += wave.length;
  }
  if (!length) throw new Error("There is nothing to read in this text");
  postMessage({ type: "done", id, voice: v, seconds: length / RATE, ...toMp3(chunks, length) });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") { await ensure(); postMessage({ type: "ready" }); }
    if (data.type === "speak") await speak(data);
    if (data.type === "stop") current = 0;
  } catch (e) {
    postMessage({ type: "error", id: data.id, message: String(e && e.message || e) });
  }
};
