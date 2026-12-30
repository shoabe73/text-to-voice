# Text to voice

A very simple text-to-speech app for Dr. Wael Shoabe. Type English text, choose a female or male voice, listen, save as MP3.

Live app: https://shoabe73.github.io/text-to-voice/

## Run it on a computer

Needs Node.js 18 or later.

    node serve.mjs    (then open http://localhost:8080)

`node setup.mjs` downloads the model and libraries again from npm, only if they need rebuilding.

## Files

- `docs/index.html`: the screen, its style and its buttons
- `docs/engine.js`: the speech engine, in a Web Worker (text, phonemes, audio, MP3)
- `docs/vocab.json`: the model's phoneme list
- `docs/samples/`: the clip behind each Hear button
- `docs/lib`, `docs/model`, `docs/voices`: the libraries, the model and the voices

## Voices

- Female: Heart, Bella, Nicole, Sarah (American), Emma (British)
- Male: Michael, Fenrir, Puck (American), George, Fable (British)

To add one: add its id to `VOICES` in `setup.mjs` and `index.html`, run setup, and add a sample MP3 with the same id.

## Punctuation effects

The model barely reacts to punctuation, so `docs/engine.js` makes the effects: after the download it adds a few steps to the model's graph that set the length and pitch of each sound. `direct()` holds what each mark does. They work with the app voices, not with device voices.

## Device voices

Optional: the phone's own voices, with no download and no MP3. The app lists the most natural one first and selects it by default. The order comes from the Readium speech project's voice ratings (github.com/readium/speech, BSD-3).

## Decisions

- Model: Kokoro-82M (Apache 2.0), 8-bit, about 92 MB, runs on the device with no server.
- The Qwen3-TTS voices (Aiden and the warm woman) were not used: they need a server.
- English only. Arabic text always uses a device voice.
- Limit: 3000 characters at a time.

## Tested

- Desktop Chrome at phone size: samples, make, stop, playback, light and dark.
- Speech recognition check on all ten voices: words mostly matched; Nicole, a whispery voice, matched least.
- Speed on the test computer: about 14 seconds of work for 10 seconds of speech.

## Not tested yet

- A real iPhone
- Arabic reading on a real device

## Credits

Designed by Dr. Wael Shoabe • Built with Claude

- Kokoro-82M voice model and voices (Apache 2.0)
- ONNX Runtime Web (MIT)
- phonemizer.js, which contains eSpeak NG (GPL v3)
- lamejs MP3 encoder (LGPL)
