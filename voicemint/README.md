# VoiceMint 🎙🍃

Local voice typing for Linux Mint (Cinnamon). Press Record, speak in
English / Hindi / Marathi, get editable text — copy it or type it
straight into the window you were using. **100% local:** transcription
runs on your machine via Whisper; no audio ever leaves it.

Sibling of Clipsie and SnapText Mint. Python 3 + GTK3, user-level
install only (`~/.local`), nothing touches your OS.

## Install (two commands, then it just works)

```bash
unzip voicemint.zip              # unzip the download
cd voicemint                     # enter the folder
chmod +x install.sh uninstall.sh # make installer runnable
./install.sh                     # installs app; offers engine setup
voicemint --setup                # one-time engine setup (see below)
voicemint --backends             # verify: recorder + engine + next step
voicemint                        # open the app
```

Then bind the dictation shortcut: System Settings → Keyboard →
Shortcuts → Custom Shortcuts → add **Super+Shift+V** → command
`voicemint --toggle` (**not** plain `voicemint` — that opens the
full window). Dictation typing needs `xdotool` + `xclip`; the
installer offers them via apt if missing.

## One-time: `voicemint --setup` (the engine)

Recording, playback and history work immediately. Transcription needs
a local Whisper engine, and `--setup` is the supported way to get one:

- creates VoiceMint's **own Python venv** at
  `~/.local/share/voicemint/venv` (no sudo, nothing system-wide),
- installs/upgrades **faster-whisper + av + numpy** together in that
  venv (re-running `--setup` is the repair path if they ever drift
  into a version mismatch),
- pre-downloads the model (`base` ≈ 140 MB; `--model small` for
  better Hindi/Marathi, `--no-model` to skip the download),
- verifies for real: prints package versions, decodes a synthetic
  WAV through VoiceMint's own loader, and transcribes it.

Needs internet once (~250 MB total). If venv creation fails because
Mint lacks the venv package, setup tells you the exact fix
(`sudo apt install python3-venv`, then re-run `voicemint --setup`).
The installer offers to run setup for you; the GUI also shows a
**Set up transcription engine** button when no engine is found.

> ⚠ `pipx install faster-whisper` does **not** work for VoiceMint:
> pipx isolates the module in its own venv where VoiceMint's Python
> cannot import it (older VoiceMint versions wrongly suggested this —
> detection passed, transcription failed). Use `voicemint --setup`.

Already have an engine? VoiceMint also detects, in this order:
`whisper.cpp` (`whisper-cli` on PATH + ggml model at
`~/.local/share/voicemint/models/ggml-base.bin`), then
`openai-whisper` (`pipx install openai-whisper` — the `whisper` CLI
does work via pipx), then faster-whisper importable by VoiceMint's
venv or your system Python.

Models/quality (full-window **Quality** picker, or `--quality`):
**Fast** = `tiny` + beam 1 (quickest, least accurate — tiny was the
old default and gave wrong transcripts), **Balanced** = `base` +
beam 1 (default, recommended), **Accurate** = `small` + beam 5
(best Hindi/Marathi, slower). `--setup` downloads the effective
model — `base` (≈140 MB) unless you picked Accurate. Upgrading
from a pre-quality install with `tiny` stored migrates you to
Balanced/base automatically (pick Fast afterwards if you really
want tiny). Language (Auto/English/Hindi/Marathi) is a full-window
setting; set it explicitly —
Auto costs an extra language-detection pass (measured 7.9s → 4.3s
on the same sentence with English set) and can guess wrong. The **Names/jargon** field
(default "Harsh Pawar, VIT, AIML, VoiceMint, MintSuite.") biases
Whisper toward those spellings — edit it with your own names/terms.

## Use — dictate anywhere (main flow)

1. Click into any app's text field (browser, editor, chat...).
2. Press **Super+Shift+V**. A small pastel pill appears
   bottom-center (pulsing dot, timer, mint level bars — no text)
   and remembers that app.
3. Speak. Press **Super+Shift+V** again (or click the pill).
4. The pill shows a spinner + "Transcribing…", focus returns
   to your app,
   and the transcript is pasted into the text field. Your previous
   clipboard is restored afterwards.
5. **Esc** while recording cancels — nothing is typed.

Notes: the pill briefly takes keyboard focus while recording (that
is what makes Esc/click reliable on X11); your app is refocused
before pasting. Paste is clipboard + Ctrl+V (fast, punctuation-safe)
with `xdotool type` as fallback; without xdotool the transcript is
copied for a manual Ctrl+V and the pill says so. Errors (no mic,
no engine) expand the pill with the exact fix — never silent.
Auto-stop after 2.5s of silence is an optional setting in the full
window (default off — second press stops); recordings are capped
at 120s, then transcribed. The done pill shows transcription time
(e.g. "Pasted. (1.2s)") and warns if your mic clipped.

- **Full window (`voicemint`):** big Record/Stop button with live timer, language
  (Auto/English/Hindi/Marathi) and quality pickers, names/jargon
  prompt, editable transcript,
  Copy, **Type into window** (3-second countdown, uses `xdotool type`,
  falls back to clipboard), Play recording, searchable history with
  re-copy / load / delete. No engine yet? The status line shows the
  exact fix command plus a setup button.
- **CLI:**
  ```bash
  voicemint --toggle             # dictation pill start/stop (shortcut)
  voicemint --cancel             # cancel dictation in progress
  voicemint --setup              # one-time engine + model setup
  voicemint --mic-test           # 3s test: size/duration/peak level
  voicemint --record 10          # record 10s, transcribe, print + copy
  voicemint --file audio.wav     # transcribe an existing file
  voicemint --history            # recent transcripts
  voicemint --search assignment  # search history
  voicemint --backends           # recorder, engines, venv, model cache,
                                 # and the exact next command
  ```

## Troubleshooting: Record does nothing / pill errors

```bash
voicemint --mic-test   # records 3s, reports size/duration/peak.
                       # SILENT or an error here = mic problem:
                       # System Settings -> Sound -> Input, pick the
                       # real mic, unmute, raise level while speaking
voicemint --backends   # recorders found, default input source
                       # (via pactl), engines, exact next command
```

**Mic level matters for accuracy:** aim for peaks around 50–70%.
At 100% (clipping) speech distorts and transcripts go wrong —
`voicemint --mic-test` and the pill both warn on clipping. Lower
System Settings → Sound → Input until speaking peaks mid-meter.
VoiceMint also trims leading/trailing silence and peak-normalizes
each recording before transcription, but it cannot un-clip audio.

Recording tries `parecord` → `arecord` → `ffmpeg`; a recorder that
dies immediately (no source, muted/absent mic) falls through to the
next, and if all fail the error shows each recorder's own message —
no more silent fake recording.

## How it works

- Dictation: `--toggle` captures the active window
  (`xdotool getactivewindow`) before the pill shows; a Unix socket
  makes the pill single-instance so the second press reaches it;
  insertion restores focus (`windowactivate --sync`) then pastes
  (clipboard + Ctrl+V, prior clipboard restored) or types.
- Record: `parecord` → `arecord` → `ffmpeg` fallback (first that
  actually starts wins), 16 kHz mono WAV (exactly what Whisper wants).
- Transcribe: `whisper.cpp` → `openai-whisper` → `faster-whisper`.
  Dictation keeps a **warm worker** process (venv Python) with the
  model loaded once — warmed when the pill starts and on each
  toggle press, in parallel while you speak — so stopping only
  pays transcription, not interpreter + model reload. A dead
  worker restarts once, then falls back to a one-shot subprocess
  (CLI `--file`/`--record` are always one-shot). Beam search,
  VAD silence filtering, all CPU threads, int8 compute. Timings
  (record/audio/trimmed/load/transcribe, peak, clipping) are
  logged to `~/.local/share/voicemint/transcribe.log`;
  `voicemint --backends` shows quality/language and the last
  timing line.
  first *actually usable* engine wins; faster-whisper runs in
  VoiceMint's venv Python when present. Settings can pin a backend.
  VoiceMint decodes its own 16 kHz WAV recordings itself
  (wave + numpy int16 → float32, stereo downmix, resample guard)
  and hands faster-whisper a numpy array, bypassing its PyAV
  `decode_audio` — a faster-whisper/PyAV version mismatch cannot
  crash dictation. Only non-WAV `--file` inputs use the PyAV path.
  Transcription failures show a short pill message + repair command;
  the full traceback goes to `~/.local/share/voicemint/transcribe.log`.
  `voicemint --backends` prints faster-whisper/av/ctranslate2/numpy
  versions from the venv.
- History + settings: SQLite at `~/.local/share/voicemint/history.db`
  (transcript text only — negligible size); recordings in
  `~/.local/share/voicemint/audio/` are **auto-pruned to the newest
  20** (~1.9 MB per recorded minute, so typical use stays under
  ~10 MB; absolute worst case 20 x 120s recordings ≈ 76 MB);
  engine venv in `~/.local/share/voicemint/venv/` plus the one-time
  model download are fixed size and do not grow. Check anytime:
  `voicemint --backends` prints recording count + MB.
- Clipboard: `xclip` → `xsel` → `wl-copy` → GTK fallback.

## Turbo engine (TinyASR) — default, with live pill words

Since v1.1.0 **Turbo is the default engine** (A/B on Harsh's Mint,
2027-01-01: Turbo 0.5–0.6s vs Whisper base 3.7–4.2s per dictation,
Hindi perfect Devanagari). Existing installs switch automatically
once, only if the Turbo packs are already downloaded; a manual
Whisper choice in the Engine picker is respected forever after.
**Whisper remains the fallback**: `--engine whisper`, the Engine
picker, Auto language, missing packs, or a Turbo failure mid-
dictation all route that dictation to Whisper (the pill says so) —
a recording/transcript is never lost to an engine failure.

Turbo is [TinyASR](https://github.com/dkaraush/tinyasr) (Telegram,
Apache License 2.0, pinned commit
`82df8aaa266baacd80f54f80459028dd24e55b31`, library v10) shipped as
`native/libtinyasr.so` (2.4 MB, built generic x86-64-v2; AVX2/AVX512
kernels are runtime-dispatched inside the library, so AVX-only CPUs
work; needs at most GLIBC_2.34 = Mint 21+). Model packs are **not**
in the ZIP — download once (~64 MiB) into
`~/.local/share/voicemint/tinyasr/`:

```bash
voicemint --setup-tinyasr        # en + hi/mr packs + VAD, one-time
voicemint --backends             # check "tinyasr Turbo: ready"
voicemint --record 5             # Turbo (default)
voicemint --engine whisper --record 5   # Whisper fallback
```

**Live pill words:** with Turbo + explicit language (en/hi/mr),
provisional words appear in the pill while you speak (last ~9
words). They are display only — the inserted text comes from the
final full-context pass when you stop, exactly as before. Auto
language uses Whisper (Turbo needs one language; guessing English
would wreck Hindi dictation), so set en/hi/mr for live words.
Names/jargon text is passed as TinyASR context biasing. Each loaded
pack is ~120 MiB RAM and stays warm in the pill process. Delete
`~/.local/share/voicemint/tinyasr/` to reclaim the ~80 MB unpacked
(Whisper then covers everything).

**Fix words:** the full window's *Fix words* field is a post-
transcription replacement list for both engines, e.g.
`voicemen = VoiceMint; harsh pawar -> Harsh Pawar` (`;`-separated,
case-insensitive, whole words).

## Updating (one command)

```bash
voicemint --version              # current version
voicemint --update               # newest ~/Downloads/voicemint*.zip
voicemint --update ~/path/voicemint.zip      # a specific zip
voicemint --update https://.../voicemint.zip --sha256 <hex>
```

No unzip/cd/install.sh dance: `--update` verifies the zip is a
VoiceMint release, stages and self-checks the new code (imports +
`--backends`), backs up the current app (last 2 kept in
`~/.local/share/voicemint/backups/`), swaps atomically, rolls back
on any failure, and restarts the pill daemon if it was running.
Settings, history, the Whisper venv/model, Turbo packs and
recordings are never touched. (The very first install of a version
with `--update` still uses `install.sh` once; after that, updates
are one command.)

**Fetch updates (when releases are hosted):** host two files —
the release `voicemint-<version>.zip` and a `version.json`:

```json
{"version": "1.2.0",
 "url": "https://your-host/voicemint-1.2.0.zip",
 "sha256": "<sha256sum of the zip>"}
```

Then set `update_url` in settings to the version.json URL (https
only). Plain `voicemint --update` then fetches the manifest,
compares versions, downloads the zip, verifies sha256, and
updates. Until then `update_url` stays empty and `--update` uses
the newest zip in `~/Downloads`.

## Uninstall

```bash
./uninstall.sh                   # remove app, keep history/recordings/venv
./uninstall.sh --purge           # remove everything, including the venv
```

## Honest limits

- `--setup` needs internet once; after that transcription is fully
  offline. First dictation after boot/login still pays model load
  if you speak faster than the warm-up; after that the model stays
  resident while the pill process lives. `small` (Accurate) is
  slower but noticeably better for Hindi/Marathi.
- X11-first (Mint Cinnamon default). Typing via xdotool needs X11;
  on Wayland it falls back to clipboard copy.
- Accuracy depends on mic quality and background noise — transcript
  is always editable before you copy/type it.
