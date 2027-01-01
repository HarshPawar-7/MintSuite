# MintSuite 🍃

Small, fast, pastel desktop apps for **Linux Mint** (Cinnamon, X11-first),
built by [Harsh Pawar](https://github.com/HarshPawar-7). Python 3 + GTK3,
user-level installs only (`~/.local`) — nothing touches your OS, no sudo
for the apps themselves, no accounts, no telemetry. Your data stays on
your machine.

## The apps

| App | What it does | Shortcut | Status |
|---|---|---|---|
| **VoiceMint** | Local voice typing anywhere — dictate into any text field, English / Hindi / Marathi | `Super+Shift+V` | ✅ Confirmed on real Mint |
| **Clipsie** | Clipboard manager — history, pins, snips/images, search, single-click paste | `Super+V` | ✅ Confirmed on real Mint |
| **SnapText** | Screenshot OCR (English + Hindi + Marathi) | `Super+Shift+T` | ✅ Confirmed on real Mint |
| **MintDesk** | Command palette — apps, files, snippets, calculator, system actions | `Super+Space` | 🧪 Sandbox-verified |
| **FocusMint** | Pomodoro focus timer with tasks, reports and streaks | `Super+Shift+F` | 🧪 Sandbox-verified |
| **JournalMint** | Trade journal with R-multiple stats | `Super+Shift+J` | 🧪 Sandbox-verified |
| **TradeBell** | Price alerts and market-session reminders (no signals, ever) | menu | 🧪 Sandbox-verified |
| **WallMint** | Pastel wallpapers and quotes | menu | 🧪 Sandbox-verified |

Honest status key: ✅ = used daily on the author's real Linux Mint.
🧪 = built and test-verified in a sandbox, not yet proven on real
hardware — expect a polish round, and bug reports are welcome.

> This repo currently ships **VoiceMint** source + releases (below).
> The other apps will land here as they get their real-hardware pass.

## VoiceMint 🎙

Press **Super+Shift+V** in any app, speak, press it again — your words
are typed into the field you were using. A small pastel pill shows a
pulsing dot, timer, level bars, and (with Turbo) your words appearing
live as you speak. Esc cancels; your previous clipboard is restored
after pasting.

**Two local engines, zero cloud:**

- **Turbo (default)** — [TinyASR](https://github.com/dkaraush/tinyasr)
  by Telegram (Apache 2.0), shipped as a small native library with
  runtime CPU dispatch (works on AVX-only CPUs, Mint 21+). Measured on
  the author's 2011 dual-core i5: **0.5–0.6 s** to transcribe a
  dictation, Hindi in perfect Devanagari. Model packs (~64 MiB,
  English + Hindi/Marathi) download once on your explicit command —
  they are not bundled in the release.
- **Whisper (fallback)** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  in VoiceMint's own venv, `base` model by default. Auto language,
  missing Turbo packs, or any Turbo failure routes that dictation to
  Whisper automatically — a recording is never lost to an engine error.

Also: searchable transcript history, recordings auto-pruned to the
newest 20, names/jargon biasing, an editable "Fix words" replacement
list, mic clipping warnings, and a full window for settings/history.

![VoiceMint pill — design mock, not a screenshot](docs/voicemint-pill-preview.png)
*Pill design mock (rendered preview, not a live screenshot).*

### Install VoiceMint

Download `voicemint-1.1.0.zip` from
[Releases](https://github.com/HarshPawar-7/MintSuite/releases), then:

```bash
unzip voicemint-1.1.0.zip        # unzip the release
cd voicemint                     # enter the folder
./install.sh                     # user-level install (~/.local)
voicemint --setup-tinyasr        # one-time Turbo packs (~64 MiB)
voicemint --setup                # optional: Whisper fallback engine
voicemint --backends             # verify engines + next step
```

Then bind **Super+Shift+V** → `voicemint --toggle` in
System Settings → Keyboard → Shortcuts → Custom Shortcuts.
Full docs: [voicemint/README.md](voicemint/README.md).

### Update VoiceMint

One command — no unzip/install dance:

```bash
voicemint --update               # fetch + verify + install latest
```

The updater checks the release manifest
([releases/version.json](releases/version.json)), downloads the zip,
verifies its sha256, self-checks the new code, backs up the current
version, swaps atomically, and rolls back on any failure. Settings,
history, engine venv and model packs are never touched. To enable
fetch updates, set `update_url` in VoiceMint settings to:

```
https://raw.githubusercontent.com/HarshPawar-7/MintSuite/main/releases/version.json
```

## Privacy

Everything runs locally. No audio, transcripts, clipboard contents or
usage data leave your machine. The only network calls are the ones you
explicitly trigger: engine/model downloads and `voicemint --update`.

## Licence

MintSuite code is [MIT](LICENSE) © Harsh Pawar. Third-party components
keep their own licences — TinyASR (Apache 2.0) and faster-whisper
(MIT); see [LICENSE](LICENSE) and
[voicemint/native/THIRD_PARTY.md](voicemint/native/THIRD_PARTY.md).
