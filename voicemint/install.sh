#!/usr/bin/env bash
# VoiceMint installer — user-level only (~/.local). No sudo except the
# optional apt offer below, which you can decline. Prompts only appear
# on an interactive terminal; piped/non-interactive runs skip them and
# print the exact command to run later instead of hanging or failing.
set -e
cd "$(dirname "$0")"

APP_DIR="$HOME/.local/share/voicemint/app"
BIN_DIR="$HOME/.local/bin"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$HOME/.local/share/applications"
VENV_PY="$HOME/.local/share/voicemint/venv/bin/python"

mkdir -p "$APP_DIR" "$BIN_DIR" "$ICON_DIR" "$DESKTOP_DIR" \
         "$HOME/.local/share/voicemint/audio" \
         "$HOME/.local/share/voicemint/models"

cp src/main.py src/audio.py src/store.py src/transcribe.py src/dictation.py src/worker.py src/tinyasr_engine.py src/updater.py "$APP_DIR/"
[ -f VERSION ] && cp VERSION "$APP_DIR/"
# Turbo engine library (TinyASR, Apache-2.0, default engine); packs
# download via 'voicemint --setup-tinyasr'. Whisper is the fallback.
# Future updates: 'voicemint --update' (no unzip/install dance).
mkdir -p "$APP_DIR/native"
[ -f native/libtinyasr.so ] && cp native/libtinyasr.so "$APP_DIR/native/"
cp assets/voicemint.svg "$ICON_DIR/voicemint.svg"
cp voicemint.desktop "$DESKTOP_DIR/voicemint.desktop"

cat > "$BIN_DIR/voicemint" <<EOF
#!/usr/bin/env bash
exec python3 "$APP_DIR/main.py" "\$@"
EOF
chmod +x "$BIN_DIR/voicemint"

echo "VoiceMint installed to ~/.local (launcher: $BIN_DIR/voicemint)"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "NOTE: $BIN_DIR is not on your PATH. Add this to ~/.bashrc:"
     echo "  export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac

ask_yes() {
  # ask_yes "question" -> 0 only on interactive yes; never blocks pipes
  if [ ! -t 0 ]; then
    return 1
  fi
  printf "%s [y/N] " "$1"
  read -r answer || return 1
  [ "$answer" = "y" ] || [ "$answer" = "Y" ]
}

# --- optional system tools (only place sudo may appear, always ask) ---
missing=""
command -v parecord >/dev/null 2>&1 || command -v arecord >/dev/null 2>&1 \
  || command -v ffmpeg >/dev/null 2>&1 || missing="$missing pulseaudio-utils"
command -v xclip >/dev/null 2>&1 || missing="$missing xclip"
command -v xdotool >/dev/null 2>&1 || missing="$missing xdotool"

if [ -n "$missing" ]; then
  echo "System tools missing:$missing"
  echo "  xdotool + xclip are REQUIRED for dictation typing"
  echo "  (Super+Shift+V pill pastes into your app); without them"
  echo "  VoiceMint can only copy the transcript for manual Ctrl+V."
  if ask_yes "Install them with sudo apt?"; then
    sudo apt update && sudo apt install -y $missing
  else
    echo "Skipped. You can install later:  sudo apt install$missing"
  fi
fi

# --- transcription engine ---
# An engine counts only if it can really transcribe: whisper.cpp /
# openai-whisper CLIs on PATH, or faster_whisper importable by
# VoiceMint's venv python or system python. (A pipx faster-whisper
# does NOT count — its module is isolated from system Python.)
engine_found=""
command -v whisper-cli >/dev/null 2>&1 && engine_found="whisper.cpp"
command -v whisper >/dev/null 2>&1 && engine_found="openai-whisper"
[ -x "$VENV_PY" ] && "$VENV_PY" -c "import faster_whisper" >/dev/null 2>&1 \
  && engine_found="faster-whisper (VoiceMint venv)"
python3 -c "import faster_whisper" >/dev/null 2>&1 \
  && engine_found="faster-whisper (system python)"

if [ -n "$engine_found" ]; then
  echo "Transcription engine found: $engine_found"
else
  echo ""
  echo "No Whisper engine yet — recording/history work, transcription"
  echo "needs the one-time setup (creates ~/.local/share/voicemint/venv,"
  echo "installs faster-whisper + model, no sudo, internet once):"
  echo "  voicemint --setup"
  if ask_yes "Run 'voicemint --setup' now?"; then
    "$BIN_DIR/voicemint" --setup || {
      echo ""
      echo "Setup did not finish (see message above). The app is still"
      echo "installed; retry anytime with:  voicemint --setup"
    }
  else
    echo "Skipped for now. Run it when ready:  voicemint --setup"
  fi
fi

echo ""
echo "Done. Dictate anywhere: bind Super+Shift+V to 'voicemint --toggle'"
echo "     in System Settings -> Keyboard -> Shortcuts -> Custom"
echo "     Shortcuts. Press it in any app, speak to the tiny pill,"
echo "     press again — text lands in that app's text field."
echo "     Esc or clicking the pill cancels/stops."
echo "Full window (settings/history/setup):  voicemint"
echo "Update later with one command:         voicemint --update"
echo "Check mic + engines anytime:  voicemint --mic-test"
echo "                              voicemint --backends"
