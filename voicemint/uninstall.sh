#!/usr/bin/env bash
# VoiceMint uninstaller — removes app files, keeps history unless --purge.
set -e

rm -rf "$HOME/.local/share/voicemint/app"
rm -f "$HOME/.local/bin/voicemint"
rm -f "$HOME/.local/share/applications/voicemint.desktop"
rm -f "$HOME/.local/share/icons/hicolor/scalable/apps/voicemint.svg"

if [ "$1" = "--purge" ]; then
  rm -rf "$HOME/.local/share/voicemint"
  echo "VoiceMint removed, including history, recordings and models."
else
  echo "VoiceMint app removed. History/recordings kept in"
  echo "  ~/.local/share/voicemint/   (delete with: ./uninstall.sh --purge)"
fi
