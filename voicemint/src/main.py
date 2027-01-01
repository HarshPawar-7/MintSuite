#!/usr/bin/env python3
"""VoiceMint — local voice typing for Linux Mint (Cinnamon).

Dictation (the main flow): bind Super+Shift+V to `voicemint --toggle`.
In any app, press it, speak to the tiny pill, press again — focus
returns to that app and the transcript is pasted into its text field.
Esc / clicking the pill cancels/stops. `voicemint` alone opens the
full window (settings/history/setup).

CLI:  voicemint --toggle           start/stop dictation pill (shortcut!)
      voicemint --cancel           cancel dictation in progress
      voicemint --setup            one-time: venv + faster-whisper + model
      voicemint --record 10        record 10s, transcribe, print + copy
      voicemint --file audio.wav   transcribe an existing file
      voicemint --history [N]      list recent transcripts
      voicemint --search WORD      search history
      voicemint --backends         show detected engines/recorders
      voicemint --mic-test         record 3s, report level (diagnose mic)
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audio as audiomod
import dictation
import store
import transcribe as txmod
import updater


# ---------------------------------------------------------------- helpers
def new_audio_path():
    os.makedirs(store.AUDIO_DIR, exist_ok=True)
    # Cap storage: keep newest 19 + this one = 20 recordings max.
    try:
        store.prune_audio(keep=store.AUDIO_KEEP - 1)
    except Exception:
        pass
    return os.path.join(store.AUDIO_DIR,
                        time.strftime("voice-%Y%m%d-%H%M%S.wav"))


def copy_text(text):
    """Copy to clipboard via xclip/xsel/wl-copy. Returns tool used or ''."""
    for name, argv in (("xclip", ["xclip", "-selection", "clipboard"]),
                       ("xsel", ["xsel", "--clipboard", "--input"]),
                       ("wl-copy", ["wl-copy"])):
        if shutil.which(name):
            try:
                subprocess.run(argv, input=text.encode("utf-8"),
                               timeout=5, check=True)
                return name
            except Exception:
                continue
    return ""


def type_text(text):
    """Type into the focused window via xdotool. Returns True on success."""
    if not shutil.which("xdotool"):
        return False
    try:
        subprocess.run(["xdotool", "type", "--clearmodifiers",
                        "--delay", "12", text], timeout=60, check=True)
        return True
    except Exception:
        return False


def effective(settings):
    """Quality preset -> model/beam actually used for a transcription."""
    return txmod.resolve_quality(
        settings, model_override=settings.get("_model_override"))


def transcribe_and_save(audio_path, duration=0, settings=None,
                        warm_client=None):
    settings = settings or store.get_settings()
    eff = effective(settings)
    meta = txmod.transcribe_detailed(
        audio_path, language=settings["language"],
        model=eff["model"], backend=settings["backend"],
        beam_size=eff["beam_size"],
        initial_prompt=settings.get("initial_prompt", ""),
        quality=eff["quality"], warm_client=warm_client,
        duration=duration,
        custom_words=settings.get("custom_words", ""))
    entry_id = store.add_entry(
        meta["text"], language=settings["language"],
        model=eff["model"], backend=meta["backend"],
        audio_path=audio_path, duration=duration)
    return meta["text"], meta["backend"], entry_id, meta


# --------------------------------------------------------------------- CLI
def cli(argv):
    parser = argparse.ArgumentParser(prog="voicemint",
                                     description="Local voice typing")
    parser.add_argument("--record", type=float, metavar="SECONDS",
                        help="record for SECONDS, then transcribe")
    parser.add_argument("--file", metavar="AUDIO",
                        help="transcribe an existing audio file")
    parser.add_argument("--history", nargs="?", const=20, type=int,
                        metavar="N", help="list recent transcripts")
    parser.add_argument("--search", metavar="WORD",
                        help="search transcript history")
    parser.add_argument("--backends", action="store_true",
                        help="show detected recorders/engines")
    parser.add_argument("--mic-test", action="store_true",
                        help="record 3s and report file size/duration/"
                             "peak level — use when Record does nothing")
    parser.add_argument("--toggle", action="store_true",
                        help="dictation pill start/stop — bind "
                             "Super+Shift+V to this")
    parser.add_argument("--cancel", action="store_true",
                        help="cancel dictation in progress")
    parser.add_argument("--pill", action="store_true",
                        help=argparse.SUPPRESS)  # pill server process
    parser.add_argument("--setup", action="store_true",
                        help="one-time setup: create VoiceMint's venv, "
                             "install faster-whisper, pre-download model")
    parser.add_argument("--setup-tinyasr", action="store_true",
                        help="one-time Turbo setup: download TinyASR "
                             "packs (~64 MiB); Turbo is the default "
                             "engine, Whisper the fallback")
    parser.add_argument("--engine", choices=["whisper", "tinyasr"],
                        help="tinyasr (Turbo, default) or whisper "
                             "(fallback) for this run")
    parser.add_argument("--version", action="store_true",
                        help="print VoiceMint version")
    parser.add_argument("--update", nargs="?", const="",
                        metavar="ZIP_OR_URL",
                        help="update VoiceMint in one command: local "
                             "zip path, https zip URL, or no argument "
                             "for newest ~/Downloads/voicemint*.zip "
                             "(or fetch, if update_url is set). "
                             "Settings/history/venv/packs preserved; "
                             "rolls back on failure")
    parser.add_argument("--sha256", metavar="HEX",
                        help="with --update URL: expected sha256 of "
                             "the zip")
    parser.add_argument("--no-model", action="store_true",
                        help="with --setup: skip model pre-download")
    parser.add_argument("--language", choices=txmod.LANGUAGES)
    parser.add_argument("--model", choices=txmod.MODELS,
                        help="override quality preset model for this run")
    parser.add_argument("--quality", choices=txmod.QUALITIES,
                        help="fast=tiny/beam1, balanced=base/beam1 "
                             "(default), accurate=small/beam5")
    parser.add_argument("--no-copy", action="store_true")
    args = parser.parse_args(argv)

    settings = store.get_settings()
    if args.language:
        settings["language"] = args.language
    if args.quality:
        settings["quality"] = args.quality
        settings["model"] = txmod.QUALITY_PROFILES[args.quality]["model"]
    if args.model:
        # Explicit model wins; keep beam from the quality preset.
        settings["model"] = args.model
        settings["_model_override"] = args.model
    if args.engine:
        # Per-run only; the saved default changes in the full window.
        settings["backend"] = ("tinyasr" if args.engine == "tinyasr"
                               else "auto")

    if args.version:
        print("VoiceMint %s" % updater.read_version())
        return 0

    if args.update is not None:
        try:
            updater.run_update(args.update or None,
                               sha256=args.sha256, settings=settings)
        except updater.UpdateError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    if args.pill:
        return run_pill()

    if args.toggle:
        return cli_toggle()

    if args.cancel:
        reply = dictation.send_command("cancel", timeout=5)
        print(reply or "VoiceMint pill is not running — nothing to "
                       "cancel.")
        return 0

    if args.setup:
        try:
            txmod.run_setup(model=effective(settings)["model"],
                            prefetch=not args.no_model)
        except txmod.TranscribeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    if args.setup_tinyasr:
        try:
            txmod.run_setup_tinyasr()
        except txmod.TranscribeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    if args.mic_test:
        os.makedirs(store.AUDIO_DIR, exist_ok=True)
        try:
            store.prune_audio(keep=store.AUDIO_KEEP - 1)
        except Exception:
            pass
        path = os.path.join(
            store.AUDIO_DIR,
            time.strftime("mic-test-%Y%m%d-%H%M%S.wav"))
        print("Mic test: recording 3s — speak now...", file=sys.stderr)
        try:
            result = audiomod.mic_test(3.0, path)
        except audiomod.AudioError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        for failure in result["failures"]:
            print("Recorder fallback: %s" % failure, file=sys.stderr)
        print("Recorder       : %s" % result["recorder"])
        print("File           : %s (%d bytes)"
              % (result["path"], result["size"]))
        print("Duration       : %.2fs (%d Hz, %d channel(s))"
              % (result["duration"], result["rate"], result["channels"]))
        print("Peak level     : %.1f%% (%.1f dBFS), RMS %.1f%%"
              % (result["peak"] * 100, result["peak_dbfs"],
                 result["rms"] * 100))
        if result.get("clipping"):
            print("\n⚠ CLIPPING — mic input too hot (peak %.0f%%). "
                  "Lower it to 50–70%% in System Settings -> Sound "
                  "-> Input; clipped audio transcribes worse."
                  % (result["peak"] * 100))
        if result["silent"]:
            print("\n✗ SILENT — the recorder ran but captured (almost) "
                  "nothing.\n" + audiomod.FIX_HINT)
            return 1
        print("\n✓ Mic works — real audio captured. If transcription "
              "still fails, run: voicemint --backends")
        return 0

    if args.backends:
        rec, rec_path = audiomod.find_recorder()
        player, _ = audiomod.find_player()
        found = txmod.detect_backends()
        eff = effective(settings)
        model = eff["model"]
        cache = txmod.model_cache_status(model)
        print("Recorder       : %s" % (
            "%s (%s)" % (rec, rec_path) if rec
            else "NONE — " + audiomod.INSTALL_HINT))
        print("Recorders found: %s" % (
            ", ".join(name for name, _ in audiomod.find_recorders())
            + " (fallback order; first that actually starts wins)"
            if rec else "none"))
        source = audiomod.default_source()
        if source:
            muted = audiomod.default_source_muted(source)
            print("Default source : %s%s" % (
                source,
                "  ⚠ MUTED — unmute in System Settings -> Sound -> Input"
                if muted else ""))
        else:
            print("Default source : unknown (pactl missing or sound "
                  "server not answering — check System Settings -> "
                  "Sound -> Input; on Mint: sudo apt install "
                  "pulseaudio-utils)")
        print("Player         : %s" % (player or "none"))
        print("whisper.cpp    : %s" % (
            "found (%s)" % found["whisper.cpp_bin"]
            if found["whisper.cpp"] else "not found"))
        print("openai-whisper : %s" % (
            "found (%s)" % found["openai-whisper_bin"]
            if found["openai-whisper"] else "not found"))
        print("faster-whisper : %s" % (
            "found (python: %s)" % found["faster-whisper_python"]
            if found["faster-whisper"] else "not found"))
        print("VoiceMint      : %s" % updater.read_version())
        print("tinyasr Turbo  : %s (default engine; live pill words)"
              % found.get("tinyasr_status", "unavailable"))
        print("Engine setting : %s" % (
            "tinyasr (Turbo, default)"
            if settings.get("backend") == "tinyasr"
            else "whisper (fallback; Turbo: Engine picker)"))
        if settings.get("backend") == "tinyasr" \
                and not found.get("tinyasr"):
            print("                 ⚠ Turbo packs missing — Whisper "
                  "will cover dictation until you run:\n"
                  "                   voicemint --setup-tinyasr")
        print("VoiceMint venv : %s (%s)" % (
            found["venv_path"],
            "exists" if found["venv_exists"]
            else "not created yet — " + txmod.SETUP_COMMAND))
        if found["faster-whisper"]:
            versions = txmod.engine_versions(
                found["faster-whisper_python"])
            print("Engine versions: %s" % ", ".join(
                "%s %s" % (pkg, versions[pkg])
                for pkg in txmod.VERSION_PACKAGES))
        print("Model '%s' cached: %s" % (model, ", ".join(
            "%s=%s" % (name, "yes" if cache[name] else "no")
            for name in txmod.BACKEND_ORDER)))
        print("Quality        : %s (model %s, beam %d) · Language: %s"
              % (eff["quality"], eff["model"], eff["beam_size"],
                 settings["language"]))
        count, nbytes = store.audio_stats()
        print("Storage        : %d recording(s), %.1f MB "
              "(auto-keeps newest %d; transcripts are tiny text)"
              % (count, nbytes / 1048576.0, store.AUDIO_KEEP))
        print("Initial prompt : %s"
              % (settings.get("initial_prompt") or "(none)"))
        timing = txmod.last_timing()
        if timing:
            print("Last timing    : %s" % timing)
        print("\nNext step: " + txmod.next_step(found, rec, model))
        return 0

    if args.history is not None:
        for row in store.list_history(args.history):
            stamp = time.strftime("%Y-%m-%d %H:%M",
                                  time.localtime(row["created_at"]))
            print("[%d] %s (%s/%s) %s" % (row["id"], stamp, row["language"],
                                          row["model"], row["text"][:120]))
        return 0

    if args.search:
        for row in store.search_history(args.search):
            print("[%d] %s" % (row["id"], row["text"][:160]))
        return 0

    audio_path, duration = None, 0
    if args.record is not None:
        audio_path = new_audio_path()
        print("Recording %.0fs... speak now." % args.record, file=sys.stderr)
        try:
            audio_path, duration = audiomod.record_seconds(
                args.record, audio_path)
        except audiomod.AudioError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print("Saved: %s" % audio_path, file=sys.stderr)
    elif args.file:
        audio_path = args.file

    if audio_path:
        try:
            text, backend, _, meta = transcribe_and_save(
                audio_path, duration, settings)
            print("(%.1fs transcribe, model %s%s%s%s)"
                  % (meta.get("transcribe_seconds") or 0,
                     meta.get("model", ""),
                     ", warm" if meta.get("warm") else "",
                     ", ⚠ clipping — lower mic input to 50–70%"
                     if meta.get("clipping") else "",
                     ", " + meta["fallback_note"]
                     if meta.get("fallback_note") else ""),
                  file=sys.stderr)
        except txmod.TranscribeError as exc:
            print(str(exc), file=sys.stderr)
            print("\nRecording kept at: %s" % audio_path, file=sys.stderr)
            store.add_entry("(not transcribed — no Whisper engine)",
                            language=settings["language"],
                            model=effective(settings)["model"],
                            backend="none",
                            audio_path=audio_path, duration=duration)
            return 2
        print(text)
        if not args.no_copy and settings.get("auto_copy") == "1":
            tool = copy_text(text)
            if tool:
                print("(copied via %s)" % tool, file=sys.stderr)
        return 0

    return run_gui()


def cli_toggle():
    """Super+Shift+V entry point. Captures the active window FIRST
    (before the pill can take focus), then toggles the pill process,
    spawning it if needed. The stopping press waits for transcription
    + insertion, so its reply is the final result."""
    window_id = dictation.capture_active_window()
    command = "toggle %s" % (window_id or "-")
    reply = dictation.send_command(command)
    if reply is None:
        # No pill running: spawn it detached, wait for its socket.
        os.makedirs(store.DATA_DIR, exist_ok=True)
        log = open(os.path.join(store.DATA_DIR, "pill.log"), "ab")
        pill = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--pill"],
            stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True)
        deadline = time.time() + 5
        while reply is None and time.time() < deadline:
            if pill.poll() is not None:
                break  # pill died (e.g. no GTK): fail fast, see log
            time.sleep(0.1)
            reply = dictation.send_command(command, timeout=120)
    if reply is None:
        print("VoiceMint pill did not start. Check "
              "~/.local/share/voicemint/pill.log, then run: "
              "voicemint --backends", file=sys.stderr)
        return 1
    print(reply)
    return 1 if reply.startswith("error") else 0


# ---------------------------------------------------------------- pill GUI
def run_pill():
    """Tiny floating dictation pill + single-instance socket server.

    Undecorated, keep-above, skip-taskbar/pager, bottom-center.
    It does take keyboard focus while recording (so Esc cancels and
    clicks land); the target window was captured by --toggle before
    spawning and focus is restored to it before pasting.
    """
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
        from gi.repository import Gtk, Gdk, GLib
    except Exception:
        print("GTK3 (python3-gi) not available for the dictation pill.",
              file=sys.stderr)
        return 1

    import threading

    # Warm worker: model loads once (now, and again on each toggle
    # start in case settings changed / worker died) so stopping
    # dictation does not pay interpreter + model load every time.
    warm_client = txmod.WarmWorkerClient()

    def warm_now():
        try:
            settings = store.get_settings()
            if settings.get("backend") == "tinyasr" \
                    and settings.get("language") in ("en", "hi", "mr"):
                # Preload Turbo pack while the user speaks.
                import threading as _t
                def _warm_turbo():
                    try:
                        import tinyasr_engine as ta
                        ta.get_engine(store.DATA_DIR).warm(
                            settings["language"])
                    except Exception:
                        pass
                _t.Thread(target=_warm_turbo, daemon=True).start()
            elif settings.get("backend") in ("auto",
                                             "faster-whisper") \
                    or settings.get("language") == "auto":
                warm_client.warm_async(effective(settings)["model"])
        except Exception:
            pass

    # Live pill words (Turbo only): tail the recording, stream to a
    # TinyASR session, show provisional text. Display only — the
    # inserted text comes from the final full-context pass. Any
    # failure here = plain pill, dictation unaffected.
    live_ui = {"label": None, "show": None}

    def live_factory(path):
        settings = store.get_settings()
        if settings.get("backend") != "tinyasr":
            return None
        language = settings.get("language")
        if language not in ("en", "hi", "mr"):
            return None
        import tinyasr_engine as ta
        if not ta.is_ready(store.DATA_DIR, language):
            return None
        # Lazy: pack load happens on the tailer thread.
        session = lambda: ta.get_engine(  # noqa: E731
            store.DATA_DIR).live_session(
                language,
                context=settings.get("initial_prompt", ""))

        def on_text(text):
            show = live_ui.get("show")
            if show:
                show(ta.cap_pill_text(text))
        return dictation.LiveTailer(path, session, on_text)

    def transcribe_fn(path, duration):
        text, _backend, _, meta = transcribe_and_save(
            path, duration, warm_client=warm_client)
        return text, meta

    controller = dictation.DictationController(
        recorder_factory=lambda: audiomod.Recorder(new_audio_path()),
        transcribe_fn=transcribe_fn,
        insert_fn=lambda text, win: dictation.insert_text(text, win),
        settings_fn=store.get_settings,
        peak_fn=audiomod.tail_peak,
        on_start=warm_now,
        live_factory=live_factory,
    )
    warm_now()  # preload while idle; first dictation is already warm

    win = Gtk.Window(title="VoiceMint")
    win.set_decorated(False)
    win.set_keep_above(True)
    win.set_skip_taskbar_hint(True)
    win.set_skip_pager_hint(True)
    win.set_type_hint(Gdk.WindowTypeHint.UTILITY)
    win.set_resizable(False)
    # Transparent window + styled inner pill: an opaque window with a
    # CSS border-radius leaves black rectangular corners/border around
    # the pill (Harsh's screenshot). RGBA visual lets only the rounded
    # pill + its soft shadow paint; border_width is shadow room.
    screen = Gdk.Screen.get_default()
    rgba = screen.get_rgba_visual() if screen else None
    if rgba is not None and screen.is_composited():
        win.set_visual(rgba)
    win.set_app_paintable(True)
    win.set_border_width(12)
    win.connect("destroy", Gtk.main_quit)

    css = Gtk.CssProvider()
    css.load_from_data(b"""
        window { background-color: transparent; border: none;
                 box-shadow: none; }
        .pill { background-color: rgba(244, 253, 247, 0.97);
                border: 1px solid rgba(18, 120, 80, 0.16);
                border-radius: 999px;
                box-shadow: 0 8px 28px rgba(10, 40, 28, 0.22); }
        .pill-error { border-radius: 20px; }
        label { color: #17352a; font-size: 13px; }
        .dot-rec { color: #e5484d; font-size: 13px; }
        .dot-done { color: #12a150; font-size: 14px;
                    font-weight: bold; }
        .dot-err { color: #d97706; font-size: 14px; }
        .timer { font-family: monospace; font-weight: bold;
                 font-size: 14px; color: #17352a; }
        .hint { font-size: 12px; color: #41675a; }
        .live { font-size: 13px; color: #2c5f4a; }
        .msg { font-size: 12px; color: #17352a; }
        spinner { color: #12a150; }
    """)
    Gtk.StyleContext.add_provider_for_screen(
        screen, css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

    root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    root.get_style_context().add_class("pill")
    win.add(root)
    row = Gtk.Box(spacing=9)
    row.set_margin_start(16)
    row.set_margin_end(16)
    row.set_margin_top(9)
    row.set_margin_bottom(9)
    dot = Gtk.Label(label="\u25cf")
    dot.get_style_context().add_class("dot-rec")
    spinner = Gtk.Spinner()
    timer_label = Gtk.Label(label="00:00")
    timer_label.get_style_context().add_class("timer")
    # Level meter: 5 mint bars drawn with round caps (the old unicode
    # block bars merged into one ugly black rectangle).
    bars = Gtk.DrawingArea()
    bars.set_size_request(38, 20)
    level_state = {"peak": 0.0}

    def draw_bars(_area, cr):
        import math
        peak = min(1.0, math.sqrt(level_state["peak"] * 2.2))
        heights = (0.4, 0.7, 1.0, 0.7, 0.4)
        cr.set_line_width(4)
        cr.set_line_cap(1)  # cairo LINE_CAP_ROUND
        for i, frac in enumerate(heights):
            h = 4 + 14 * frac * peak
            x = 4 + i * 8
            cr.set_source_rgba(0.07, 0.63, 0.31, 0.28 + 0.72 * peak)
            cr.move_to(x, 10 - h / 2)
            cr.line_to(x, 10 + h / 2)
            cr.stroke()
        return False
    bars.connect("draw", draw_bars)
    hint = Gtk.Label(label="")
    hint.get_style_context().add_class("hint")
    for widget in (dot, spinner, timer_label, bars, hint):
        row.pack_start(widget, False, False, 0)
    root.pack_start(row, False, False, 0)
    # Live provisional words (Turbo): one quiet line, last ~9 words.
    live_label = Gtk.Label(label="", xalign=0)
    live_label.get_style_context().add_class("live")
    live_label.set_margin_start(16)
    live_label.set_margin_end(16)
    live_label.set_margin_bottom(10)
    live_label.set_max_width_chars(52)
    live_label.set_ellipsize(3)  # PANGO_ELLIPSIZE_END
    root.pack_start(live_label, False, False, 0)
    message = Gtk.Label(wrap=True, xalign=0)
    message.get_style_context().add_class("msg")
    message.set_margin_start(16)
    message.set_margin_end(16)
    message.set_margin_bottom(12)
    message.set_size_request(340, -1)
    root.pack_start(message, False, False, 0)

    def fit_and_place():
        _minimum, natural = win.get_preferred_size()
        win.resize(natural.width, natural.height)
        scr = Gdk.Screen.get_default()
        win.move(max(0, (scr.get_width() - natural.width) // 2),
                 max(0, scr.get_height() - natural.height - 28))

    def show_pill(hint_text="", timer=True, meter=True, spinning=False,
                  error=False, show_dot=True):
        win.show_all()
        dot.set_visible(show_dot)
        spinner.set_visible(spinning)
        if spinning:
            spinner.start()
        else:
            spinner.stop()
        timer_label.set_visible(timer)
        bars.set_visible(meter)
        hint.set_text(hint_text)
        hint.set_visible(bool(hint_text))
        live_label.set_visible(False)
        message.set_visible(error)
        ctx = root.get_style_context()
        if error:
            ctx.add_class("pill-error")
        else:
            ctx.remove_class("pill-error")
        fit_and_place()

    def set_dot(text, css_class):
        dot.set_text(text)
        ctx = dot.get_style_context()
        for cls in ("dot-rec", "dot-done", "dot-err"):
            ctx.remove_class(cls)
        ctx.add_class(css_class)
        dot.set_opacity(1.0)

    hide_source = {"id": None}

    def schedule_hide(seconds):
        if hide_source["id"]:
            GLib.source_remove(hide_source["id"])
        def _hide():
            hide_source["id"] = None
            if controller.state in (dictation.IDLE, dictation.DONE,
                                    dictation.ERROR):
                win.hide()
                if controller.state != dictation.IDLE:
                    controller.state = dictation.IDLE
            return False
        hide_source["id"] = GLib.timeout_add_seconds(seconds, _hide)

    def show_live(text):
        def apply():
            if controller.state == dictation.RECORDING and text:
                live_label.set_text(text)
                if not live_label.get_visible():
                    live_label.set_visible(True)
                    fit_and_place()
            return False
        GLib.idle_add(apply)
    live_ui["show"] = show_live

    def on_state(state, msg):
        def apply():
            if state == dictation.RECORDING:
                # Small clean pill only: pulsing dot, timer, level
                # bars. No language/model/shortcut text (Harsh asked).
                set_dot("\u25cf", "dot-rec")
                timer_label.set_text("00:00")
                level_state["peak"] = 0.0
                live_label.set_text("")
                message.set_text("")
                show_pill()
                win.present()  # focus: Esc/click work; restored later
            elif state == dictation.TRANSCRIBING:
                show_pill(hint_text="Transcribing\u2026", timer=False,
                          meter=False, spinning=True, show_dot=False)
            elif state == dictation.DONE:
                set_dot("\u2713", "dot-done")
                show_pill(hint_text=msg or "Inserted", timer=False,
                          meter=False)
                schedule_hide(6 if ("clipping" in (msg or "")
                                    or "Whisper" in (msg or ""))
                              else 2)
            elif state == dictation.ERROR:
                set_dot("\u26a0", "dot-err")
                message.set_text(msg)
                show_pill(timer=False, meter=False, error=True)
                win.present()
                schedule_hide(10)
            else:  # idle / cancelled
                if msg:
                    set_dot("\u25cf", "dot-rec")
                    show_pill(hint_text=msg, timer=False, meter=False)
                    schedule_hide(2)
                else:
                    win.hide()
            return False
        GLib.idle_add(apply)
    controller._on_state = on_state

    def pill_tick():
        if controller.state == dictation.RECORDING:
            result = controller.tick()
            if result:
                peak, elapsed = result
                secs = int(elapsed)
                timer_label.set_text("%02d:%02d"
                                     % (secs // 60, secs % 60))
                dot.set_opacity(1.0 if int(elapsed * 2) % 2 == 0
                                else 0.35)
                # Smooth decay so bars fall gently, not flicker.
                level_state["peak"] = max(
                    peak, level_state["peak"] * 0.55)
                bars.queue_draw()
        return True
    GLib.timeout_add(200, pill_tick)

    def do_toggle():
        threading.Thread(target=controller.toggle, daemon=True).start()

    def on_click(_win, _event):
        if controller.state == dictation.RECORDING:
            do_toggle()  # click pill = stop + insert
        elif controller.state in (dictation.ERROR, dictation.DONE):
            controller.cancel()  # dismiss
            win.hide()
        return True
    win.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
    win.connect("button-press-event", on_click)

    def on_key(_win, event):
        if event.keyval == Gdk.KEY_Escape:
            if controller.state == dictation.RECORDING:
                threading.Thread(target=controller.cancel,
                                 daemon=True).start()
            else:
                controller.cancel()
                win.hide()
            return True
        return False
    win.connect("key-press-event", on_key)

    def serve():
        if not dictation.serve_socket(controller):
            # Another pill already owns the socket; exit quietly.
            GLib.idle_add(Gtk.main_quit)
    threading.Thread(target=serve, daemon=True).start()

    win.hide()  # idle until first --toggle
    Gtk.main()
    return 0


# --------------------------------------------------------------------- GUI
def run_gui():
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk, GLib
    except Exception:
        print("GTK3 (python3-gi) not available — CLI still works:\n"
              "  voicemint --record 10\n"
              "  voicemint --file audio.wav\n"
              "  voicemint --history", file=sys.stderr)
        return 1

    settings = store.get_settings()
    state = {"recorder": None, "timer_id": None, "audio_path": ""}

    win = Gtk.Window(title="VoiceMint")
    win.set_default_size(560, 640)
    win.set_border_width(14)
    win.connect("destroy", Gtk.main_quit)

    root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
    win.add(root)

    title = Gtk.Label()
    title.set_markup("<span size='xx-large' weight='bold'>🎙 VoiceMint</span>"
                     "\n<span>Speak → text, 100% local. Nothing leaves "
                     "this machine.</span>"
                     "\n<span><b>Dictate anywhere:</b> bind Super+Shift+V "
                     "to <b>voicemint --toggle</b> — press it in any "
                     "app, speak to the pill, press again and the text "
                     "lands in that app. This window is settings, "
                     "history and setup.</span>")
    root.pack_start(title, False, False, 0)

    # engine status + one-click setup when no engine is installed
    status = Gtk.Label(wrap=True, xalign=0)
    setup_btn = Gtk.Button(
        label="⚙  Set up transcription engine  (%s)" % txmod.SETUP_COMMAND)

    def update_status():
        found = txmod.detect_backends()
        engines = [n for n in txmod.BACKEND_ORDER if found[n]]
        rec_name, _ = audiomod.find_recorder()
        if engines and rec_name:
            status.set_text("Engine: %s · Recorder: %s"
                            % (engines[0], rec_name))
            setup_btn.hide()
        elif not rec_name:
            status.set_text("⚠ " + audiomod.INSTALL_HINT)
            setup_btn.hide()
        else:
            status.set_text(
                "⚠ No Whisper engine yet — recording, playback and "
                "history still work, transcription does not.\n"
                "Fix (one-time, no sudo):  %s\n"
                "…or click the button below; it creates VoiceMint's "
                "venv and installs faster-whisper + the model."
                % txmod.SETUP_COMMAND)
            setup_btn.show()
        return found

    root.pack_start(status, False, False, 0)
    root.pack_start(setup_btn, False, False, 0)

    # language + model pickers
    pickers = Gtk.Box(spacing=8)
    lang_combo = Gtk.ComboBoxText()
    for lang, label in (("auto", "Auto-detect"), ("en", "English"),
                        ("hi", "Hindi"), ("mr", "Marathi")):
        lang_combo.append(lang, label)
    lang_combo.set_active_id(settings["language"])
    quality_combo = Gtk.ComboBoxText()
    for quality, label in (
            ("fast", "Fast — tiny, beam 1 (quickest, least accurate)"),
            ("balanced", "Balanced — base, beam 1 (recommended)"),
            ("accurate", "Accurate — small, beam 5 (best hi/mr, slower)")):
        quality_combo.append(quality, label)
    quality_combo.set_active_id(
        settings.get("quality") or txmod.DEFAULT_QUALITY)
    pickers.pack_start(Gtk.Label(label="Language"), False, False, 0)
    pickers.pack_start(lang_combo, True, True, 0)
    pickers.pack_start(Gtk.Label(label="Quality"), False, False, 0)
    pickers.pack_start(quality_combo, True, True, 0)
    root.pack_start(pickers, False, False, 0)

    def persist(*_):
        quality = quality_combo.get_active_id() or txmod.DEFAULT_QUALITY
        store.set_setting("language", lang_combo.get_active_id() or "auto")
        store.set_setting("quality", quality)
        # Keep model in sync so --backends/setup agree with quality.
        store.set_setting(
            "model", txmod.QUALITY_PROFILES[quality]["model"])
    lang_combo.connect("changed", persist)
    quality_combo.connect("changed", persist)

    # Engine picker: Turbo (default, live pill words) vs Whisper
    # (fallback). Turbo needs explicit language + one-time packs;
    # Auto language / missing packs / Turbo failure all fall back
    # to Whisper for that dictation. Picking here sets the
    # migration flag, so a manual Whisper choice never flips back.
    engine_row = Gtk.Box(spacing=8)
    engine_combo = Gtk.ComboBoxText()
    engine_combo.append("tinyasr",
                        "Turbo — TinyASR (default, live pill words)")
    engine_combo.append("auto", "Whisper (fallback)")
    engine_combo.set_active_id(
        "tinyasr" if settings.get("backend") == "tinyasr" else "auto")

    def _engine_changed(combo):
        store.set_setting("backend", combo.get_active_id() or "auto")
        store.set_setting("turbo_default_migrated", "1")
    engine_combo.connect("changed", _engine_changed)
    engine_row.pack_start(Gtk.Label(label="Engine"), False, False, 0)
    engine_row.pack_start(engine_combo, True, True, 0)
    root.pack_start(engine_row, False, False, 0)

    # Names/jargon prompt: biases Whisper toward these spellings.
    prompt_row = Gtk.Box(spacing=8)
    prompt_entry = Gtk.Entry(
        text=settings.get("initial_prompt", ""),
        placeholder_text="Names/jargon, e.g. Harsh, VIT, AIML")
    prompt_entry.connect(
        "changed",
        lambda entry: store.set_setting("initial_prompt",
                                        entry.get_text()))
    prompt_row.pack_start(Gtk.Label(label="Names/jargon"), False, False, 0)
    prompt_row.pack_start(prompt_entry, True, True, 0)
    root.pack_start(prompt_row, False, False, 0)

    # Custom-words fix list: heard = wanted, ";" separated.
    words_row = Gtk.Box(spacing=8)
    words_entry = Gtk.Entry(
        text=settings.get("custom_words", ""),
        placeholder_text="voicemen = VoiceMint; add more with ;")
    words_entry.connect(
        "changed",
        lambda entry: store.set_setting("custom_words",
                                        entry.get_text()))
    words_row.pack_start(Gtk.Label(label="Fix words"), False, False, 0)
    words_row.pack_start(words_entry, True, True, 0)
    root.pack_start(words_row, False, False, 0)

    # dictation auto-stop (default off: second Super+Shift+V stops)
    auto_stop = Gtk.CheckButton(
        label="Dictation pill: auto-stop after 2.5s of silence "
              "(off = press Super+Shift+V again to insert)")
    try:
        auto_stop.set_active(
            float(settings.get("dictation_auto_stop", 0)) > 0)
    except Exception:
        auto_stop.set_active(False)
    auto_stop.connect(
        "toggled",
        lambda btn: store.set_setting(
            "dictation_auto_stop", "2.5" if btn.get_active() else "0"))
    root.pack_start(auto_stop, False, False, 0)

    # big record button + timer
    record_btn = Gtk.Button(label="●  Record")
    record_btn.set_size_request(-1, 64)
    timer_label = Gtk.Label(label="00:00")
    root.pack_start(record_btn, False, False, 0)
    root.pack_start(timer_label, False, False, 0)

    # transcript
    scroller = Gtk.ScrolledWindow()
    scroller.set_vexpand(True)
    text_view = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
    text_view.get_buffer().set_text("Your transcript will appear here. "
                                    "It stays editable before you copy/type.")
    scroller.add(text_view)
    root.pack_start(scroller, True, True, 0)

    def buffer_text():
        buf = text_view.get_buffer()
        return buf.get_text(buf.get_start_iter(), buf.get_end_iter(), True)

    def set_text(value):
        text_view.get_buffer().set_text(value)

    feedback = Gtk.Label(wrap=True, xalign=0)
    root.pack_start(feedback, False, False, 0)

    def on_setup(_btn):
        setup_btn.set_sensitive(False)
        feedback.set_text("Setting up engine — creating venv, installing "
                          "faster-whisper, downloading model. "
                          "This takes a few minutes once...")

        def log(line):
            GLib.idle_add(lambda: (feedback.set_text(str(line)), False)[1])

        def work():
            try:
                txmod.run_setup(
                    model=effective(store.get_settings())["model"],
                    log=log)
                def done():
                    update_status()
                    feedback.set_text("Engine ready ✓ — press Record "
                                      "and speak.")
                    return False
                GLib.idle_add(done)
            except txmod.TranscribeError as exc:
                def failed(msg=str(exc)):
                    setup_btn.set_sensitive(True)
                    feedback.set_text(msg)
                    return False
                GLib.idle_add(failed)
        import threading
        threading.Thread(target=work, daemon=True).start()
    setup_btn.connect("clicked", on_setup)

    # action buttons
    actions = Gtk.Box(spacing=8)
    copy_btn = Gtk.Button(label="Copy")
    type_btn = Gtk.Button(label="Type into window (3s)")
    play_btn = Gtk.Button(label="▶ Play recording")
    actions.pack_start(copy_btn, True, True, 0)
    actions.pack_start(type_btn, True, True, 0)
    actions.pack_start(play_btn, True, True, 0)
    root.pack_start(actions, False, False, 0)

    def on_copy(_btn):
        text = buffer_text().strip()
        tool = copy_text(text)
        if not tool:
            # GTK clipboard fallback
            from gi.repository import Gdk
            clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
            clip.set_text(text, -1)
            clip.store()
            tool = "GTK"
        feedback.set_text("Copied via %s." % tool)
    copy_btn.connect("clicked", on_copy)

    def on_type(_btn):
        text = buffer_text().strip()
        feedback.set_text("Switch to your target window — typing in 3s...")
        def do_type():
            if type_text(text):
                feedback.set_text("Typed via xdotool.")
            else:
                copy_text(text)
                feedback.set_text("xdotool not available — copied instead. "
                                  "Install: sudo apt install xdotool")
            return False
        GLib.timeout_add_seconds(3, do_type)
    type_btn.connect("clicked", on_type)

    def on_play(_btn):
        path = state["audio_path"]
        if path and os.path.isfile(path):
            try:
                audiomod.play(path)
                feedback.set_text("Playing %s" % os.path.basename(path))
            except audiomod.AudioError as exc:
                feedback.set_text(str(exc))
        else:
            feedback.set_text("No recording yet in this session.")
    play_btn.connect("clicked", on_play)

    # history
    hist_box = Gtk.Box(spacing=8)
    search_entry = Gtk.Entry(placeholder_text="Search history...")
    hist_box.pack_start(search_entry, True, True, 0)
    root.pack_start(hist_box, False, False, 0)
    hist_scroller = Gtk.ScrolledWindow()
    hist_scroller.set_size_request(-1, 150)
    hist_list = Gtk.ListBox()
    hist_scroller.add(hist_list)
    root.pack_start(hist_scroller, False, False, 0)

    def refresh_history(*_):
        for child in hist_list.get_children():
            hist_list.remove(child)
        query = search_entry.get_text().strip()
        rows = (store.search_history(query) if query
                else store.list_history(30))
        for row in rows:
            stamp = time.strftime("%d %b %H:%M",
                                  time.localtime(row["created_at"]))
            line = Gtk.Box(spacing=6)
            label = Gtk.Label(label="%s · %s" % (stamp, row["text"][:80]),
                              xalign=0, wrap=True)
            line.pack_start(label, True, True, 0)
            for caption, handler in (
                    ("Copy", lambda _b, r=row: (copy_text(r["text"]),
                                                 feedback.set_text("Copied."))),
                    ("Load", lambda _b, r=row: set_text(r["text"])),
                    ("✕", lambda _b, r=row: (store.delete_entry(r["id"]),
                                              refresh_history()))):
                btn = Gtk.Button(label=caption)
                btn.connect("clicked", handler)
                line.pack_start(btn, False, False, 0)
            hist_list.add(line)
        hist_list.show_all()
    search_entry.connect("changed", refresh_history)
    refresh_history()

    # recording flow
    def tick():
        rec = state["recorder"]
        if rec and rec.recording:
            secs = int(rec.elapsed)
            timer_label.set_text("%02d:%02d" % (secs // 60, secs % 60))
            return True
        if rec:
            # Recorder died mid-recording: finish now so the error
            # (with its stderr) surfaces instead of a frozen Stop
            # button that looks like it is still recording.
            finish_recording()
        return False

    def finish_recording():
        rec = state["recorder"]
        state["recorder"] = None
        record_btn.set_label("●  Record")
        record_btn.set_sensitive(True)
        try:
            path, duration = rec.stop()
        except audiomod.AudioError as exc:
            timer_label.set_text("00:00")
            feedback.set_text(str(exc))
            return
        state["audio_path"] = path
        feedback.set_text("Transcribing locally... (first run may download "
                          "the model)")
        current = store.get_settings()

        def work():
            try:
                text, backend, _, meta = transcribe_and_save(
                    path, duration, current)
                def done():
                    set_text(text)
                    if current.get("auto_copy") == "1":
                        copy_text(text)
                    note = (" ⚠ Mic clipping — lower input level "
                            "to 50–70%." if meta.get("clipping")
                            else "")
                    if meta.get("fallback_note"):
                        note += " " + meta["fallback_note"] + "."
                    feedback.set_text(
                        "Done via %s in %.1fs — copied, saved to "
                        "history.%s"
                        % (backend,
                           meta.get("transcribe_seconds") or 0, note))
                    refresh_history()
                    return False
                GLib.idle_add(done)
            except txmod.TranscribeError as exc:
                store.add_entry("(not transcribed — no Whisper engine)",
                                language=current["language"],
                                model=effective(current)["model"],
                                backend="none",
                                audio_path=path, duration=duration)
                def failed(msg=str(exc)):
                    feedback.set_text(msg + "\nRecording kept — Play button "
                                            "still works.")
                    refresh_history()
                    return False
                GLib.idle_add(failed)
        import threading
        threading.Thread(target=work, daemon=True).start()

    def on_record(_btn):
        if state["recorder"]:
            # Recording, or died mid-recording: either way finish and
            # surface whatever happened instead of starting over it.
            finish_recording()
            return
        rec = audiomod.Recorder(new_audio_path())
        record_btn.set_sensitive(False)
        record_btn.set_label("…  Starting")
        feedback.set_text("Starting recorder...")
        try:
            # Blocks ~0.4s polling for immediate recorder death, so
            # a dead mic errors here instead of faking a recording.
            rec.start()
        except audiomod.AudioError as exc:
            state["recorder"] = None
            record_btn.set_label("●  Record")
            record_btn.set_sensitive(True)
            timer_label.set_text("00:00")
            feedback.set_text(str(exc))
            return
        state["recorder"] = rec
        record_btn.set_label("■  Stop")
        record_btn.set_sensitive(True)
        timer_label.set_text("00:00")
        note = ""
        if rec.failures:
            note = " (%s failed, fell back)" % rec.failures[0].split(":")[0]
        feedback.set_text("Recording with %s%s... speak now, then "
                          "press Stop." % (rec.recorder, note))
        GLib.timeout_add(250, tick)
    record_btn.connect("clicked", on_record)

    win.show_all()
    update_status()  # after show_all, so the Setup button can hide
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
