#!/usr/bin/env python3
"""VoiceMint tests — fake recorder + fake whisper, no mic/GTK needed."""
import math
import os
import stat
import struct
import sys
import tempfile
import time
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import audio
import dictation
import store
import transcribe

PASS = []
FAIL = []


def check(name, condition):
    (PASS if condition else FAIL).append(name)
    print(("PASS " if condition else "FAIL ") + name)


def make_stub(folder, name, body):
    path = os.path.join(folder, name)
    with open(path, "w") as fh:
        fh.write("#!/bin/sh\n" + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


def main():
    tmp = tempfile.mkdtemp(prefix="voicemint-test-")
    # Isolate venv/cache detection from the real ~/.local/share/voicemint
    os.environ["VOICEMINT_DATA_DIR"] = os.path.join(tmp, "data")
    db = os.path.join(tmp, "history.db")
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir)

    # --- store CRUD / search / settings ---
    eid = store.add_entry("hello mint world", language="en", model="base",
                          backend="fake", db_path=db)
    store.add_entry("namaste dost", language="hi", model="small",
                    backend="fake", db_path=db)
    check("store add+list", len(store.list_history(db_path=db)) == 2)
    check("store search hit", len(store.search_history("mint", db_path=db)) == 1)
    check("store search miss", len(store.search_history("zzz", db_path=db)) == 0)
    store.set_setting("language", "mr", db_path=db)
    check("settings persist", store.get_settings(db_path=db)["language"] == "mr")
    check("settings default model", store.get_settings(db_path=db)["model"] == "base")
    store.delete_entry(eid, db_path=db)
    check("store delete", len(store.list_history(db_path=db)) == 1)

    # --- fake recorder (parecord stub writes bytes, sleeps) ---
    make_stub(bindir, "parecord",
              'for last; do :; done\n'
              'printf "RIFFfakewavdata" > "$last"\n'
              'trap "exit 0" INT TERM\n'
              'while true; do sleep 0.2; done\n')
    old_path = os.environ["PATH"]
    os.environ["PATH"] = bindir + os.pathsep + old_path
    try:
        name, _ = audio.find_recorder()
        check("recorder detected (parecord stub)", name == "parecord")
        out = os.path.join(tmp, "rec.wav")
        path, duration = audio.record_seconds(0.6, out)
        check("record_seconds produced file",
              os.path.isfile(path) and os.path.getsize(path) > 0)
        check("record duration tracked", duration >= 0.5)
        cmd = audio.record_command("arecord", out)
        check("arecord argv 16k mono", "16000" in cmd and "-c" in cmd)

        # --- fake openai-whisper stub ---
        make_stub(bindir, "whisper",
                  'outdir=""; prev=""\n'
                  'for a in "$@"; do if [ "$prev" = "--output_dir" ]; then outdir="$a"; fi; prev="$a"; done\n'
                  'base=$(basename "$1" .wav)\n'
                  'printf "fake transcript text\\n" > "$outdir/$base.txt"\n')
        found = transcribe.detect_backends()
        check("openai-whisper stub detected", found["openai-whisper"])
        text, backend = transcribe.transcribe(out, language="en",
                                              model="base")
        check("transcribe via stub", text == "fake transcript text")
        check("backend reported", backend == "openai-whisper")

        # --- missing file error ---
        try:
            transcribe.transcribe(os.path.join(tmp, "nope.wav"))
            check("missing audio raises", False)
        except transcribe.TranscribeError:
            check("missing audio raises", True)
    finally:
        os.environ["PATH"] = old_path

    # --- no engine: graceful install options (empty PATH) ---
    empty = os.path.join(tmp, "empty")
    os.makedirs(empty)
    os.environ["PATH"] = empty
    # hide faster_whisper module detection side-effect: it is genuinely
    # absent in sandbox; if present on dev machine this check is skipped.
    try:
        if transcribe._faster_whisper_available():
            print("SKIP no-engine check (faster_whisper installed here)")
        else:
            try:
                transcribe.transcribe(out)
                check("no-engine raises with options", False)
            except transcribe.TranscribeError as exc:
                msg = str(exc)
                check("no-engine raises with setup command",
                      "voicemint --setup" in msg
                      and "does NOT work" in msg  # pipx warning present
                      and "whisper.cpp" in msg)
            check("no recorder detected", audio.find_recorder()[0] is None)
    finally:
        os.environ["PATH"] = old_path

    # --- venv detection with fake dirs (no network, no real venv) ---
    check("venv path under data dir",
          transcribe.venv_dir() == os.path.join(tmp, "data", "venv"))
    check("no venv -> no faster python (sandbox)",
          transcribe.faster_whisper_python() is None
          or transcribe._system_can_import_faster())
    fake_bin = os.path.join(transcribe.venv_dir(), "bin")
    os.makedirs(fake_bin)
    # Stub "python" that pretends faster_whisper imports fine.
    make_stub(fake_bin, "python", "exit 0\n")
    check("venv python importable -> detected",
          transcribe.python_can_import_faster(transcribe.venv_python()))
    check("faster python prefers venv",
          transcribe.faster_whisper_python() == transcribe.venv_python())
    argv = transcribe.faster_whisper_argv(out, "hi", "small")
    check("faster argv uses venv python",
          argv[0] == transcribe.venv_python()
          and argv[3:6] == [out, "small", "hi"]
          and argv[6] == "1")  # beam_size
    check("positive probe cached",
          os.path.isfile(os.path.join(tmp, "data", "engine-cache.json"))
          and transcribe._cached_ok(transcribe.venv_python()))
    # A venv python that cannot import must NOT count as an engine
    # (the old pipx false-positive), and must not be cached positive.
    make_stub(fake_bin, "python", "exit 1\n")
    os.remove(os.path.join(tmp, "data", "engine-cache.json"))
    check("non-importing venv python rejected",
          not transcribe.python_can_import_faster(transcribe.venv_python()))
    check("negative probe not cached",
          not transcribe._cached_ok(transcribe.venv_python()))

    # --- backend pick order (injected detection results) ---
    all_found = {"whisper.cpp": True, "openai-whisper": True,
                 "faster-whisper": True}
    check("pick order cpp first",
          transcribe.pick_backend(found=all_found) == "whisper.cpp")
    check("pick order openai second",
          transcribe.pick_backend(found=dict(all_found,
                                             **{"whisper.cpp": False}))
          == "openai-whisper")
    check("pick order faster last",
          transcribe.pick_backend(found={"whisper.cpp": False,
                                         "openai-whisper": False,
                                         "faster-whisper": True})
          == "faster-whisper")
    check("pick none when empty",
          transcribe.pick_backend(found={"whisper.cpp": False,
                                         "openai-whisper": False,
                                         "faster-whisper": False}) is None)
    try:
        transcribe.pick_backend("faster-whisper",
                                found={"faster-whisper": False})
        check("pinned missing backend raises", False)
    except transcribe.TranscribeError as exc:
        check("pinned missing backend raises",
              "voicemint --setup" in str(exc))

    # --- next_step exact commands ---
    none_found = {"whisper.cpp": False, "openai-whisper": False,
                  "faster-whisper": False}
    check("next step no recorder -> apt",
          "sudo apt install pulseaudio-utils"
          in transcribe.next_step(none_found, None))
    check("next step no engine -> setup",
          "voicemint --setup"
          in transcribe.next_step(none_found, "parecord"))
    check("next step ready -> record",
          "voicemint --record 5" in transcribe.next_step(
              {"whisper.cpp": False, "openai-whisper": True,
               "faster-whisper": False}, "parecord"))

    # --- setup command construction + fake-runner flow ---
    cmds = transcribe.setup_commands(python="/usr/bin/python3",
                                     target_venv="/tmp/vm-venv")
    check("setup creates venv first",
          cmds[0] == ["/usr/bin/python3", "-m", "venv", "/tmp/vm-venv"])
    check("setup pip-installs into venv python",
          cmds[1] == ["/tmp/vm-venv/bin/python", "-m", "pip", "install",
                      "--upgrade", "faster-whisper", "av", "numpy"])
    check("setup uses no sudo",
          all("sudo" not in argv for argv in cmds))

    # Fresh data dir; fake runner simulates venv+pip+verify+prefetch.
    os.environ["VOICEMINT_DATA_DIR"] = os.path.join(tmp, "data2")
    calls = []

    def fake_runner(argv):
        calls.append(argv)
        if argv[1:3] == ["-m", "venv"]:
            bindir2 = os.path.join(argv[3], "bin")
            os.makedirs(bindir2, exist_ok=True)
            make_stub(bindir2, "python", "exit 0\n")
        return 0

    logs = []
    result = transcribe.run_setup(model="base", log=logs.append,
                                  runner=fake_runner)
    check("setup returns venv python",
          result == transcribe.venv_python())
    check("setup ran venv, pip, verify in order",
          calls[0][1:3] == ["-m", "venv"]
          and calls[1][1:4] == ["-m", "pip", "install"]
          and calls[2][1] == "-c")
    check("setup prefetches model",
          any("WhisperModel" in " ".join(map(str, c)) for c in calls))
    check("setup verifies synthetic WAV transcription",
          any("synthetic" in " ".join(map(str, c))
              and "_load_audio" in " ".join(map(str, c)) for c in calls))
    check("setup logs next commands",
          any("voicemint --backends" in line for line in logs))

    # Already-installed: --setup is the repair path, so it still
    # upgrades faster-whisper/av/numpy together (version-mismatch
    # fix) and verifies the decode path; no venv recreation.
    calls.clear()
    transcribe.run_setup(log=lambda *_: None, runner=fake_runner,
                         prefetch=False)
    check("setup repair upgrades + verifies when installed",
          bool(calls)
          and all(c[1:3] != ["-m", "venv"] for c in calls)
          and calls[0][1:4] == ["-m", "pip", "install"]
          and "av" in calls[0] and "numpy" in calls[0]
          and any("synthetic" in " ".join(map(str, c)) for c in calls))

    # venv creation failure -> exact apt fix in the error
    os.environ["VOICEMINT_DATA_DIR"] = os.path.join(tmp, "data3")
    try:
        transcribe.run_setup(log=lambda *_: None,
                             runner=lambda argv: 1, prefetch=False)
        check("setup venv failure raises", False)
    except transcribe.TranscribeError as exc:
        check("setup venv failure raises",
              "sudo apt install python3-venv" in str(exc)
              and "voicemint --setup" in str(exc))

    # --- record-button hardening: immediate failure, fallback, stderr ---
    def write_wav(path, amplitude, seconds=0.5, rate=16000):
        frames = int(seconds * rate)
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"".join(
                struct.pack("<h", int(amplitude * math.sin(
                    2 * math.pi * 440 * i / rate)))
                for i in range(frames)))

    def make_py_stub(folder, name, body):
        path = os.path.join(folder, name)
        with open(path, "w") as fh:
            fh.write("#!%s\n" % sys.executable + body)
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        return path

    # wav_stats on synthetic WAVs (loud + silent)
    loud = os.path.join(tmp, "loud.wav")
    write_wav(loud, 16384)
    stats = audio.wav_stats(loud)
    check("wav_stats duration/rate", abs(stats["duration"] - 0.5) < 0.01
          and stats["rate"] == 16000 and stats["frames"] == 8000)
    check("wav_stats peak ~0.5", 0.48 < stats["peak"] < 0.52
          and -6.5 < stats["peak_dbfs"] < -5.5)
    silent_wav = os.path.join(tmp, "silent.wav")
    write_wav(silent_wav, 0)
    check("wav_stats silent peak 0",
          audio.wav_stats(silent_wav)["peak"] == 0.0)
    try:
        audio.wav_stats(os.path.join(tmp, "loud.wav") + ".nope")
        check("wav_stats missing raises", False)
    except audio.AudioError:
        check("wav_stats missing raises", True)

    # Recorder stub (python): writes a real WAV to its last argument,
    # then stays alive until stopped. Amplitude via env var.
    recorder_body = (
        "import math, os, struct, sys, time, wave\n"
        "amp = int(os.environ.get('FAKE_AMP', '16384'))\n"
        "path = sys.argv[-1]\n"
        "with wave.open(path, 'wb') as wav:\n"
        "    wav.setnchannels(1); wav.setsampwidth(2)\n"
        "    wav.setframerate(16000)\n"
        "    wav.writeframes(b''.join(struct.pack('<h', int(\n"
        "        amp * math.sin(2 * math.pi * 440 * i / 16000)))\n"
        "        for i in range(8000)))\n"
        "while True: time.sleep(0.2)\n")

    bindir2 = os.path.join(tmp, "bin2")
    os.makedirs(bindir2)
    make_stub(bindir2, "parecord",
              'echo "Connection failure: Connection refused" >&2\n'
              'exit 1\n')
    make_py_stub(bindir2, "arecord", recorder_body)
    os.environ["PATH"] = bindir2
    try:
        check("find_recorders fallback order",
              [n for n, _ in audio.find_recorders()]
              == ["parecord", "arecord"])
        rec = audio.Recorder(os.path.join(tmp, "fallback.wav"))
        used = rec.start()
        check("immediate-fail falls back to arecord", used == "arecord")
        check("fallback failure recorded with stderr",
              len(rec.failures) == 1
              and "parecord" in rec.failures[0]
              and "Connection refused" in rec.failures[0])
        time.sleep(0.2)
        path, _dur = rec.stop()
        check("fallback recording produced audio",
              audio.wav_stats(path)["peak"] > 0.4)

        # mic-test through the same fallback chain
        result = audio.mic_test(0.8, os.path.join(tmp, "mic.wav"))
        check("mic_test reports recorder+size+peak",
              result["recorder"] == "arecord" and result["size"] > 0
              and result["peak"] > 0.4 and not result["silent"]
              and len(result["failures"]) == 1)
        os.environ["FAKE_AMP"] = "0"
        result = audio.mic_test(0.8, os.path.join(tmp, "mic-silent.wav"))
        check("mic_test detects silence", result["silent"]
              and result["peak"] == 0.0)
        del os.environ["FAKE_AMP"]
    finally:
        os.environ["PATH"] = old_path

    # All recorders fail immediately: error carries names+stderr+fix
    bindir3 = os.path.join(tmp, "bin3")
    os.makedirs(bindir3)
    make_stub(bindir3, "parecord",
              'echo "No default source" >&2\nexit 1\n')
    make_stub(bindir3, "arecord",
              'echo "audio open error: No such device" >&2\nexit 1\n')
    make_stub(bindir3, "ffmpeg",
              'echo "Connection refused" >&2\nexit 1\n')
    os.environ["PATH"] = bindir3
    try:
        audio.Recorder(os.path.join(tmp, "allfail.wav")).start()
        check("all recorders fail raises", False)
    except audio.AudioError as exc:
        msg = str(exc)
        check("all-fail error names every recorder + stderr",
              "parecord" in msg and "No default source" in msg
              and "arecord" in msg and "No such device" in msg
              and "ffmpeg" in msg)
        check("all-fail error gives exact fix",
              "voicemint --mic-test" in msg
              and "Sound -> Input" in msg)
    finally:
        os.environ["PATH"] = old_path

    # Recorder dying mid-recording: stop() surfaces it, no fake success
    bindir4 = os.path.join(tmp, "bin4")
    os.makedirs(bindir4)
    make_py_stub(bindir4, "parecord",
                 "import sys, time\n"
                 "time.sleep(0.7)\n"
                 "print('stream died: device unplugged', file=sys.stderr)\n"
                 "sys.exit(1)\n")
    os.environ["PATH"] = bindir4
    try:
        rec = audio.Recorder(os.path.join(tmp, "died.wav"))
        rec.start()  # survives the 0.4s startup poll, dies at 0.7s
        time.sleep(0.6)
        check("mid-recording death detected", not rec.recording)
        try:
            rec.stop()
            check("mid-recording death stop raises", False)
        except audio.AudioError as exc:
            check("mid-recording death stop raises",
                  "device unplugged" in str(exc))
    finally:
        os.environ["PATH"] = old_path

    # default source via pactl stub (+ muted detection)
    bindir5 = os.path.join(tmp, "bin5")
    os.makedirs(bindir5)
    make_stub(bindir5, "pactl",
              'if [ "$1" = "get-default-source" ]; then\n'
              '  echo "alsa_input.pci.test.analog-stereo"\n'
              'elif [ "$1" = "get-source-mute" ]; then\n'
              '  echo "Mute: yes"\n'
              'fi\n')
    os.environ["PATH"] = bindir5
    try:
        check("default_source via pactl",
              audio.default_source()
              == "alsa_input.pci.test.analog-stereo")
        check("default_source_muted via pactl",
              audio.default_source_muted() is True)
    finally:
        os.environ["PATH"] = old_path
    os.environ["PATH"] = empty
    try:
        check("default_source None without pactl",
              audio.default_source() is None
              and audio.default_source_muted() is None)
    finally:
        os.environ["PATH"] = old_path

    # --- dictation: window capture, paste/type/clipboard insertion ---
    calls = []

    def fake_runner_factory(clipboard="old clipboard", activate_rc=0,
                            key_rc=0, type_rc=0):
        def runner(argv, input_text=None, timeout=10):
            calls.append((list(argv), input_text))
            if argv[:2] == ["xdotool", "getactivewindow"]:
                return (0, "12345\n", "")
            if argv[0] == "xclip" and "-o" in argv:
                return (0, clipboard, "")
            if argv[0] == "xclip":
                return (0, "", "")
            if argv[:2] == ["xdotool", "windowactivate"]:
                return (activate_rc, "", "")
            if argv[:2] == ["xdotool", "key"]:
                return (key_rc, "", "")
            if argv[:2] == ["xdotool", "type"]:
                return (type_rc, "", "type failed" if type_rc else "")
            return (0, "", "")
        return runner

    def which_all(name):
        return "/usr/bin/" + name

    calls.clear()
    check("capture active window argv",
          dictation.capture_active_window(fake_runner_factory(),
                                          which_all) == "12345"
          and calls[0][0] == ["xdotool", "getactivewindow"])
    check("capture window None without xdotool",
          dictation.capture_active_window(fake_runner_factory(),
                                          lambda n: None) is None)

    calls.clear()
    result = dictation.insert_text(
        "hello, world!", "12345", runner=fake_runner_factory(),
        which=which_all, sleep=lambda s: None)
    argvs = [c[0] for c in calls]
    check("insert prefers paste + restores clipboard",
          result["method"] == "paste" and result["restored"]
          and ["xdotool", "windowactivate", "--sync", "12345"] in argvs
          and ["xdotool", "key", "--clearmodifiers", "ctrl+v"] in argvs
          and calls[-1][1] == "old clipboard")
    check("paste sets transcript before Ctrl+V",
          [c[1] for c in calls if c[0][0] == "xclip"]
          == [None, "hello, world!", "old clipboard"])

    calls.clear()
    result = dictation.insert_text(
        "typed text", "999", runner=fake_runner_factory(),
        which=lambda n: "/usr/bin/xdotool" if n == "xdotool" else None,
        sleep=lambda s: None)
    check("insert falls back to xdotool type without xclip",
          result["method"] == "type"
          and any(c[0][:2] == ["xdotool", "type"] and c[0][-1] == "typed text"
                  for c in calls))

    result = dictation.insert_text(
        "copied text", "999", runner=fake_runner_factory(),
        which=lambda n: "/usr/bin/xclip" if n == "xclip" else None,
        sleep=lambda s: None)
    check("insert without xdotool copies + exact fix",
          result["method"] == "clipboard"
          and "sudo apt install xdotool" in result["message"])

    result = dictation.insert_text(
        "orphan text", "999",
        runner=fake_runner_factory(activate_rc=1),
        which=which_all, sleep=lambda s: None)
    check("insert window-gone copies for manual Ctrl+V",
          result["method"] == "clipboard"
          and "Ctrl+V" in result["message"])

    # --- dictation controller state machine ---
    class FakeRecorder:
        def __init__(self, fail_start=False):
            self.out_path = os.path.join(tmp, "dictation.wav")
            self.recorder = "parecord"
            self.failures = []
            self.elapsed = 0.0
            self.recording = False
            self.cancelled = False
            self.fail_start = fail_start

        def start(self):
            if self.fail_start:
                raise audio.AudioError(
                    "parecord: exited immediately: No default source\n"
                    "Diagnose with: voicemint --mic-test")
            self.recording = True
            return "parecord"

        def stop(self):
            self.recording = False
            return (self.out_path, 2.0)

        def cancel(self):
            self.recording = False
            self.cancelled = True

    def make_controller(transcribe_fn=None, recorder=None,
                        settings=None, peak=None):
        states = []
        inserted = []
        ctl = dictation.DictationController(
            recorder_factory=lambda: recorder or FakeRecorder(),
            transcribe_fn=transcribe_fn or (lambda p, d: "hello world"),
            insert_fn=lambda text, win: (
                inserted.append((text, win)),
                {"method": "paste", "restored": True,
                 "message": "Pasted."})[1],
            on_state=lambda s, m: states.append(s),
            settings_fn=lambda: settings or {},
            peak_fn=peak or (lambda path: 0.0))
        return ctl, states, inserted

    ctl, states, inserted = make_controller()
    state, _ = ctl.toggle("12345")
    check("toggle starts recording, remembers window",
          state == dictation.RECORDING and ctl.target_window == "12345")
    state, _ = ctl.toggle("99999")  # second press: window arg ignored
    check("toggle stops, transcribes, inserts into remembered window",
          state == dictation.DONE
          and inserted == [("hello world", "12345")]
          and states == [dictation.RECORDING, dictation.TRANSCRIBING,
                         dictation.DONE])

    rec = FakeRecorder()
    ctl, states, inserted = make_controller(recorder=rec)
    ctl.toggle("1")
    state, msg = ctl.cancel()
    check("cancel discards, inserts nothing",
          state == dictation.IDLE and rec.cancelled and not inserted)

    ctl, states, _ = make_controller(
        recorder=FakeRecorder(fail_start=True))
    state, msg = ctl.toggle("1")
    check("recorder failure -> pill error with fix, never silent",
          state == dictation.ERROR and "--mic-test" in msg)

    ctl, _, inserted = make_controller(
        transcribe_fn=lambda p, d: "   ")
    ctl.toggle("1")
    state, msg = ctl.toggle()
    check("empty transcript -> error, no insert",
          state == dictation.ERROR and "Heard nothing" in msg
          and not inserted)

    def no_engine(path, duration):
        raise RuntimeError("No engine — run: voicemint --setup")
    ctl, _, _ = make_controller(transcribe_fn=no_engine)
    ctl.toggle("1")
    state, msg = ctl.toggle()
    check("engine failure -> error with setup + recording kept",
          state == dictation.ERROR and "voicemint --setup" in msg
          and "Recording kept" in msg)

    # auto-stop on silence (opt-in) + max-duration guard, via tick()
    peak_value = {"v": 0.5}
    ctl, states, inserted = make_controller(
        settings={"dictation_auto_stop": "2.5",
                  "dictation_max_seconds": "120"},
        peak=lambda path: peak_value["v"])
    ctl.toggle("7")
    ctl.tick(now=100.0)            # speech
    peak_value["v"] = 0.0
    ctl.tick(now=101.0)            # 1s silence: keep recording
    check("auto-stop waits full silence window",
          ctl.state == dictation.RECORDING)
    ctl.tick(now=103.0)            # 3s silence: auto-stop fires
    for _ in range(50):
        if ctl.state == dictation.DONE:
            break
        time.sleep(0.05)
    check("auto-stop after silence inserts",
          ctl.state == dictation.DONE and inserted == [("hello world", "7")])

    rec = FakeRecorder()
    ctl, _, inserted = make_controller(
        recorder=rec, settings={"dictation_max_seconds": "120"})
    ctl.toggle("7")
    rec.elapsed = 121.0
    ctl.tick(now=200.0)
    for _ in range(50):
        if ctl.state == dictation.DONE:
            break
        time.sleep(0.05)
    check("max-duration guard stops + transcribes",
          ctl.state == dictation.DONE and bool(inserted))

    # tail_peak for pill level bars
    check("tail_peak reads recent samples",
          audio.tail_peak(loud) > 0.4
          and audio.tail_peak(silent_wav) == 0.0
          and audio.tail_peak(os.path.join(tmp, "nope.wav")) == 0.0)

    # --- single-instance socket: toggle reaches the pill process ---
    import threading
    sock_path = os.path.join(tmp, "voicemint.sock")
    ctl, states, inserted = make_controller()
    server = threading.Thread(
        target=dictation.serve_socket, args=(ctl, sock_path),
        daemon=True)
    server.start()
    for _ in range(50):
        if os.path.exists(sock_path):
            break
        time.sleep(0.05)
    reply = dictation.send_command("toggle 4242", sock_path, timeout=5)
    check("socket toggle starts recording in pill process",
          reply is not None and reply.startswith("ok recording"))
    check("second pill instance refused",
          dictation.serve_socket(ctl, sock_path) is False)
    reply = dictation.send_command("toggle -", sock_path, timeout=5)
    check("socket second toggle inserts into captured window",
          reply is not None and reply.startswith("ok done")
          and inserted == [("hello world", "4242")])
    reply = dictation.send_command("status", sock_path, timeout=5)
    check("socket status replies", reply is not None
          and reply.startswith("ok done"))
    check("send_command None when no pill",
          dictation.send_command(
              "status", os.path.join(tmp, "absent.sock"),
              timeout=1) is None)


    # --- PyAV bypass: WAV -> float32 array, snippet uses array ---
    def write_pcm(path, channels, rate, frames):
        with wave.open(path, "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"".join(
                struct.pack("<%dh" % channels, *frame)
                for frame in frames))

    mono = os.path.join(tmp, "mono16k.wav")
    write_pcm(mono, 1, 16000, [(0,), (16384,), (-32768,), (32767,)])
    samples, rate = transcribe.wav_to_float32(mono)
    check("wav mono int16 -> float32 range",
          rate == 16000 and samples[0] == 0.0 and samples[1] == 0.5
          and samples[2] == -1.0 and 0.999 < samples[3] <= 1.0)
    stereo = os.path.join(tmp, "stereo.wav")
    write_pcm(stereo, 2, 16000, [(16384, -16384), (32767, 32767)])
    samples, _ = transcribe.wav_to_float32(stereo)
    check("wav stereo downmix", samples[0] == 0.0
          and 0.999 < samples[1] <= 1.0)
    check("wav silent -> zeros",
          transcribe.load_wav_16k_mono(silent_wav) == [0.0] * 8000)
    clipped = os.path.join(tmp, "clipped.wav")
    write_pcm(clipped, 1, 16000, [(32767,), (-32768,)] * 100)
    check("wav clipped clamped to +-1",
          all(-1.0 <= v <= 1.0
              for v in transcribe.load_wav_16k_mono(clipped)))
    low_rate = os.path.join(tmp, "rate8k.wav")
    write_pcm(low_rate, 1, 8000, [(16384,)] * 8000)
    check("wav 8k resampled to 16k length",
          len(transcribe.load_wav_16k_mono(low_rate)) == 16000)
    not_wav = os.path.join(tmp, "notwav.mp3")
    with open(not_wav, "wb") as fh:
        fh.write(b"not a wav")
    check("non-WAV -> None (path fallback)",
          transcribe.load_wav_16k_mono(not_wav) is None)
    check("snippet transcribes array, not path (PyAV bypassed)",
          "model.transcribe(\n    audio" in transcribe._FASTER_SNIPPET
          and "model.transcribe(sys.argv" not in transcribe._FASTER_SNIPPET
          and "_load_audio(sys.argv[1])" in transcribe._FASTER_SNIPPET)
    check("snippet accuracy/speed params",
          "beam_size=int(sys.argv[4])" in transcribe._FASTER_SNIPPET
          and "vad_filter=True" in transcribe._FASTER_SNIPPET
          and "condition_on_previous_text=False"
          in transcribe._FASTER_SNIPPET
          and "initial_prompt=sys.argv[5]"
          in transcribe._FASTER_SNIPPET
          and "cpu_threads=min(4, os.cpu_count()"
          and "temperature=0.0" in transcribe._FASTER_SNIPPET
          in transcribe._FASTER_SNIPPET
          and "compute_type='int8'" in transcribe._FASTER_SNIPPET)
    check("verify snippet asserts float32 array + versions",
          "float32" in transcribe._VERIFY_SNIPPET
          and "importlib.metadata" in transcribe._VERIFY_SNIPPET
          and "synthetic" in transcribe._VERIFY_SNIPPET)

    # --- engine versions via importlib.metadata in venv python ---
    os.environ["VOICEMINT_DATA_DIR"] = os.path.join(tmp, "data4")
    vbin = os.path.join(transcribe.venv_dir(), "bin")
    os.makedirs(vbin)
    make_py_stub(
        vbin, "python",
        "import json, sys\n"
        "code = sys.argv[2] if len(sys.argv) > 2 else ''\n"
        "if 'find_spec' in code:\n"
        "    sys.exit(0)\n"
        "if 'importlib.metadata' in code:\n"
        "    print(json.dumps({'faster-whisper': '1.1.1', 'av': '14.0',"
        " 'ctranslate2': '4.5', 'numpy': '2.1'}))\n"
        "    sys.exit(0)\n"
        "print('Traceback (most recent call last):', file=sys.stderr)\n"
        "print(\"TypeError: open() got an unexpected keyword argument"
        " 'metadata_errors'\", file=sys.stderr)\n"
        "sys.exit(1)\n")
    versions = transcribe.engine_versions(transcribe.venv_python())
    check("engine versions reported from venv",
          versions == {"faster-whisper": "1.1.1", "av": "14.0",
                       "ctranslate2": "4.5", "numpy": "2.1"})
    check("engine versions unknown without interpreter",
          set(transcribe.engine_versions(
              os.path.join(tmp, "no-python")).values()) == {"unknown"})

    # --- failure: short pill error, traceback only in log file ---
    try:
        transcribe._run_faster_whisper(mono, "auto", "tiny")
        check("faster failure raises", False)
    except transcribe.TranscribeError as exc:
        msg = str(exc)
        check("pill error short + repair + log path",
              len(msg) < 300 and "voicemint --setup" in msg
              and "transcribe.log" in msg
              and "Traceback" not in msg
              and "metadata_errors" not in msg)
    with open(transcribe.transcribe_log_path(), encoding="utf-8") as fh:
        log_text = fh.read()
    check("full traceback kept in transcribe.log",
          "metadata_errors" in log_text and "faster-whisper" in log_text)


    # --- quality presets / settings migration ---
    check("quality balanced default base beam1",
          transcribe.resolve_quality({})
          == {"quality": "balanced", "model": "base", "beam_size": 1})
    check("quality fast tiny beam1",
          transcribe.resolve_quality({"quality": "fast"})
          == {"quality": "fast", "model": "tiny", "beam_size": 1})
    check("quality accurate small beam5",
          transcribe.resolve_quality({"quality": "accurate"})
          == {"quality": "accurate", "model": "small", "beam_size": 5})
    check("quality model override keeps beam",
          transcribe.resolve_quality({"quality": "balanced"},
                                     model_override="small")
          == {"quality": "balanced", "model": "small", "beam_size": 1})
    check("quality unknown falls back balanced",
          transcribe.resolve_quality({"quality": "bogus"})["model"]
          == "base")
    mig_db = os.path.join(tmp, "migrate.db")
    store.set_setting("model", "tiny", db_path=mig_db)
    migrated = store.get_settings(db_path=mig_db)
    check("migration tiny (old default) -> balanced/base",
          migrated["quality"] == "balanced"
          and migrated["model"] == "base")
    store.set_setting("quality", "fast", db_path=mig_db)
    store.set_setting("model", "tiny", db_path=mig_db)
    explicit = store.get_settings(db_path=mig_db)
    check("explicit fast/tiny respected after migration",
          explicit["quality"] == "fast"
          and explicit["model"] == "tiny")
    check("default initial prompt has names/jargon",
          "Harsh" in store.DEFAULTS["initial_prompt"]
          and "VIT" in store.DEFAULTS["initial_prompt"])

    # --- audio prep: silence trim, normalize, clipping ---
    speech = [0.0] * 16000 + [0.5, -0.5] * 8000 + [0.0] * 16000
    prepared, info = transcribe.prepare_samples(speech)
    check("prepare trims leading/trailing silence",
          info["audio_seconds"] == 3.0
          and 0.9 < info["trimmed_seconds"] < 1.3
          and len(prepared) < len(speech))
    clipped_samples = [1.0, -1.0] * 8000
    prepared, info = transcribe.prepare_samples(clipped_samples)
    check("prepare detects clipping + normalizes to 0.9",
          info["clipping"] and info["peak"] == 1.0
          and abs(max(prepared) - 0.9) < 1e-9)
    quiet = [0.1, -0.1] * 8000
    prepared, info = transcribe.prepare_samples(quiet)
    check("prepare boosts quiet recording",
          not info["clipping"] and abs(max(prepared) - 0.9) < 1e-9)
    very_quiet = [0.01, -0.01] * 8000
    prepared, info = transcribe.prepare_samples(very_quiet)
    check("prepare gain capped (no hiss blowup)",
          info["gain"] == 10.0 and abs(max(prepared) - 0.1) < 1e-9)
    spike = [0.1, -0.1] * 8000
    spike[100] = 1.0  # lone pop/plosive at healthy RMS
    prepared, info = transcribe.prepare_samples(spike)
    check("prepare lone peak spike is not clipping",
          info["peak"] == 1.0 and not info["clipping"])
    prepared, info = transcribe.prepare_samples([0.0] * 16000)
    check("prepare silence safe",
          info["peak"] == 0.0 and not info["clipping"]
          and prepared == [0.0] * 16000)

    # --- warm worker: protocol, reuse, load-once, fallback ---
    fake_worker = os.path.join(tmp, "fake_worker.py")
    with open(fake_worker, "w") as fh:
        fh.write(
            "import json, os, sys\n"
            "loaded = set()\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    cmd = req.get('cmd')\n"
            "    if cmd == 'shutdown':\n"
            "        print(json.dumps({'id': req.get('id'),"
            " 'ok': True}), flush=True); break\n"
            "    model = req.get('model', 'base')\n"
            "    load = 0.0 if model in loaded else 1.5\n"
            "    loaded.add(model)\n"
            "    reply = {'id': req.get('id'), 'ok': True,"
            " 'model': model, 'model_load_seconds': load,"
            " 'warm': load == 0.0, 'pid': os.getpid()}\n"
            "    if cmd == 'transcribe':\n"
            "        reply.update({'text': 'warm transcript',"
            " 'transcribe_seconds': 0.4, 'audio_seconds': 2.0,"
            " 'trimmed_seconds': 1.5, 'peak': 1.0,"
            " 'clipping': True, 'language_detected': 'en',"
            " 'beam_size': req.get('beam_size'),"
            " 'initial_prompt': req.get('initial_prompt')})\n"
            "    print(json.dumps(reply), flush=True)\n")
    client = transcribe.WarmWorkerClient(
        argv=[sys.executable, fake_worker], timeout=10)
    warm_reply = client.warm("base")
    check("warm worker loads model once on warm",
          warm_reply["model_load_seconds"] == 1.5
          and client.running)
    first = client.transcribe(mono, language="en", model="base",
                              beam_size=5, initial_prompt="Harsh")
    second = client.transcribe(mono, language="en", model="base")
    check("warm worker reuse: same process, no reload",
          first["pid"] == second["pid"] == warm_reply["pid"]
          and first["model_load_seconds"] == 0.0
          and second["warm"] and client.pid == warm_reply["pid"])
    check("warm worker passes beam + prompt",
          first["beam_size"] == 5
          and first["initial_prompt"] == "Harsh"
          and first["clipping"])
    client.shutdown()
    check("warm worker shutdown", not client.running)

    # Dead worker -> WarmWorkerError (after one restart attempt)
    dead = transcribe.WarmWorkerClient(
        argv=[sys.executable, "-c", "import sys; sys.exit(1)"],
        timeout=5)
    try:
        dead.transcribe(mono)
        check("dead worker raises WarmWorkerError", False)
    except transcribe.WarmWorkerError:
        check("dead worker raises WarmWorkerError", True)

    # transcribe_detailed falls back to one-shot when worker dead
    orig_pick = transcribe.pick_backend
    orig_run = transcribe._run_faster_whisper
    try:
        transcribe.pick_backend = lambda backend="auto": "faster-whisper"
        transcribe._run_faster_whisper = (
            lambda path, language, model, beam_size=5,
            initial_prompt="": {"text": "one-shot text",
                                "transcribe_seconds": 0.9,
                                "peak": 0.5, "clipping": False})
        class DeadClient:
            def transcribe(self, *a, **k):
                raise transcribe.WarmWorkerError("worker died")
        meta = transcribe.transcribe_detailed(
            mono, model="base", quality="balanced",
            warm_client=DeadClient(), duration=2.0)
        check("detailed falls back to one-shot on worker death",
              meta["text"] == "one-shot text"
              and meta["backend"] == "faster-whisper"
              and "warm_fallback" in meta
              and meta["record_seconds"] == 2.0)
        check("timing logged + last_timing reads it",
              "backend=faster-whisper" in transcribe.last_timing()
              and "model=base" in transcribe.last_timing())
    finally:
        transcribe.pick_backend = orig_pick
        transcribe._run_faster_whisper = orig_run

    # Real worker.py logic with a fake model (numpy prep included)
    import worker as workermod
    class FakeSegment:
        text = " hello from worker "
    class FakeInfo:
        language = "en"
    class FakeModel:
        def __init__(self):
            self.kwargs = None
        def transcribe(self, audio, **kwargs):
            self.kwargs = kwargs
            assert hasattr(audio, "dtype"), "array, not path"
            return [FakeSegment()], FakeInfo()
    fake_model = FakeModel()
    loads = []
    real_worker = workermod.Worker(
        model_factory=lambda name: (loads.append(name), fake_model)[1])
    reply = real_worker.handle({"cmd": "warm", "model": "base"})
    check("worker.py warm loads model", loads == ["base"]
          and reply["ok"])
    loud_wav = os.path.join(tmp, "worker-loud.wav")
    write_pcm(loud_wav, 1, 16000,
              [(0,)] * 16000 + [(32767,), (-32768,)] * 8000)
    reply = real_worker.handle(
        {"cmd": "transcribe", "path": loud_wav, "model": "base",
         "language": "auto", "beam_size": 5,
         "initial_prompt": "Harsh"})
    check("worker.py transcribe warm + trimmed + clipping flagged",
          reply["ok"] and reply["text"] == "hello from worker"
          and reply["warm"] and reply["clipping"]
          and reply["trimmed_seconds"] < reply["audio_seconds"]
          and loads == ["base"])  # still one load total
    check("worker.py transcribe params",
          fake_model.kwargs["beam_size"] == 5
          and fake_model.kwargs["temperature"] == 0.0
          and fake_model.kwargs["vad_filter"] is True
          and fake_model.kwargs["condition_on_previous_text"] is False
          and fake_model.kwargs["initial_prompt"] == "Harsh"
          and fake_model.kwargs["language"] is None)

    # Controller: on_start warm hook + done message timing/clipping
    started = []
    ctl = dictation.DictationController(
        recorder_factory=lambda: FakeRecorder(),
        transcribe_fn=lambda p, d: (
            "done text", {"transcribe_seconds": 1.24,
                          "clipping": True}),
        insert_fn=lambda text, win: {"method": "paste",
                                     "message": "Pasted."},
        on_start=lambda: started.append(True))
    ctl.toggle("1")
    state, msg = ctl.toggle()
    check("controller on_start warm hook + timing/clipping in done",
          started == [True] and state == dictation.DONE
          and "(1.2s)" in msg and "clipping" in msg
          and "lower input" in msg)

    # Storage cap: prune keeps newest N recordings only.
    prune_dir = os.path.join(tmp, "prune-audio")
    os.makedirs(prune_dir)
    for i in range(6):
        fp = os.path.join(prune_dir, "voice-2026010%d.wav" % i)
        with open(fp, "wb") as fh:
            fh.write(b"x" * 100)
        os.utime(fp, (1000 + i, 1000 + i))
    keep_fp = os.path.join(prune_dir, "keep-me.wav")
    with open(keep_fp, "wb") as fh:
        fh.write(b"y" * 50)
    deleted, freed = store.prune_audio(prune_dir, keep=3)
    remaining = sorted(os.listdir(prune_dir))
    check("prune_audio keeps newest 3 + foreign files",
          deleted == 3 and freed == 300
          and remaining == ["keep-me.wav", "voice-20260103.wav",
                            "voice-20260104.wav", "voice-20260105.wav"]
          and store.audio_stats(prune_dir) == (3, 300))

    # Pill aesthetics: transparent window (no black corners), no
    # language/model/shortcut text while recording, drawn level bars.
    with open(os.path.join(os.path.dirname(__file__), "..", "src",
                           "main.py"), encoding="utf-8") as fh:
        main_src = fh.read()
    check("pill transparent window, no black border",
          "set_app_paintable(True)" in main_src
          and "get_rgba_visual" in main_src
          and "border: 2px solid #111111" not in main_src
          and "background-color: transparent" in main_src)
    check("pill recording shows no hint text",
          "Super+Shift+V to insert" not in main_src
          and "draw_bars" in main_src)

    # --- TinyASR Turbo (default engine; Whisper fallback) ---
    import tinyasr_engine as ta
    check("tinyasr pack mapping en",
          ta.pack_for_language("en") == ("en-ru-uk.tzf", "en"))
    check("tinyasr pack mapping hi/mr devanagari",
          ta.pack_for_language("hi") == ("hi-mr-ur.tzf", "hi-Deva")
          and ta.pack_for_language("mr") == ("hi-mr-ur.tzf", "mr-Deva"))
    check("tinyasr auto has no pack (Whisper fallback)",
          ta.pack_for_language("auto") is None)
    check("tinyasr join_words spacing",
          ta.join_words([{"text": "Hello,"}, {"text": "world"},
                         {"text": "!", "join": True}])
          == "Hello, world!")
    empty_data = os.path.join(tmp, "empty-data")
    check("tinyasr missing packs listed",
          set(ta.missing_packs(empty_data)) == set(ta.PACK_FILES)
          and ta.missing_packs(empty_data, "en")
          == ["silero_vad.onnx", "en-ru-uk.tzf"])
    check("tinyasr not ready without packs",
          not ta.is_ready(empty_data, "en"))
    # auto never picks Turbo, even when it is ready
    found_both = {"whisper.cpp": False, "openai-whisper": False,
                  "faster-whisper": True, "tinyasr": True}
    check("auto backend stays whisper",
          transcribe.pick_backend("auto", found_both)
          == "faster-whisper")
    check("explicit tinyasr backend picked",
          transcribe.pick_backend("tinyasr", found_both) == "tinyasr")
    try:
        transcribe.pick_backend(
            "tinyasr", dict(found_both, tinyasr=False))
        check("tinyasr not set up error", False)
    except transcribe.TranscribeError as exc:
        check("tinyasr not set up error",
              "--setup-tinyasr" in str(exc))
    # missing pack / missing library errors are actionable
    try:
        ta.TinyASREngine(empty_data).transcribe_samples(
            [0.0] * 1600, "en")
        check("tinyasr missing pack error", False)
    except ta.TinyASRError as exc:
        check("tinyasr missing pack error",
              "--setup-tinyasr" in str(exc))
    try:
        ta.TinyASREngine(
            empty_data,
            lib_path=os.path.join(tmp, "nope.so")).version()
        check("tinyasr missing library error", False)
    except ta.TinyASRError as exc:
        check("tinyasr missing library error",
              "libtinyasr.so" in str(exc))
    try:
        ta.TinyASREngine(empty_data).transcribe_samples(
            [0.0] * 1600, "auto")
        check("tinyasr auto language error", False)
    except ta.TinyASRError as exc:
        check("tinyasr auto language error", "Whisper" in str(exc))
    # download_packs with a fake opener (gzip round-trip, no network)
    import gzip as _gzip
    dl_data = os.path.join(tmp, "dl-data")

    def fake_opener(url, dest):
        with _gzip.open(dest, "wb") as fh:
            fh.write(b"x" * 200000)
    ta.download_packs(dl_data, log=lambda *_: None, opener=fake_opener)
    check("tinyasr download unpacks packs",
          ta.missing_packs(dl_data) == []
          and ta.pack_status(dl_data)["en-ru-uk.tzf"] == 200000)
    check("engine CLI + GUI picker wired",
          "--setup-tinyasr" in main_src and "--engine" in main_src
          and "Turbo — TinyASR" in main_src)


    # --- Turbo default migration (one-time, packs-gated) ---
    mig_db = os.path.join(tmp, "mig.db")
    check("migration: packs ready -> turbo default",
          store.get_settings(db_path=mig_db,
                             turbo_ready=True)["backend"] == "tinyasr")
    store.set_setting("backend", "auto", db_path=mig_db)
    check("migration: manual whisper never flips back",
          store.get_settings(db_path=mig_db,
                             turbo_ready=True)["backend"] == "auto")
    mig2_db = os.path.join(tmp, "mig2.db")
    store.set_setting("backend", "auto", db_path=mig2_db)
    check("migration: packs missing stays whisper",
          store.get_settings(db_path=mig2_db,
                             turbo_ready=False)["backend"] == "auto")
    check("migration: flips after packs arrive",
          store.get_settings(db_path=mig2_db,
                             turbo_ready=True)["backend"] == "tinyasr")
    mig3_db = os.path.join(tmp, "mig3.db")
    store.set_setting("backend", "faster-whisper", db_path=mig3_db)
    check("migration: explicit backend respected",
          store.get_settings(db_path=mig3_db,
                             turbo_ready=True)["backend"]
          == "faster-whisper")

    # --- custom-words fix list ---
    check("custom words parse",
          transcribe.parse_custom_words(
              "voicemen = VoiceMint; harsh pawar -> Harsh Pawar; junk")
          == [("voicemen", "VoiceMint"),
              ("harsh pawar", "Harsh Pawar")])
    check("custom words apply case-insensitive whole-word",
          transcribe.apply_custom_words(
              "Voicemen and voicemenx said harsh pawar",
              "voicemen = VoiceMint; harsh pawar -> Harsh Pawar")
          == "VoiceMint and voicemenx said Harsh Pawar")

    # --- Turbo runtime failure falls back to Whisper ---
    fb_wav = os.path.join(tmp, "fb.wav")
    with open(fb_wav, "wb") as fh:
        fh.write(b"RIFF" + b"\0" * 100)
    orig_pick, orig_run = transcribe.pick_backend, transcribe._run_backend
    transcribe.pick_backend = lambda pref="auto": (
        "tinyasr" if pref == "tinyasr" else "faster-whisper")

    def flaky_run(chosen, *a, **k):
        if chosen == "tinyasr":
            raise transcribe.TranscribeError("pack corrupt")
        return {"text": "voicemen works", "backend": chosen,
                "transcribe_seconds": 3.0}
    transcribe._run_backend = flaky_run
    try:
        meta = transcribe.transcribe_detailed(
            fb_wav, language="en", backend="tinyasr",
            custom_words="voicemen = VoiceMint")
        check("turbo failure -> whisper fallback + note + fix words",
              meta["backend"] == "faster-whisper"
              and "Turbo failed" in meta["fallback_note"]
              and meta["text"] == "VoiceMint works")
        meta = transcribe.transcribe_detailed(
            fb_wav, language="auto", backend="tinyasr")
        check("auto language -> whisper with note",
              meta["backend"] == "faster-whisper"
              and "Auto language" in meta["fallback_note"])
    finally:
        transcribe.pick_backend, transcribe._run_backend = \
            orig_pick, orig_run

    # --- live pill words: events, capping, tailer ---
    live_state = {"committed": [], "partial": []}
    ta.apply_live_events(live_state, [
        {"type": "partial", "open": [{"text": "Harsh"}],
         "tail": [{"text": "is"}]},
        {"type": "commit", "words": [{"text": "Harsh"},
                                     {"text": "is"}]},
        {"type": "partial", "open": [{"text": "testing"}],
         "tail": []},
        {"type": "eou", "at": 1.0, "p": 0.9}])
    check("live events fold commit+partial",
          ta.live_display_text(live_state) == "Harsh is testing")
    check("pill text capped to last words",
          ta.cap_pill_text("one two three four five six seven "
                           "eight nine ten eleven")
          == "\u2026 three four five six seven eight nine ten eleven"
          and ta.cap_pill_text("short text") == "short text")

    import array as _array
    live_wav = os.path.join(tmp, "live.wav")
    with wave.open(live_wav, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(_array.array("h", [1000] * 16000).tobytes())

    class FakeSession:
        def __init__(self):
            self.pushed = 0
            self.closed = False
        def push(self, samples):
            self.pushed += len(samples)
            return "heard %d" % self.pushed
        def close(self):
            self.closed = True
    fake_session = FakeSession()
    heard = []
    tailer = dictation.LiveTailer(live_wav, fake_session,
                                  heard.append, poll_seconds=0.02)
    tailer.start()
    deadline = time.time() + 3
    while fake_session.pushed < 16000 and time.time() < deadline:
        time.sleep(0.02)
    tailer.stop()
    check("live tailer streams wav samples",
          fake_session.pushed == 16000 and heard
          and fake_session.closed)

    # --- updater: verify/stage/swap/rollback/preserve ---
    import updater
    import zipfile as _zip
    check("version stamp", updater.read_version() == "1.1.0"
          and updater.version_tuple("1.10.0")
          > updater.version_tuple("1.9.9"))
    upd_data = os.path.join(tmp, "upd-data")
    upd_app = os.path.join(upd_data, "app")
    os.makedirs(upd_app)
    with open(os.path.join(upd_app, "main.py"), "w") as fh:
        fh.write("# old\n")
    with open(os.path.join(upd_app, "VERSION"), "w") as fh:
        fh.write("1.0.0\n")
    keep_file = os.path.join(upd_data, "history.db")
    with open(keep_file, "w") as fh:
        fh.write("precious settings")
    src_dir = os.path.join(os.path.dirname(__file__), "..", "src")
    rel_zip = os.path.join(tmp, "voicemint-9.9.9.zip")
    with _zip.ZipFile(rel_zip, "w") as zf:
        for name in updater.APP_FILES:
            zf.write(os.path.join(src_dir, name),
                     "voicemint/src/" + name)
        zf.writestr("voicemint/VERSION", "9.9.9\n")
    result = updater.update_from_zip(
        rel_zip, app=upd_app, data=upd_data,
        log=lambda *_: None, restart=False)
    check("updater swaps app + reports versions",
          result["old_version"] == "1.0.0"
          and result["new_version"] == "9.9.9"
          and updater.read_version(upd_app) == "9.9.9"
          and os.path.isfile(os.path.join(upd_app, "updater.py")))
    check("updater preserves settings/history + backs up",
          open(keep_file).read() == "precious settings"
          and result["backup"] and os.path.isdir(result["backup"]))
    bad_zip = os.path.join(tmp, "voicemint-bad.zip")
    with _zip.ZipFile(bad_zip, "w") as zf:
        zf.writestr("random.txt", "not voicemint")
    try:
        updater.update_from_zip(bad_zip, app=upd_app, data=upd_data,
                                log=lambda *_: None, restart=False)
        check("updater rejects non-release zip", False)
    except updater.UpdateError:
        check("updater rejects non-release zip, app untouched",
              updater.read_version(upd_app) == "9.9.9")
    try:
        updater.update_from_zip(rel_zip, app=upd_app, data=upd_data,
                                log=lambda *_: None, restart=False,
                                expected_sha256="0" * 64)
        check("updater sha256 mismatch rejected", False)
    except updater.UpdateError:
        check("updater sha256 mismatch rejected", True)
    check("updater sha256 ok",
          updater.sha256_file(rel_zip)
          == updater.sha256_file(rel_zip))
    dl_dir = os.path.join(tmp, "Downloads")
    os.makedirs(dl_dir)
    for name in ("voicemint.zip", "voicemint (1).zip"):
        with open(os.path.join(dl_dir, name), "wb") as fh:
            fh.write(b"x")
    os.utime(os.path.join(dl_dir, "voicemint (1).zip"),
             (time.time() + 10, time.time() + 10))
    check("updater finds newest downloads zip",
          updater.find_newest_zip(dl_dir).endswith("(1).zip"))
    manifest = updater.fetch_manifest(
        "https://example.com/version.json",
        opener=lambda url: b'{"version": "9.9.9", '
                           b'"url": "https://example.com/v.zip", '
                           b'"sha256": "abc"}')
    check("updater manifest parse",
          manifest["version"] == "9.9.9"
          and manifest["sha256"] == "abc")
    try:
        updater.fetch_manifest("http://example.com/version.json",
                               opener=lambda url: b"{}")
        check("updater rejects plain http manifest", False)
    except updater.UpdateError:
        check("updater rejects plain http manifest", True)

    print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
