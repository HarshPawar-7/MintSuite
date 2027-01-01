"""VoiceMint global dictation logic (Wispr-Flow style, X11/Mint).

Flow: Super+Shift+V -> `voicemint --toggle` remembers the active
window, a tiny pill records, second press stops + transcribes,
focus returns to the remembered window and the transcript is pasted
(clipboard + Ctrl+V, prior clipboard restored) or typed (xdotool
type fallback) into its text field.

This module is deliberately GTK-free: the pill UI in main.py drives
DictationController, and tests drive it with fakes. Single-instance
is a Unix socket; the pill process serves it, --toggle is a client.
"""
import array
import os
import shutil
import socket
import subprocess
import threading
import time

IDLE = "idle"
RECORDING = "recording"
TRANSCRIBING = "transcribing"
ERROR = "error"
DONE = "done"

SPEECH_PEAK = 0.02       # tail peak above this counts as speech
DEFAULT_MAX_SECONDS = 120


# --------------------------------------------------------------- runner
def _run(argv, input_text=None, timeout=10):
    """Run argv, return (returncode, stdout_text, stderr_text)."""
    try:
        proc = subprocess.run(
            argv,
            input=(input_text.encode("utf-8")
                   if input_text is not None else None),
            capture_output=True, timeout=timeout)
        return (proc.returncode,
                proc.stdout.decode("utf-8", errors="replace"),
                proc.stderr.decode("utf-8", errors="replace"))
    except Exception as exc:  # missing binary, timeout, ...
        return (1, "", str(exc))


# ------------------------------------------------------- window capture
def capture_active_window(runner=_run, which=shutil.which):
    """Active X11 window id as str via xdotool, or None."""
    if not which("xdotool"):
        return None
    rc, out, _ = runner(["xdotool", "getactivewindow"], timeout=3)
    win = (out or "").strip()
    return win if rc == 0 and win.isdigit() else None


def activate_window(window_id, runner=_run, which=shutil.which):
    """Focus a remembered window (Clipsie-style --sync). True on ok."""
    if not window_id or not str(window_id).isdigit() \
            or not which("xdotool"):
        return False
    rc, _, _ = runner(["xdotool", "windowactivate", "--sync",
                       str(window_id)], timeout=5)
    return rc == 0


# ------------------------------------------------------------- clipboard
def _clipboard_tool(which=shutil.which):
    if which("xclip"):
        return "xclip"
    if which("xsel"):
        return "xsel"
    return None


def get_clipboard(runner=_run, which=shutil.which):
    """Current clipboard text, or None if unavailable/non-text."""
    tool = _clipboard_tool(which)
    if tool == "xclip":
        rc, out, _ = runner(["xclip", "-selection", "clipboard", "-o"],
                            timeout=3)
    elif tool == "xsel":
        rc, out, _ = runner(["xsel", "--clipboard", "--output"],
                            timeout=3)
    else:
        return None
    return out if rc == 0 else None


def set_clipboard(text, runner=_run, which=shutil.which):
    tool = _clipboard_tool(which)
    if tool == "xclip":
        rc, _, _ = runner(["xclip", "-selection", "clipboard"],
                          input_text=text, timeout=3)
    elif tool == "xsel":
        rc, _, _ = runner(["xsel", "--clipboard", "--input"],
                          input_text=text, timeout=3)
    else:
        return False
    return rc == 0


# -------------------------------------------------------------- insertion
def insert_text(text, window_id, runner=_run, which=shutil.which,
                sleep=time.sleep):
    """Insert transcript into the remembered window's text field.

    Preferred: save clipboard -> set transcript -> activate window ->
    Ctrl+V -> restore clipboard. Fallback: xdotool type. Last resort:
    leave transcript on the clipboard for a manual Ctrl+V.

    Returns dict(method='paste'|'type'|'clipboard'|'none',
                 restored=bool, message=str).
    """
    if not text:
        return {"method": "none", "restored": False,
                "message": "Nothing to insert (empty transcript)."}
    has_xdotool = bool(which("xdotool"))
    if not has_xdotool:
        if set_clipboard(text, runner, which):
            return {"method": "clipboard", "restored": False,
                    "message": "Transcript copied — press Ctrl+V. "
                               "For auto-typing install xdotool: "
                               "sudo apt install xdotool xclip"}
        return {"method": "none", "restored": False,
                "message": "Cannot insert: install xdotool + xclip "
                           "(sudo apt install xdotool xclip), then "
                           "retry. Transcript is in VoiceMint history."}
    if not window_id:
        set_clipboard(text, runner, which)
        return {"method": "clipboard", "restored": False,
                "message": "No target window remembered — transcript "
                           "copied, press Ctrl+V where you want it."}

    prior = get_clipboard(runner, which)
    if set_clipboard(text, runner, which) \
            and activate_window(window_id, runner, which):
        sleep(0.15)
        rc, _, _ = runner(["xdotool", "key", "--clearmodifiers",
                           "ctrl+v"], timeout=5)
        if rc == 0:
            restored = False
            if prior is not None:
                sleep(0.3)  # let the paste land before restoring
                restored = set_clipboard(prior, runner, which)
            return {"method": "paste", "restored": restored,
                    "message": "Pasted into your app."}
    # Paste path failed (no xclip, window gone, key failed): type it.
    if activate_window(window_id, runner, which):
        sleep(0.15)
        rc, _, err = runner(["xdotool", "type", "--clearmodifiers",
                             "--delay", "12", text], timeout=60)
        if rc == 0:
            return {"method": "type", "restored": False,
                    "message": "Inserted"}
        detail = (" (%s)" % err.strip()[-120:]) if err.strip() else ""
    else:
        detail = " (target window no longer exists)"
    set_clipboard(text, runner, which)
    return {"method": "clipboard", "restored": False,
            "message": "Could not insert automatically%s — transcript "
                       "copied, press Ctrl+V." % detail}


# ---------------------------------------------------------- live words
def wav_data_offset(path, probe_bytes=8192):
    """Byte offset of the WAV 'data' chunk payload, or 44 fallback.
    Recorders write 16 kHz mono int16; the header may still hold
    placeholder sizes mid-recording, but chunk layout is fixed."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(probe_bytes)
    except OSError:
        return 44
    idx = head.find(b"data")
    if idx >= 0 and idx + 8 <= len(head):
        return idx + 8
    return 44


class LiveTailer:
    """Tail the growing recording WAV and feed a live session.

    session: object with push(samples)->text and close().
    on_text(text): pill display callback (any thread).
    Bounded for the AVX-only i5: polls every 0.25s, pushes at most
    0.5s of audio per call, and if decoding falls >6s of audio
    behind it drops the oldest buffered audio (display only) so
    live words catch up to recent speech instead of lagging
    forever. The final file-mode pass is unaffected either way.
    session may be a callable returning a session (lazy pack load
    on the tailer thread, not blocking dictation start).
    """

    POLL_SECONDS = 0.25
    CHUNK_SAMPLES = 8000        # 0.5s at 16 kHz
    MAX_BACKLOG_SAMPLES = 96000  # 6s of audio

    def __init__(self, path, session, on_text, poll_seconds=None):
        self.path = path
        self.session = session
        self.on_text = on_text
        self.poll_seconds = (self.POLL_SECONDS if poll_seconds is None
                             else poll_seconds)
        self._stop = threading.Event()
        self._thread = None
        self.abandoned = False

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        try:
            if not callable(self.session):
                self.session.close()
        except Exception:
            pass

    def _run(self):
        offset = None
        pending = array.array("h")
        try:
            while not self._stop.is_set():
                if offset is None:
                    if not os.path.isfile(self.path):
                        self._stop.wait(self.poll_seconds)
                        continue
                    offset = wav_data_offset(self.path)
                try:
                    size = os.path.getsize(self.path)
                except OSError:
                    size = offset
                if size > offset:
                    with open(self.path, "rb") as fh:
                        fh.seek(offset)
                        raw = fh.read(size - offset)
                    raw = raw[:len(raw) - (len(raw) % 2)]
                    offset += len(raw)
                    chunk = array.array("h")
                    chunk.frombytes(raw)
                    if chunk.itemsize == 2 and \
                            __import__("sys").byteorder == "big":
                        chunk.byteswap()
                    pending.extend(chunk)
                    if len(pending) > self.MAX_BACKLOG_SAMPLES:
                        # Too far behind: skip oldest audio so the
                        # pill shows recent words, not stale ones.
                        del pending[:len(pending)
                                    - self.MAX_BACKLOG_SAMPLES // 2]
                        self.abandoned = True  # trimmed, still live
                    while len(pending) >= self.CHUNK_SAMPLES \
                            and not self._stop.is_set():
                        piece = pending[:self.CHUNK_SAMPLES]
                        del pending[:self.CHUNK_SAMPLES]
                        self._push(piece)
                else:
                    self._stop.wait(self.poll_seconds)
            # Final partial chunk on stop is pointless (pill switches
            # to Transcribing), so it is dropped deliberately.
        except Exception:
            return  # live words must never break dictation

    def _push(self, int16_samples):
        if callable(self.session):
            self.session = self.session()
        samples = [v / 32768.0 for v in int16_samples]
        text = self.session.push(samples)
        if text:
            self.on_text(text)


# ------------------------------------------------------------ controller
class DictationController:
    """Toggle state machine. All side effects are injected callables:

    recorder_factory() -> Recorder-like (start/stop/cancel/recording/
                          elapsed/out_path/recorder/failures)
    transcribe_fn(path, duration) -> transcript text (raises on error
                          with a user-facing message)
    insert_fn(text, window_id) -> insert_text() result dict
    on_state(state, message) -> pill UI update callback
    settings_fn() -> dict with dictation_auto_stop / _max_seconds
    peak_fn(path) -> recent peak amplitude 0..1 (level/silence)
    on_start() -> optional; pill uses it to warm the model worker
                  in parallel while the user speaks
    live_factory(path) -> optional LiveTailer-like (start/stop) for
                  live pill words; None/failure = no live words,
                  dictation unaffected (Whisper path)
    transcribe_fn may return text, or (text, meta dict) with
    transcribe_seconds / clipping for the done message.
    """

    def __init__(self, recorder_factory, transcribe_fn, insert_fn,
                 on_state=None, settings_fn=None, peak_fn=None,
                 clock=time.time, on_start=None, live_factory=None):
        self._recorder_factory = recorder_factory
        self._transcribe = transcribe_fn
        self._insert = insert_fn
        self._on_state = on_state or (lambda state, msg: None)
        self._settings_fn = settings_fn or (lambda: {})
        self._peak_fn = peak_fn or (lambda path: 0.0)
        self._clock = clock
        self._on_start = on_start
        self._live_factory = live_factory
        self._live = None
        self.last_meta = {}
        self.state = IDLE
        self.message = ""
        self.target_window = None
        self.recorder = None
        self.last_transcript = ""
        self._lock = threading.Lock()
        self._speech_seen = False
        self._last_speech_at = None
        self._started_at = None
        self._finish_pending = False

    def _set(self, state, message=""):
        self.state = state
        self.message = message
        self._on_state(state, message)

    def _setting_float(self, key, default):
        try:
            return float(self._settings_fn().get(key, default))
        except Exception:
            return default

    # -- public commands (socket / pill click / Esc) --
    def toggle(self, window_id=None):
        """First press starts, second stops+transcribes+inserts.

        Returns (state, message). Safe to call from any thread;
        transcription blocks the calling thread (socket handler or a
        pill-spawned worker), never the GTK main loop directly.
        """
        with self._lock:
            self._finish_pending = False
            if self.state == RECORDING:
                return self._finish_locked()
            if self.state == TRANSCRIBING:
                return (self.state, "Already transcribing — wait a "
                                    "moment.")
            return self._start_locked(window_id)

    def cancel(self):
        with self._lock:
            self._finish_pending = False
            if self.state != RECORDING:
                if self.state == ERROR:
                    self._set(IDLE, "")
                return (self.state, self.message)
            rec, self.recorder = self.recorder, None
            self._stop_live()
            try:
                rec.cancel()
            except Exception:
                pass
            self._set(IDLE, "Cancelled")
            return (self.state, self.message)

    def tick(self, now=None):
        """Periodic check from the pill timer: level, auto-stop on
        silence (if enabled), max-duration guard, recorder death.
        Returns (peak, elapsed) for the pill display, or None."""
        if self.state != RECORDING or self.recorder is None:
            return None
        now = self._clock() if now is None else now
        rec = self.recorder
        elapsed = rec.elapsed
        if not rec.recording:
            # Died mid-recording: finish() surfaces stderr via stop().
            self._request_finish()
            return (0.0, elapsed)
        peak = 0.0
        try:
            peak = float(self._peak_fn(rec.out_path))
        except Exception:
            peak = 0.0
        if peak >= SPEECH_PEAK:
            self._speech_seen = True
            self._last_speech_at = now
        max_seconds = self._setting_float(
            "dictation_max_seconds", DEFAULT_MAX_SECONDS)
        if max_seconds > 0 and elapsed >= max_seconds:
            self._request_finish()
            return (peak, elapsed)
        auto_stop = self._setting_float("dictation_auto_stop", 0)
        if auto_stop > 0 and self._speech_seen \
                and self._last_speech_at is not None \
                and now - self._last_speech_at >= auto_stop:
            self._request_finish()
        return (peak, elapsed)

    def _request_finish(self):
        """Spawn exactly one finish thread per recording (tick fires
        every 200ms; a duplicate toggle after DONE would restart)."""
        if self._finish_pending:
            return
        self._finish_pending = True
        threading.Thread(target=self.toggle, daemon=True).start()

    # -- internals (lock held) --
    def _start_locked(self, window_id):
        self.target_window = window_id
        self._speech_seen = False
        self._last_speech_at = None
        rec = self._recorder_factory()
        try:
            rec.start()
        except Exception as exc:  # AudioError carries stderr + fix
            self.recorder = None
            self._set(ERROR, str(exc))
            return (self.state, self.message)
        self.recorder = rec
        self._started_at = self._clock()
        if self._live_factory is not None:
            try:
                self._live = self._live_factory(rec.out_path)
                if self._live is not None:
                    self._live.start()
            except Exception:
                self._live = None  # live words are best-effort
        if self._on_start is not None:
            try:
                self._on_start()
            except Exception:
                pass  # warming is best-effort; finish path reports
        note = ""
        failures = getattr(rec, "failures", None) or []
        if failures:
            note = " (%s failed, fell back)" % failures[0].split(":")[0]
        self._set(RECORDING,
                  "Listening%s — speak, then Super+Shift+V / click "
                  "pill to insert. Esc cancels." % note)
        return (self.state, self.message)

    def _stop_live(self):
        live, self._live = self._live, None
        if live is not None:
            try:
                live.stop()
            except Exception:
                pass

    def _finish_locked(self):
        rec, self.recorder = self.recorder, None
        self._stop_live()  # free CPU for the final pass
        self._set(TRANSCRIBING, "Transcribing locally...")
        try:
            path, duration = rec.stop()
        except Exception as exc:
            self._set(ERROR, str(exc))
            return (self.state, self.message)
        try:
            result = self._transcribe(path, duration)
            if isinstance(result, tuple):
                text, self.last_meta = result[0], (result[1] or {})
            else:
                text, self.last_meta = result, {}
            text = (text or "").strip()
        except Exception as exc:
            self._set(ERROR, "%s\nRecording kept at: %s"
                      % (exc, path))
            return (self.state, self.message)
        if not text:
            self._set(ERROR, "Heard nothing — no text inserted. "
                             "Check mic level with: voicemint "
                             "--mic-test")
            return (self.state, self.message)
        self.last_transcript = text
        result = self._insert(text, self.target_window)
        if result.get("method") in ("paste", "type"):
            message = result.get("message", "Inserted")
            seconds = self.last_meta.get("transcribe_seconds")
            if seconds:
                message += " (%.1fs)" % float(seconds)
            if self.last_meta.get("clipping"):
                message += " · ⚠ mic clipping, lower input"
            if self.last_meta.get("fallback_note"):
                message += " · " + self.last_meta["fallback_note"]
            self._set(DONE, message)
        else:
            # Clipboard-only / failure: show the exact next step.
            self._set(ERROR, result.get("message",
                                        "Transcript in history."))
        return (self.state, self.message)


# --------------------------------------------------------- single instance
def socket_path(env=None):
    env = os.environ if env is None else env
    runtime = env.get("XDG_RUNTIME_DIR")
    if runtime and os.path.isdir(runtime):
        return os.path.join(runtime, "voicemint.sock")
    data = env.get("VOICEMINT_DATA_DIR") or os.path.join(
        os.path.expanduser("~"), ".local", "share", "voicemint")
    return os.path.join(data, "voicemint.sock")


def send_command(command, path=None, timeout=120):
    """Send one line to the pill process; return its reply or None
    when no pill is running. Timeout is generous: a stopping toggle
    waits for transcription + insertion."""
    path = path or socket_path()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(path)
            sock.sendall((command.strip() + "\n").encode("utf-8"))
            data = b""
            while not data.endswith(b"\n"):
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            return data.decode("utf-8", errors="replace").strip()
    except OSError:
        return None


def serve_socket(controller, path=None, on_command=None):
    """Bind the single-instance socket and serve commands forever
    (blocking; run in a thread). Returns False if another pill
    already owns the socket. Commands: 'toggle [window_id]',
    'cancel', 'status'. Replies: 'ok <state> <message>' / 'error ..'.
    on_command(state, message) is notified after each command."""
    path = path or socket_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        if send_command("status", path, timeout=2) is not None:
            return False  # another pill is alive
        try:
            os.remove(path)  # stale socket from a crashed pill
        except OSError:
            return False
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    server.listen(5)
    while True:
        try:
            conn, _ = server.accept()
        except OSError:
            return True
        threading.Thread(target=_handle_conn,
                         args=(conn, controller, on_command),
                         daemon=True).start()


def _handle_conn(conn, controller, on_command):
    try:
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
        parts = data.decode("utf-8", errors="replace").strip().split()
        command = parts[0] if parts else ""
        if command == "toggle":
            window_id = parts[1] if len(parts) > 1 \
                and parts[1].isdigit() else None
            state, message = controller.toggle(window_id)
        elif command == "cancel":
            state, message = controller.cancel()
        elif command == "status":
            state, message = controller.state, controller.message
        else:
            state, message = ERROR, "Unknown command: %s" % command
        reply = "%s %s %s\n" % (
            "error" if state == ERROR else "ok", state,
            " ".join(str(message).split()))
        conn.sendall(reply.encode("utf-8"))
        if on_command:
            on_command(state, message)
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass
