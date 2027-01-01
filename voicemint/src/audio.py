"""VoiceMint microphone recording + playback via system tools.

Fallback chain (first that *actually starts* wins):
  record: parecord -> arecord -> ffmpeg (pulse/alsa)
  play:   paplay   -> aplay   -> ffplay
No pip dependencies. Everything records to 16 kHz mono WAV, which is
exactly what Whisper wants.

Hardening (2026-12-25, after a real-Mint silent Record failure):
recorder stderr is captured to a temp file, and Recorder.start()
polls briefly after launch. A recorder that exits immediately (no
Pulse/PipeWire source, muted/absent mic, unsupported format) no
longer looks like a successful recording: the next recorder in the
chain is tried, and if all fail, AudioError carries each recorder's
name, exit code and stderr tail plus the exact fix.
"""
import array
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import wave

RECORDERS = ["parecord", "arecord", "ffmpeg"]
PLAYERS = ["paplay", "aplay", "ffplay"]

# How long start() watches a freshly launched recorder for an
# immediate exit before declaring it recording. Audio is captured
# during this window, so nothing spoken is lost.
STARTUP_TIMEOUT = 0.4

# Peak amplitude (0..1) below this counts as silence in --mic-test.
SILENCE_PEAK = 0.01

INSTALL_HINT = (
    "No microphone recorder found (parecord/arecord/ffmpeg).\n"
    "Install one with:\n"
    "  sudo apt install pulseaudio-utils   # parecord (recommended on Mint)\n"
    "  sudo apt install alsa-utils         # arecord\n"
    "  sudo apt install ffmpeg             # ffmpeg"
)

FIX_HINT = (
    "Fix: open System Settings -> Sound -> Input, pick your real "
    "microphone, unmute it and raise the input level while speaking "
    "(the level meter should move), then try again.\n"
    "Diagnose with:  voicemint --mic-test   (3s test recording)\n"
    "                voicemint --backends   (recorders + default source)"
)


class AudioError(RuntimeError):
    pass


def find_recorders():
    """All installed recorders as [(name, path), ...] in fallback order."""
    found = []
    for name in RECORDERS:
        path = shutil.which(name)
        if path:
            found.append((name, path))
    return found


def find_recorder():
    found = find_recorders()
    return found[0] if found else (None, None)


def find_player():
    for name in PLAYERS:
        path = shutil.which(name)
        if path:
            return name, path
    return None, None


def record_command(recorder, out_path):
    """Build argv to record 16 kHz mono WAV to out_path until stopped."""
    if recorder == "parecord":
        return ["parecord", "--rate=16000", "--channels=1",
                "--format=s16le", "--file-format=wav", out_path]
    if recorder == "arecord":
        return ["arecord", "-f", "S16_LE", "-r", "16000", "-c", "1",
                "-t", "wav", out_path]
    if recorder == "ffmpeg":
        # -hide_banner/-loglevel error: captured stderr stays a clean
        # one-line reason instead of the version banner.
        return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel",
                "error", "-y", "-f", "pulse", "-i", "default",
                "-ar", "16000", "-ac", "1", out_path]
    raise AudioError("Unknown recorder: %s" % recorder)


def _stderr_tail(err_file, limit=500):
    """Last `limit` chars of a recorder's captured stderr ('' if none)."""
    try:
        err_file.flush()
        err_file.seek(0, os.SEEK_END)
        size = err_file.tell()
        err_file.seek(max(0, size - limit * 2))
        text = err_file.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return ""
    return text[-limit:]


def default_source():
    """Default Pulse/PipeWire input source name via pactl, or None.

    Works on PipeWire too (pipewire-pulse provides pactl). Returns
    None when pactl is missing or the sound server does not answer.
    """
    pactl = shutil.which("pactl")
    if not pactl:
        return None
    try:
        proc = subprocess.run([pactl, "get-default-source"],
                              capture_output=True, text=True, timeout=3)
        name = (proc.stdout or "").strip()
        if proc.returncode == 0 and name:
            return name
    except Exception:
        pass
    # Older pactl has no get-default-source; parse `pactl info`.
    try:
        proc = subprocess.run([pactl, "info"], capture_output=True,
                              text=True, timeout=3)
        for line in (proc.stdout or "").splitlines():
            if line.strip().lower().startswith("default source:"):
                return line.split(":", 1)[1].strip() or None
    except Exception:
        pass
    return None


def default_source_muted(source=None):
    """True/False if pactl reports the default source muted, else None."""
    pactl = shutil.which("pactl")
    if not pactl:
        return None
    try:
        proc = subprocess.run(
            [pactl, "get-source-mute", source or "@DEFAULT_SOURCE@"],
            capture_output=True, text=True, timeout=3)
        out = (proc.stdout or "").strip().lower()
        if proc.returncode == 0 and out.startswith("mute:"):
            return out.split(":", 1)[1].strip() == "yes"
    except Exception:
        pass
    return None


class Recorder:
    """Start/stop recording session with elapsed-time tracking.

    start() tries each installed recorder in fallback order and only
    returns once one has survived the startup poll. `failures` lists
    "name: reason" for recorders that died immediately, so the GUI
    can say e.g. "parecord failed, recording with arecord".
    """

    def __init__(self, out_path, startup_timeout=STARTUP_TIMEOUT,
                 candidates=None):
        self.out_path = out_path
        self.startup_timeout = startup_timeout
        # candidates: optional [(name, path), ...] override (tests).
        self._candidates = candidates
        self.proc = None
        self.started_at = None
        self.recorder = None
        self.failures = []
        self._err_file = None

    def _close_err(self):
        if self._err_file is not None:
            try:
                self._err_file.close()
            except Exception:
                pass
            self._err_file = None

    def start(self):
        candidates = (self._candidates if self._candidates is not None
                      else find_recorders())
        if not candidates:
            raise AudioError(INSTALL_HINT + "\n" + FIX_HINT)
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)),
                    exist_ok=True)
        self.failures = []
        for name, path in candidates:
            # A failed attempt may leave an empty/partial file behind;
            # remove it so the next recorder starts clean and stop()
            # can never mistake a corpse file for audio.
            try:
                if os.path.isfile(self.out_path):
                    os.remove(self.out_path)
            except OSError:
                pass
            err_file = tempfile.TemporaryFile(prefix="voicemint-rec-")
            argv = record_command(name, self.out_path)
            argv[0] = path or name
            started = time.time()
            try:
                proc = subprocess.Popen(
                    argv, stdout=subprocess.DEVNULL, stderr=err_file)
            except OSError as exc:
                self.failures.append("%s: could not launch (%s)"
                                     % (name, exc))
                err_file.close()
                continue
            # Poll briefly: immediate exit == recorder never recorded.
            deadline = started + max(0.0, self.startup_timeout)
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.02)
            if proc.poll() is not None:
                tail = _stderr_tail(err_file)
                self.failures.append(
                    "%s: exited immediately (code %s)%s"
                    % (name, proc.returncode,
                       (": " + tail) if tail else " (no error output)"))
                err_file.close()
                continue
            self.proc = proc
            self.recorder = name
            self.started_at = started
            self._err_file = err_file
            return name
        raise AudioError(
            "Recording could not start — every recorder failed:\n  "
            + "\n  ".join(self.failures) + "\n" + FIX_HINT)

    @property
    def elapsed(self):
        if self.started_at is None:
            return 0.0
        return time.time() - self.started_at

    @property
    def recording(self):
        return self.proc is not None and self.proc.poll() is None

    def cancel(self):
        """Abort recording and delete the partial file. Never raises."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=2)
                except Exception:
                    pass
        self._close_err()
        self.proc = None
        try:
            if os.path.isfile(self.out_path):
                os.remove(self.out_path)
        except OSError:
            pass

    def stop(self):
        """Stop recording, return (path, duration_seconds).

        Raises AudioError (with the recorder's stderr tail) when no
        usable audio was produced — including the recorder dying
        mid-recording, which used to fail silently.
        """
        duration = self.elapsed
        died = None
        if self.proc is not None:
            if self.proc.poll() is None:
                # SIGINT lets arecord/ffmpeg finalize the WAV header.
                self.proc.send_signal(signal.SIGINT)
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3)
            elif self.proc.returncode not in (0, -signal.SIGINT):
                died = self.proc.returncode
        tail = _stderr_tail(self._err_file) if self._err_file else ""
        self._close_err()
        self.proc = None
        problem = None
        if not os.path.isfile(self.out_path) \
                or os.path.getsize(self.out_path) == 0:
            problem = "produced no audio file"
        else:
            try:
                stats = wav_stats(self.out_path)
                if stats["frames"] == 0:
                    problem = "produced an empty WAV (0 frames)"
            except AudioError:
                pass  # unparseable header: size check above already ran
        if problem:
            detail = ""
            if died is not None:
                detail += " It exited with code %s." % died
            if tail:
                detail += " Recorder said: " + tail
            raise AudioError(
                "Recording %s (%s).%s\n%s"
                % (problem, self.recorder or "no recorder", detail,
                   FIX_HINT))
        return self.out_path, duration


def record_seconds(seconds, out_path):
    """Record for a fixed number of seconds (CLI mode)."""
    rec = Recorder(out_path)
    rec.start()
    try:
        # start() already spent the startup poll recording; sleep
        # only the remainder so total duration ~= seconds.
        time.sleep(max(0.0, float(seconds) - rec.elapsed))
    finally:
        return rec.stop()


def wav_stats(path):
    """Duration/peak/RMS of a WAV file via the stdlib wave module.

    Returns dict(frames, rate, channels, sampwidth, duration,
    peak 0..1, peak_dbfs, rms 0..1, size). Raises AudioError when
    the file is not a readable WAV.
    """
    try:
        with wave.open(path, "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            raw = wav.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioError("Not a readable WAV file: %s (%s)" % (path, exc))
    peak = 0.0
    rms = 0.0
    clipped_fraction = 0.0
    if raw and sampwidth == 1:  # WAV 8-bit samples are unsigned, centre 128
        vals = [b - 128 for b in raw]
        peak = max((abs(v) for v in vals), default=0) / 128.0
        rms = math.sqrt(sum(v * v for v in vals) / len(vals)) / 128.0
        clipped_fraction = (
            sum(1 for v in vals if abs(v) >= 0.99 * 128) / len(vals))
    elif raw and sampwidth in (2, 4):
        typecode = {2: "h", 4: "i"}[sampwidth]
        samples = array.array(typecode)
        samples.frombytes(raw[:len(raw) - (len(raw) % sampwidth)])
        if sys.byteorder == "big":
            samples.byteswap()
        full = float(1 << (8 * sampwidth - 1))
        if samples:
            peak = max(max(samples), -min(samples)) / full
            rms = math.sqrt(
                sum(float(s) * s for s in samples) / len(samples)) / full
            clipped_fraction = (
                sum(1 for s in samples if abs(s) >= 0.99 * full)
                / len(samples))
    elif raw and sampwidth == 3:  # 24-bit: decode manually
        vals = []
        for i in range(0, len(raw) - 2, 3):
            v = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16)
            if v & 0x800000:
                v -= 1 << 24
            vals.append(v)
        if vals:
            peak = max(max(vals), -min(vals)) / float(1 << 23)
            rms = math.sqrt(sum(float(v) * v for v in vals)
                            / len(vals)) / float(1 << 23)
            clipped_fraction = (
                sum(1 for v in vals if abs(v) >= 0.99 * (1 << 23))
                / len(vals))
    return {
        "frames": frames,
        "rate": rate,
        "channels": channels,
        "sampwidth": sampwidth,
        "duration": (frames / float(rate)) if rate else 0.0,
        "peak": peak,
        "peak_dbfs": (20 * math.log10(peak)) if peak > 0 else float("-inf"),
        "rms": rms,
        "clipped_fraction": clipped_fraction,
        "clipping": clipped_fraction > 0.001,
        "size": os.path.getsize(path) if os.path.isfile(path) else 0,
    }


def mic_test(seconds=3.0, out_path=None):
    """Record `seconds` and report whether real audio arrived.

    Returns dict(path, recorder, failures, size, duration, rate,
    channels, peak, peak_dbfs, rms, silent). Raises AudioError with
    recorder stderr + fix when recording cannot start/stop at all.
    """
    if out_path is None:
        fd, out_path = tempfile.mkstemp(prefix="voicemint-mic-test-",
                                        suffix=".wav")
        os.close(fd)
        os.remove(out_path)  # Recorder creates it; avoid corpse file
    rec = Recorder(out_path)
    rec.start()  # raises AudioError with every recorder's stderr
    try:
        time.sleep(max(0.0, float(seconds) - rec.elapsed))
    finally:
        path, _duration = rec.stop()
    stats = wav_stats(path)
    stats.update({
        "path": path,
        "recorder": rec.recorder,
        "failures": list(rec.failures),
        "silent": stats["peak"] < SILENCE_PEAK,
    })
    return stats


def tail_peak(path, tail_bytes=16384):
    """Peak amplitude (0..1) of the most recent samples in a WAV
    being written right now. The header may be incomplete mid-
    recording, so this reads raw int16 samples from the file tail
    (skipping the 44-byte header). Returns 0.0 when unavailable.
    Used for the dictation pill's level bars + silence detection."""
    try:
        size = os.path.getsize(path)
        if size <= 44:
            return 0.0
        with open(path, "rb") as fh:
            fh.seek(max(44, size - tail_bytes))
            raw = fh.read()
    except OSError:
        return 0.0
    raw = raw[:len(raw) - (len(raw) % 2)]
    if not raw:
        return 0.0
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return 0.0
    return max(max(samples), -min(samples)) / 32768.0


def play(path):
    name, _ = find_player()
    if not name:
        raise AudioError(
            "No audio player found (paplay/aplay/ffplay).\n"
            "Install one with:  sudo apt install pulseaudio-utils")
    if name == "ffplay":
        argv = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
    else:
        argv = [name, path]
    return subprocess.Popen(argv, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
