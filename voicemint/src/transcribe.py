"""VoiceMint local transcription backends.

Detection order (first available wins):
  1. whisper.cpp CLI   (whisper-cli or main + a ggml model file)
  2. openai-whisper    (whisper CLI)
  3. faster-whisper    (Python module, run in a subprocess)

faster-whisper is only "available" when a Python interpreter can
actually import it: first VoiceMint's own venv
(~/.local/share/voicemint/venv, created by `voicemint --setup`),
otherwise the system Python running VoiceMint. A `faster-whisper`
executable on PATH (e.g. from pipx) does NOT count — its module
lives in the pipx venv and system Python cannot import it, which
previously made detection pass and transcription fail.

Everything runs 100% locally. No audio ever leaves the machine.

faster-whisper note: VoiceMint recordings are 16 kHz mono WAV, so we
decode them ourselves (wave + numpy int16 -> float32) and hand
model.transcribe() a numpy array. That bypasses faster-whisper's
PyAV decode_audio entirely — a faster-whisper/PyAV version mismatch
(av.open(metadata_errors=...) TypeError, seen on real Mint) can then
never crash transcription of our own recordings. Non-WAV files given
to --file still fall back to the path (PyAV) route.
"""
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave

LANGUAGES = ["auto", "en", "hi", "mr"]
MODELS = ["tiny", "base", "small"]

# Quality presets (full-window picker). Balanced is the default:
# base + greedy beam 1 is the accuracy/speed sweet spot on CPU
# (on Harsh's Mint base/beam5 took 7.9s auto-language, 4.3s with
# explicit English; greedy beam 1 trims decoder cost further while
# keeping base accuracy on clean audio); tiny (the
# old setup default) was the main cause of wrong transcripts.
QUALITY_PROFILES = {
    "fast":     {"model": "tiny",  "beam_size": 1},
    "balanced": {"model": "base",  "beam_size": 1},
    "accurate": {"model": "small", "beam_size": 5},
}
QUALITIES = ["fast", "balanced", "accurate"]
DEFAULT_QUALITY = "balanced"
# Names/jargon Whisper otherwise mangles; editable in the full window.
DEFAULT_INITIAL_PROMPT = "Harsh Pawar, VIT, AIML, VoiceMint, MintSuite."
CLIPPING_PEAK = 0.99   # sample at/above this counts as clipped
CLIPPING_FRACTION = 0.001  # >0.1% clipped samples = truly too hot;
# a lone peak spike (pop/plosive) at healthy RMS must not warn
TARGET_PEAK = 0.9      # normalize recordings toward this peak


def parse_custom_words(spec):
    """'voicemen = VoiceMint; harsh pawar -> Harsh Pawar' ->
    [(heard, wanted), ...]. Separators: ';' or newline between
    pairs, '=' or '->' inside a pair. Junk pairs are skipped."""
    pairs = []
    for chunk in re.split(r"[;\n]+", spec or ""):
        if "->" in chunk:
            heard, wanted = chunk.split("->", 1)
        elif "=" in chunk:
            heard, wanted = chunk.split("=", 1)
        else:
            continue
        heard, wanted = heard.strip(), wanted.strip()
        if heard and wanted:
            pairs.append((heard, wanted))
    return pairs


def apply_custom_words(text, spec):
    """Post-transcription fix list (both engines): case-insensitive,
    whole-word/phrase replacements, e.g. voicemen -> VoiceMint.
    The wanted spelling is inserted exactly as written."""
    if not text or not spec:
        return text
    for heard, wanted in parse_custom_words(spec):
        pattern = r"(?<!\w)" + re.escape(heard) + r"(?!\w)"
        text = re.sub(pattern, lambda _m, w=wanted: w, text,
                      flags=re.IGNORECASE)
    return text


def resolve_quality(settings=None, quality=None, model_override=None):
    """Effective {quality, model, beam_size} from settings/overrides.

    Quality preset decides model+beam; an explicit model_override
    (CLI --model) wins for the model and keeps the preset's beam.
    Unknown quality falls back to balanced (base, beam 1).
    """
    settings = settings or {}
    name = quality or settings.get("quality") or DEFAULT_QUALITY
    if name not in QUALITY_PROFILES:
        name = DEFAULT_QUALITY
    profile = QUALITY_PROFILES[name]
    model = model_override or profile["model"]
    if model not in MODELS:
        model = profile["model"]
    return {"quality": name, "model": model,
            "beam_size": profile["beam_size"]}

SETUP_COMMAND = "voicemint --setup"

INSTALL_OPTIONS = (
    "No local Whisper engine found. VoiceMint still records, plays back "
    "and keeps history — run this ONE command to enable transcription:\n"
    "\n"
    "  voicemint --setup\n"
    "\n"
    "That creates VoiceMint's own Python venv at\n"
    "  ~/.local/share/voicemint/venv\n"
    "and installs faster-whisper into it (no sudo, nothing system-wide; "
    "needs internet once, ~100 MB). It also pre-downloads the model so "
    "the first transcription works straight away.\n"
    "\n"
    "Alternatives, if you already use them:\n"
    "  pipx install openai-whisper     # whisper CLI\n"
    "  whisper.cpp: put whisper-cli on PATH and a ggml model at\n"
    "    ~/.local/share/voicemint/models/ggml-base.bin\n"
    "\n"
    "Note: `pipx install faster-whisper` does NOT work for VoiceMint — "
    "pipx isolates the module where VoiceMint's Python cannot import it. "
    "Use `voicemint --setup` instead.\n"
    "\n"
    "Recommended for Hindi/Marathi: model 'small' (better accuracy) "
    "or 'base' (faster). 'tiny' is fastest but weakest for hi/mr."
)


class TranscribeError(RuntimeError):
    pass


# ------------------------------------------------------------ paths / venv
def data_dir():
    """VoiceMint data dir (VOICEMINT_DATA_DIR overrides, for tests)."""
    override = os.environ.get("VOICEMINT_DATA_DIR")
    if override:
        return override
    return os.path.join(os.path.expanduser("~"),
                        ".local", "share", "voicemint")


def venv_dir():
    return os.path.join(data_dir(), "venv")


def venv_python():
    return os.path.join(venv_dir(), "bin", "python")


def _cache_path():
    return os.path.join(data_dir(), "engine-cache.json")


# ------------------------------------------------------- importability probe
_FIND_SPEC_SNIPPET = (
    "import importlib.util, sys\n"
    "sys.exit(0 if importlib.util.find_spec('faster_whisper') else 1)\n"
)


def _python_mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _read_cache():
    try:
        with open(_cache_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_cache(python_path, ok):
    """Cache a positive probe so launches skip the subprocess check.

    Keyed by interpreter path + mtime; a recreated venv changes the
    mtime and invalidates the entry. Negatives are not cached, so
    installing an engine is picked up on the very next launch.
    """
    if not ok:
        return
    try:
        os.makedirs(data_dir(), exist_ok=True)
        cache = _read_cache()
        cache[python_path] = {"mtime": _python_mtime(python_path),
                              "ok": True, "checked_at": time.time()}
        with open(_cache_path(), "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
    except Exception:
        pass  # cache is an optimisation only


def _cached_ok(python_path):
    entry = _read_cache().get(python_path)
    return bool(entry and entry.get("ok")
                and entry.get("mtime") == _python_mtime(python_path))


def python_can_import_faster(python_path):
    """True if this interpreter can import faster_whisper.

    Uses find_spec in a subprocess (fast, does not load ctranslate2).
    """
    if not python_path or not os.path.isfile(python_path):
        return False
    if not os.access(python_path, os.X_OK):
        return False
    if _cached_ok(python_path):
        return True
    try:
        proc = subprocess.run([python_path, "-c", _FIND_SPEC_SNIPPET],
                              capture_output=True, text=True, timeout=30)
    except Exception:
        return False
    ok = proc.returncode == 0
    _write_cache(python_path, ok)
    return ok


def _system_can_import_faster():
    try:
        import importlib.util
        return importlib.util.find_spec("faster_whisper") is not None
    except Exception:
        return False


def faster_whisper_python():
    """Interpreter that can import faster_whisper, or None.

    VoiceMint's own venv wins (known-good, created by --setup);
    system Python is the fallback for users who installed the
    module themselves.
    """
    candidate = venv_python()
    if python_can_import_faster(candidate):
        return candidate
    if _system_can_import_faster():
        return sys.executable
    return None


def _faster_whisper_available():
    return faster_whisper_python() is not None


# ------------------------------------------------- WAV -> float32 samples
def wav_to_float32(path):
    """Decode a PCM WAV ourselves. Returns (samples, rate).

    samples: list of floats in [-1.0, 1.0], mono (channels averaged).
    Raises ValueError for non-WAV / unsupported sample widths — the
    caller then falls back to handing faster-whisper the path.
    This mirrors the numpy loader in the subprocess snippet; keeping a
    pure-stdlib twin makes the conversion unit-testable without numpy.
    """
    try:
        with wave.open(path, "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except Exception as exc:
        raise ValueError("not a readable WAV: %s" % exc)
    if channels < 1 or rate <= 0:
        raise ValueError("bad WAV header: %d ch, %d Hz" % (channels, rate))
    if width == 1:      # unsigned 8-bit
        values = [(b - 128) / 128.0 for b in raw]
    elif width == 2:    # signed 16-bit (what parecord writes)
        count = len(raw) // 2
        values = [v / 32768.0
                  for v in struct.unpack("<%dh" % count, raw[:count * 2])]
    elif width == 3:    # signed 24-bit, little-endian
        values = []
        for i in range(0, len(raw) - 2, 3):
            v = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16)
            if v >= 0x800000:
                v -= 0x1000000
            values.append(v / 8388608.0)
    elif width == 4:    # signed 32-bit
        count = len(raw) // 4
        values = [v / 2147483648.0
                  for v in struct.unpack("<%di" % count, raw[:count * 4])]
    else:
        raise ValueError("unsupported WAV sample width: %d" % width)
    if channels > 1:    # downmix: mean of each frame's channels
        frames = len(values) // channels
        values = [sum(values[i * channels:(i + 1) * channels]) / channels
                  for i in range(frames)]
    # Clamp: clipped recordings sit exactly at +-1.0, never beyond.
    return [max(-1.0, min(1.0, v)) for v in values], rate


def resample_linear(samples, rate, target=16000):
    """Linear-interpolation resample to `target` Hz (guard for WAVs
    that are not already 16 kHz, so we never need the PyAV path)."""
    if rate == target or not samples:
        return list(samples)
    out_len = max(1, int(round(len(samples) * target / float(rate))))
    ratio = rate / float(target)
    out = []
    for i in range(out_len):
        pos = i * ratio
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def load_wav_16k_mono(path):
    """16 kHz mono float samples for a WAV file, or None if the file
    is not a WAV we can decode (caller falls back to the path)."""
    try:
        samples, rate = wav_to_float32(path)
    except Exception:
        return None
    return resample_linear(samples, rate, 16000)


# Numpy twin of the loader above, embedded in the venv subprocess.
# Returns a float32 array for WAVs, or the path itself for anything
# else (mp3 etc. via --file), so decode_audio/PyAV only ever runs
# for formats we cannot decode ourselves.
_WAV_LOADER_SNIPPET = (
    "import wave as _wave\n"
    "import numpy as _np\n"
    "def _load_audio(path):\n"
    "    try:\n"
    "        with _wave.open(path, 'rb') as _w:\n"
    "            _ch, _width, _rate = (_w.getnchannels(),\n"
    "                                  _w.getsampwidth(),\n"
    "                                  _w.getframerate())\n"
    "            _raw = _w.readframes(_w.getnframes())\n"
    "    except Exception:\n"
    "        return path  # not WAV: let faster-whisper/PyAV decode it\n"
    "    if _width == 1:\n"
    "        _a = (_np.frombuffer(_raw, dtype=_np.uint8)\n"
    "              .astype(_np.float32) - 128.0) / 128.0\n"
    "    elif _width == 2:\n"
    "        _a = (_np.frombuffer(_raw, dtype='<i2')\n"
    "              .astype(_np.float32) / 32768.0)\n"
    "    elif _width == 3:\n"
    "        _b = _np.frombuffer(_raw, dtype=_np.uint8)\n"
    "        _b = _b[:len(_b) // 3 * 3].reshape(-1, 3).astype(_np.int32)\n"
    "        _v = _b[:, 0] | (_b[:, 1] << 8) | (_b[:, 2] << 16)\n"
    "        _v = _np.where(_v >= 0x800000, _v - 0x1000000, _v)\n"
    "        _a = _v.astype(_np.float32) / 8388608.0\n"
    "    elif _width == 4:\n"
    "        _a = (_np.frombuffer(_raw, dtype='<i4')\n"
    "              .astype(_np.float32) / 2147483648.0)\n"
    "    else:\n"
    "        return path\n"
    "    if _ch > 1:  # downmix to mono\n"
    "        _a = _a[:len(_a) // _ch * _ch].reshape(-1, _ch).mean(axis=1)\n"
    "    if _rate != 16000 and len(_a):  # resample guard (linear)\n"
    "        _n = max(1, int(round(len(_a) * 16000 / float(_rate))))\n"
    "        _a = _np.interp(_np.linspace(0, len(_a) - 1, _n),\n"
    "                        _np.arange(len(_a)), _a)\n"
    "    return _np.ascontiguousarray(\n"
    "        _np.clip(_a, -1.0, 1.0), dtype=_np.float32)\n"
)


def prepare_samples(samples, rate=16000):
    """Trim silence + peak-normalize float samples (pure-stdlib twin
    of worker.prepare_audio). Returns (samples, info) with original
    peak/clipping, durations, gain. See worker.py for rationale."""
    info = {"peak": 0.0, "clipping": False, "gain": 1.0,
            "audio_seconds": 0.0, "trimmed_seconds": 0.0}
    if not samples:
        return list(samples), info
    info["audio_seconds"] = len(samples) / float(rate)
    peak = max(abs(v) for v in samples)
    info["peak"] = peak
    clipped = sum(1 for v in samples if abs(v) >= CLIPPING_PEAK)
    info["clipping"] = bool(samples) and (
        clipped / len(samples) > CLIPPING_FRACTION)
    out = list(samples)
    frame = max(1, int(rate * 0.02))
    frames = len(out) // frame
    if frames > 2 and peak > 0:
        rms = []
        for i in range(frames):
            chunk = out[i * frame:(i + 1) * frame]
            rms.append((sum(v * v for v in chunk) / frame) ** 0.5)
        threshold = max(0.01, max(rms) * 0.08)
        loud = [i for i, v in enumerate(rms) if v >= threshold]
        if loud:
            pad = int(rate * 0.1)
            start = max(0, loud[0] * frame - pad)
            end = min(len(out), (loud[-1] + 1) * frame + pad)
            out = out[start:end]
    info["trimmed_seconds"] = len(out) / float(rate)
    if peak > TARGET_PEAK or (0 < peak < 0.5):
        gain = min(TARGET_PEAK / peak, 10.0)
        out = [max(-1.0, min(1.0, v * gain)) for v in out]
        info["gain"] = gain
    return out, info


# ------------------------------------------------------------------- setup
# Belt-and-braces alongside the PyAV bypass: keep faster-whisper, av
# and numpy mutually current in the venv, so even the --file path
# route (non-WAV) is not bitten by a version mismatch. numpy is
# explicit because our WAV loader needs it in the venv interpreter.
SETUP_PACKAGES = ["faster-whisper", "av", "numpy"]


def setup_commands(python=None, target_venv=None):
    """Exact argv lists --setup runs, in order. No sudo, no shell."""
    python = python or sys.executable or "python3"
    target_venv = target_venv or venv_dir()
    venv_py = os.path.join(target_venv, "bin", "python")
    return [
        [python, "-m", "venv", target_venv],
        [venv_py, "-m", "pip", "install", "--upgrade"] + SETUP_PACKAGES,
    ]


# Setup verification: build a synthetic 16 kHz WAV, decode it with
# OUR loader (asserting a numpy array comes back, so PyAV is bypassed),
# and — unless argv[1] is '-' (--no-model) — really transcribe that
# array with the model. Prints package versions either way.
_VERIFY_SNIPPET = (
    "import importlib.metadata as _md, math, os, struct, sys, tempfile\n"
    + _WAV_LOADER_SNIPPET
    + "for _pkg in ('faster-whisper', 'av', 'ctranslate2', 'numpy'):\n"
    "    try:\n"
    "        print('version %s %s' % (_pkg, _md.version(_pkg)))\n"
    "    except Exception:\n"
    "        print('version %s unknown' % _pkg)\n"
    "import wave as _w2\n"
    "_fd, _path = tempfile.mkstemp(suffix='.wav')\n"
    "os.close(_fd)\n"
    "with _w2.open(_path, 'wb') as _w:\n"
    "    _w.setnchannels(1); _w.setsampwidth(2); _w.setframerate(16000)\n"
    "    _w.writeframes(b''.join(struct.pack('<h', int(\n"
    "        8000 * math.sin(2 * math.pi * 440 * i / 16000)))\n"
    "        for i in range(16000)))\n"
    "_audio = _load_audio(_path)\n"
    "assert hasattr(_audio, 'dtype') and _audio.dtype.name == 'float32', \\\n"
    "    'WAV loader did not return a float32 array: %r' % type(_audio)\n"
    "assert len(_audio) == 16000, len(_audio)\n"
    "print('decode path OK: synthetic WAV -> float32 array '\n"
    "      '(PyAV bypassed)')\n"
    "if sys.argv[1] != '-':\n"
    "    from faster_whisper import WhisperModel\n"
    "    import os as _os\n"
    "    _model = WhisperModel(sys.argv[1], device='cpu',\n"
    "                          compute_type='int8',\n"
    "                          cpu_threads=min(4, _os.cpu_count() or 4))\n"
    "    _segments, _info = _model.transcribe(_audio)\n"
    "    _text = ' '.join(s.text.strip() for s in _segments).strip()\n"
    "    print('synthetic transcription OK (model %s, text %r)'\n"
    "          % (sys.argv[1], _text))\n"
    "os.unlink(_path)\n"
)


def _default_runner(argv):
    # No capture: pip/venv progress streams straight to the terminal
    # (or the GUI feedback label via run_setup's log lines).
    return subprocess.run(argv).returncode


def run_setup(model="base", log=print, runner=None, prefetch=True):
    """Create/repair the venv + install faster-whisper. Returns venv python.

    Re-running --setup is the repair path: even when faster-whisper
    already imports, it upgrades faster-whisper/av/numpy together
    (a version mismatch between them crashed transcription on real
    Mint) and verifies with a synthetic-WAV transcription through
    our numpy-array decode path. Raises TranscribeError with the
    exact fix command on failure. `runner(argv) -> returncode` is
    injectable for tests (no network).
    """
    if model not in MODELS:
        model = "base"
    runner = runner or _default_runner
    target = venv_dir()
    venv_py = venv_python()
    already = python_can_import_faster(venv_py)
    create_cmd, install_cmd = setup_commands(target_venv=target)

    if not os.path.isfile(venv_py):
        os.makedirs(data_dir(), exist_ok=True)
        log("Creating VoiceMint venv at %s ..." % target)
        log("  $ " + " ".join(create_cmd))
        if runner(create_cmd) != 0:
            raise TranscribeError(
                "Could not create the venv. On Linux Mint this "
                "usually means the python3-venv package is missing. "
                "Fix it with:\n"
                "  sudo apt install python3-venv\n"
                "then run again:\n"
                "  " + SETUP_COMMAND)

    log("%s faster-whisper + av + numpy in the venv "
        "(internet needed, ~100 MB first time) ..."
        % ("Upgrading/repairing" if already else "Installing"))
    log("  $ " + " ".join(install_cmd))
    if runner(install_cmd) != 0:
        if not already:
            raise TranscribeError(
                "pip install failed (see output above — usually no "
                "internet, or an unsupported Python version; "
                "faster-whisper needs Python 3.9+). Fix the cause, "
                "then run again:\n"
                "  " + SETUP_COMMAND)
        log("⚠ Upgrade failed (offline?) — keeping the existing "
            "install; verification below decides if it still works.")
    # Verify with a real import, not just find_spec.
    if runner([venv_py, "-c", "import faster_whisper"]) != 0:
        raise TranscribeError(
            "faster-whisper installed but does not import in %s. "
            "Delete the venv and retry:\n"
            "  rm -rf %s\n"
            "  %s" % (target, target, SETUP_COMMAND))
    _write_cache(venv_py, True)
    log("faster-whisper installed and importable ✓")

    # Verify the actual transcription path, not just imports: a
    # synthetic WAV decoded by our loader into a float32 array
    # (PyAV bypassed), transcribed for real unless --no-model.
    # This also pre-downloads the model on first setup.
    if prefetch and not model_cache_status(model)["faster-whisper"]:
        log("Pre-downloading the '%s' model (base ≈ 140 MB) and "
            "verifying with a synthetic transcription ..." % model)
    else:
        log("Verifying %s with a synthetic WAV ..."
            % ("transcription" if prefetch else "decode path"))
    verify = [venv_py, "-c", _VERIFY_SNIPPET,
              model if prefetch else "-"]
    if runner(verify) != 0:
        raise TranscribeError(
            "Setup verification failed (see output above — if the "
            "model download failed, check internet). The recording "
            "path itself is unaffected. Retry:\n"
            "  %s\n"
            "Still failing? Delete the venv and retry:\n"
            "  rm -rf %s\n"
            "  %s" % (SETUP_COMMAND, target, SETUP_COMMAND))
    log("Done. Check status:  voicemint --backends")
    log("Try it:               voicemint --record 5")
    return venv_py


# ------------------------------------------------------------- model cache
def model_cache_status(model="base"):
    """Which engines already have `model` downloaded locally."""
    home = os.path.expanduser("~")
    hf = os.path.join(home, ".cache", "huggingface", "hub",
                      "models--Systran--faster-whisper-%s" % model)
    return {
        "faster-whisper": os.path.isdir(hf),
        "openai-whisper": os.path.isfile(
            os.path.join(home, ".cache", "whisper", "%s.pt" % model)),
        "whisper.cpp": find_whisper_cpp_model(model) is not None,
    }


def _model_dirs():
    return [
        os.path.join(data_dir(), "models"),
        os.path.join(os.path.expanduser("~"), ".cache", "whisper.cpp"),
        os.path.join(os.path.expanduser("~"), "whisper.cpp", "models"),
        os.getcwd(),
    ]


def find_whisper_cpp_model(model):
    for folder in _model_dirs():
        for pattern in ("ggml-%s.bin" % model, "ggml-%s*.bin" % model):
            hits = sorted(glob.glob(os.path.join(folder, pattern)))
            if hits:
                return hits[0]
    return None


# --------------------------------------------------------------- detection
def detect_backends():
    """Return dict backend-name -> available bool, plus detail keys."""
    cpp_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    # Bare `main` is too generic to trust on PATH; only accept it next to
    # a models folder via VOICEMINT_WHISPER_CPP env override.
    env_bin = os.environ.get("VOICEMINT_WHISPER_CPP")
    if env_bin and os.path.isfile(env_bin):
        cpp_bin = env_bin
    faster_py = faster_whisper_python()
    try:
        import tinyasr_engine as _ta
        _packs = _ta.pack_status(data_dir())
        tinyasr_ready = bool(_ta.find_library(data_dir())
                             and _packs.get("silero_vad.onnx")
                             and (_packs.get("en-ru-uk.tzf")
                                  or _packs.get("hi-mr-ur.tzf")))
        tinyasr_status = _ta.status_line(data_dir())
    except Exception:
        tinyasr_ready, tinyasr_status = False, "unavailable"
    return {
        "tinyasr": tinyasr_ready,
        "tinyasr_status": tinyasr_status,
        "whisper.cpp": bool(cpp_bin),
        "whisper.cpp_bin": cpp_bin or "",
        "openai-whisper": bool(shutil.which("whisper")),
        "openai-whisper_bin": shutil.which("whisper") or "",
        "faster-whisper": faster_py is not None,
        "faster-whisper_python": faster_py or "",
        "venv_path": venv_dir(),
        "venv_exists": os.path.isfile(venv_python()),
    }


BACKEND_ORDER = ["whisper.cpp", "openai-whisper", "faster-whisper"]


def pick_backend(preferred="auto", found=None):
    """Explicit backend wins; "auto" = Whisper order ONLY.

    Turbo (TinyASR) is the default backend setting since the
    2027-01-01 A/B; "auto" is the stored value for an explicit
    Whisper choice. transcribe_detailed falls back to Whisper if
    Turbo is missing/fails, so a dictation is never lost.
    """
    found = found if found is not None else detect_backends()
    if preferred and preferred != "auto":
        if found.get(preferred):
            return preferred
        if preferred == "tinyasr":
            raise TranscribeError(
                "Turbo (TinyASR) is the default but not set up yet.\n"
                "Download its packs once (~64 MiB):\n"
                "  voicemint --setup-tinyasr\n"
                "…or use Whisper:  --engine whisper")
        raise TranscribeError(
            "Backend '%s' is selected in Settings but not installed.\n\n%s"
            % (preferred, INSTALL_OPTIONS))
    for name in BACKEND_ORDER:
        if found.get(name):
            return name
    return None


def next_step(found, recorder_name, model="base"):
    """The single exact command the user should run next."""
    if not recorder_name:
        return ("Install a recorder first:\n"
                "  sudo apt install pulseaudio-utils")
    chosen = None
    for name in BACKEND_ORDER:
        if found.get(name):
            chosen = name
            break
    if chosen is None:
        return ("Install the transcription engine (one-time):\n"
                "  " + SETUP_COMMAND)
    if chosen == "faster-whisper" \
            and not model_cache_status(model)["faster-whisper"]:
        return ("Engine ready; the '%s' model downloads on first use, "
                "or pre-download it now:\n"
                "  %s --model %s" % (model, SETUP_COMMAND, model))
    if chosen == "whisper.cpp" and not find_whisper_cpp_model(model):
        return ("whisper.cpp found but no ggml-%s model. Put it at:\n"
                "  ~/.local/share/voicemint/models/ggml-%s.bin"
                % (model, model))
    return ("All set (%s). Try:\n"
            "  voicemint --record 5" % chosen)


# --------------------------------------------------------- engine versions
_VERSIONS_SNIPPET = (
    "import importlib.metadata as md, json\n"
    "out = {}\n"
    "for pkg in ('faster-whisper', 'av', 'ctranslate2', 'numpy'):\n"
    "    try:\n"
    "        out[pkg] = md.version(pkg)\n"
    "    except Exception:\n"
    "        out[pkg] = 'unknown'\n"
    "print(json.dumps(out))\n"
)

VERSION_PACKAGES = ["faster-whisper", "av", "ctranslate2", "numpy"]


def engine_versions(python=None):
    """{package: version} in the faster-whisper interpreter.

    Queried via importlib.metadata in that interpreter (the venv),
    so --backends shows the versions that will actually run — the
    faster-whisper/PyAV mismatch is visible at a glance. Missing
    interpreter/packages report 'unknown', never raise.
    """
    python = python or faster_whisper_python()
    unknown = dict((pkg, "unknown") for pkg in VERSION_PACKAGES)
    if not python or not os.path.isfile(python):
        return unknown
    try:
        proc = subprocess.run([python, "-c", _VERSIONS_SNIPPET],
                              capture_output=True, text=True, timeout=30)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return unknown
    if not isinstance(data, dict):
        return unknown
    return dict((pkg, str(data.get(pkg) or "unknown"))
                for pkg in VERSION_PACKAGES)


# ------------------------------------------------------------ failure log
def transcribe_log_path():
    return os.path.join(data_dir(), "transcribe.log")


def _engine_failure(label, detail):
    """Short human error for pill/GUI; full detail goes to the log.

    The pill must never show a raw traceback (it did: a multi-line
    PyAV TypeError). User sees one line + exact repair command +
    where the details live; dictation adds the kept recording path.
    """
    log_path = transcribe_log_path()
    try:
        os.makedirs(data_dir(), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("\n=== %s %s ===\n%s\n" % (
                time.strftime("%Y-%m-%d %H:%M:%S"), label,
                (detail or "").strip() or "(no output)"))
    except Exception:
        pass  # logging must never mask the real error
    return TranscribeError(
        "Transcription failed (%s). Repair the engine with:\n"
        "  %s\n"
        "Details: %s" % (label, SETUP_COMMAND, log_path))


def log_timing(meta):
    """Append one timing line to transcribe.log (never raises)."""
    try:
        os.makedirs(data_dir(), exist_ok=True)
        with open(transcribe_log_path(), "a", encoding="utf-8") as fh:
            fh.write(
                "timing %s backend=%s model=%s quality=%s warm=%s "
                "record=%.2fs audio=%.2fs trimmed=%.2fs load=%.2fs "
                "transcribe=%.2fs peak=%.2f clipping=%s\n" % (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    meta.get("backend", ""), meta.get("model", ""),
                    meta.get("quality", ""), bool(meta.get("warm")),
                    float(meta.get("record_seconds") or 0),
                    float(meta.get("audio_seconds") or 0),
                    float(meta.get("trimmed_seconds") or 0),
                    float(meta.get("model_load_seconds") or 0),
                    float(meta.get("transcribe_seconds") or 0),
                    float(meta.get("peak") or 0),
                    bool(meta.get("clipping"))))
    except Exception:
        pass


def last_timing():
    """Most recent timing line from transcribe.log, or ''."""
    try:
        with open(transcribe_log_path(), encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh
                     if ln.startswith("timing ")]
        return lines[-1] if lines else ""
    except Exception:
        return ""


# -------------------------------------------------------------- transcribe
def _run_backend(chosen, audio_path, language, model, beam_size,
                 initial_prompt, warm_client):
    """Run one chosen backend; returns meta updates incl. text."""
    warm_fallback = None
    if chosen == "faster-whisper" and warm_client is not None:
        try:
            reply = warm_client.transcribe(
                audio_path, language=language, model=model,
                beam_size=beam_size, initial_prompt=initial_prompt)
            reply = dict(reply)
            reply["backend"] = chosen
            return reply
        except WarmWorkerError as exc:
            warm_fallback = str(exc)  # one-shot subprocess below
    if chosen == "tinyasr":
        result = _run_tinyasr(audio_path, language,
                              context=initial_prompt)
    elif chosen == "whisper.cpp":
        result = {"text": _run_whisper_cpp(audio_path, language, model)}
    elif chosen == "openai-whisper":
        result = {"text": _run_openai_whisper(audio_path, language,
                                              model)}
    else:
        result = _run_faster_whisper(audio_path, language, model,
                                     beam_size=beam_size,
                                     initial_prompt=initial_prompt)
    result = dict(result)
    result["backend"] = chosen
    if warm_fallback is not None:
        result["warm_fallback"] = warm_fallback
    return result


def transcribe_detailed(audio_path, language="auto", model="base",
                        backend="tinyasr", beam_size=1,
                        initial_prompt="", quality="",
                        warm_client=None, duration=0, custom_words=""):
    """Transcribe + return timing/level metadata dict.

    Keys: text, backend, model, quality, warm, record_seconds,
    audio_seconds, trimmed_seconds, model_load_seconds,
    transcribe_seconds, peak, clipping, language_detected,
    fallback_note ('' normally; set when Turbo could not run and
    Whisper took over, or Auto language routed to Whisper).
    Turbo is the default; if it is missing or fails at runtime,
    Whisper transcribes that dictation instead — the recording and
    transcript are never lost to an engine failure.
    """
    if not os.path.isfile(audio_path):
        raise TranscribeError("Audio file not found: %s" % audio_path)
    if language not in LANGUAGES:
        language = "auto"
    fallback_note = ""
    # Turbo needs one explicit language; Auto routes to Whisper
    # (guessing en would wreck Hindi dictation). Set en/hi/mr in
    # the full window to get Turbo + live pill words.
    if backend == "tinyasr" and language == "auto":
        backend = "auto"
        fallback_note = ("Auto language \u2192 Whisper "
                         "(Turbo needs en/hi/mr)")
    try:
        chosen = pick_backend(backend)
    except TranscribeError as turbo_exc:
        if backend != "tinyasr":
            raise
        chosen = pick_backend("auto")
        if chosen is None:
            raise turbo_exc
        fallback_note = ("Turbo not set up \u2192 Whisper \u00b7 run "
                         "voicemint --setup-tinyasr")
    if chosen is None:
        raise TranscribeError(INSTALL_OPTIONS)
    if model not in MODELS:
        model = "base"
    meta = {"backend": chosen, "model": model, "quality": quality,
            "warm": False, "record_seconds": float(duration or 0),
            "audio_seconds": 0.0, "trimmed_seconds": 0.0,
            "model_load_seconds": 0.0, "transcribe_seconds": 0.0,
            "peak": 0.0, "clipping": False, "language_detected": "",
            "fallback_note": fallback_note}
    started = time.time()
    try:
        result = _run_backend(chosen, audio_path, language, model,
                              beam_size, initial_prompt, warm_client)
    except Exception as turbo_exc:
        if chosen != "tinyasr":
            raise
        whisper = pick_backend("auto")
        if whisper is None:
            raise
        result = _run_backend(whisper, audio_path, language, model,
                              beam_size, initial_prompt, warm_client)
        meta["fallback_note"] = (
            "Turbo failed \u2192 Whisper (%s)"
            % str(turbo_exc).splitlines()[0][:80])
    meta.update(result)
    meta["record_seconds"] = float(duration or 0)
    meta["text"] = apply_custom_words(meta.get("text", ""),
                                      custom_words)
    if not meta.get("transcribe_seconds"):
        meta["transcribe_seconds"] = time.time() - started
    log_timing(meta)
    return meta


def transcribe(audio_path, language="auto", model="base",
               backend="tinyasr", beam_size=1, initial_prompt="",
               warm_client=None, custom_words=""):
    """Transcribe audio_path locally. Returns (text, backend_used)."""
    meta = transcribe_detailed(
        audio_path, language=language, model=model, backend=backend,
        beam_size=beam_size, initial_prompt=initial_prompt,
        warm_client=warm_client, custom_words=custom_words)
    return meta["text"], meta["backend"]


def _run_tinyasr(audio_path, language, context=""):
    """Turbo engine: same WAV decode + silence-trim/normalize prep
    as Whisper, then TinyASR file mode. Packs stay loaded in this
    process (pill dictations after the first are warm)."""
    import tinyasr_engine as ta
    samples = load_wav_16k_mono(audio_path)
    if samples is None:
        raise TranscribeError(
            "Turbo (TinyASR) takes WAV audio; '%s' is not a WAV it "
            "can decode. Use Whisper for this file: --engine whisper"
            % os.path.basename(audio_path))
    prepared, info = prepare_samples(samples)
    try:
        text, meta = ta.get_engine(data_dir()).transcribe_samples(
            prepared, language, context=context)
    except ta.TinyASRError as exc:
        raise TranscribeError(str(exc))
    meta["text"] = text
    meta.update(info)
    return meta


def run_setup_tinyasr(log=print):
    """voicemint --setup-tinyasr: download Turbo packs once."""
    import tinyasr_engine as ta
    if not ta.find_library(data_dir()):
        raise TranscribeError(
            "TinyASR library (libtinyasr.so) not found — reinstall "
            "VoiceMint from the latest voicemint.zip first "
            "(./install.sh), then re-run: %s" % ta.SETUP_COMMAND)
    try:
        ta.download_packs(data_dir(), log=log)
    except ta.TinyASRError as exc:
        raise TranscribeError(str(exc))
    log("Turbo status: %s" % ta.status_line(data_dir()))
    log("Turbo is the default engine (explicit en/hi/mr language; "
        "Auto uses Whisper).")
    log("Dictate with Super+Shift+V \u2014 live words show in the pill.")
    log("Whisper anytime:  --engine whisper  (or Engine picker)")


def _run_whisper_cpp(audio_path, language, model):
    found = detect_backends()
    binary = found["whisper.cpp_bin"]
    model_path = find_whisper_cpp_model(model)
    if not model_path:
        raise TranscribeError(
            "whisper.cpp found but no ggml-%s model file.\n"
            "Download it and place it at "
            "~/.local/share/voicemint/models/ggml-%s.bin\n"
            "  ./models/download-ggml-model.sh %s" % (model, model, model))
    with tempfile.TemporaryDirectory() as tmp:
        out_base = os.path.join(tmp, "out")
        argv = [binary, "-m", model_path, "-f", audio_path,
                "-otxt", "-of", out_base, "-nt"]
        if language != "auto":
            argv += ["-l", language]
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=1800)
        txt = out_base + ".txt"
        if proc.returncode != 0 or not os.path.isfile(txt):
            raise _engine_failure(
                "whisper.cpp", proc.stderr or proc.stdout)
        with open(txt, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()


def _run_openai_whisper(audio_path, language, model):
    with tempfile.TemporaryDirectory() as tmp:
        argv = ["whisper", audio_path, "--model", model,
                "--output_format", "txt", "--output_dir", tmp,
                "--fp16", "False", "--verbose", "False"]
        if language != "auto":
            argv += ["--language", language]
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=1800)
        stem = os.path.splitext(os.path.basename(audio_path))[0]
        txt = os.path.join(tmp, stem + ".txt")
        if proc.returncode != 0 or not os.path.isfile(txt):
            raise _engine_failure(
                "openai-whisper", proc.stderr or proc.stdout)
        with open(txt, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()


# Numpy silence-trim + peak-normalize, mirroring worker.prepare_audio
# and prepare_samples() above. Sets _peak/_clipping/_audio_sec/
# _trim_sec for the JSON reply.
_PREP_SNIPPET = (
    "def _prepare(_a):\n"
    "    import numpy as _np\n"
    "    _info = {'peak': 0.0, 'clipping': False, 'gain': 1.0,"
    " 'audio_seconds': 0.0, 'trimmed_seconds': 0.0}\n"
    "    if _a is None or len(_a) == 0:\n"
    "        return _a, _info\n"
    "    _info['audio_seconds'] = len(_a) / 16000.0\n"
    "    _peak = float(_np.max(_np.abs(_a)))\n"
    "    _info['peak'] = _peak\n"
    "    _info['clipping'] = bool(len(_a)) and float("
     "_np.mean(_np.abs(_a) >= 0.99)) > 0.001\n"
    "    _frame = 320\n"
    "    _frames = len(_a) // _frame\n"
    "    if _frames > 2 and _peak > 0:\n"
    "        _rms = _np.sqrt(_np.mean("
    "_a[:_frames * _frame].reshape(_frames, _frame)"
    ".astype(_np.float64) ** 2, axis=1))\n"
    "        _thr = max(0.01, float(_np.max(_rms)) * 0.08)\n"
    "        _loud = _np.nonzero(_rms >= _thr)[0]\n"
    "        if len(_loud):\n"
    "            _start = max(0, int(_loud[0]) * _frame - 1600)\n"
    "            _end = min(len(_a), (int(_loud[-1]) + 1) * _frame"
    " + 1600)\n"
    "            _a = _a[_start:_end]\n"
    "    _info['trimmed_seconds'] = len(_a) / 16000.0\n"
    "    if _peak > 0.9 or (0 < _peak < 0.5):\n"
    "        _gain = min(0.9 / _peak, 10.0)\n"
    "        _a = _np.clip(_a * _gain, -1.0, 1.0)\n"
    "        _info['gain'] = float(_gain)\n"
    "    return _np.ascontiguousarray(_a, dtype=_np.float32), _info\n"
)

_FASTER_SNIPPET = (
    "import json, os, sys, time\n"
    + _WAV_LOADER_SNIPPET
    + _PREP_SNIPPET
    + "from faster_whisper import WhisperModel\n"
    "_t0 = time.time()\n"
    "model = WhisperModel(sys.argv[2], device='cpu',"
    " compute_type='int8', cpu_threads=min(4, os.cpu_count() or 4))\n"
    "_load = time.time() - _t0\n"
    "lang = None if sys.argv[3] == 'auto' else sys.argv[3]\n"
    "# WAV -> float32 array (PyAV decode_audio bypassed); only a\n"
    "# non-WAV --file falls back to passing the path through.\n"
    "audio = _load_audio(sys.argv[1])\n"
    "_info = {'peak': 0.0, 'clipping': False, 'gain': 1.0,"
    " 'audio_seconds': 0.0, 'trimmed_seconds': 0.0}\n"
    "if not isinstance(audio, str):\n"
    "    audio, _info = _prepare(audio)\n"
    "_t0 = time.time()\n"
    "segments, _detected = model.transcribe(\n"
    "    audio, language=lang, beam_size=int(sys.argv[4]),\n"
    "    vad_filter=True, condition_on_previous_text=False,\n"
    "    temperature=0.0,\n"
    "    initial_prompt=sys.argv[5] or None)\n"
    "_text = ' '.join(s.text.strip() for s in segments).strip()\n"
    "_out = {'text': _text, 'model_load_seconds': _load,"
    " 'transcribe_seconds': time.time() - _t0,"
    " 'language_detected': getattr(_detected, 'language', '') or '',"
    " 'warm': False}\n"
    "_out.update(_info)\n"
    "print(json.dumps(_out))\n"
)


def faster_whisper_argv(audio_path, language, model, python=None,
                        beam_size=1, initial_prompt=""):
    """Argv for the faster-whisper subprocess (venv python preferred)."""
    python = python or faster_whisper_python()
    if not python:
        raise TranscribeError(INSTALL_OPTIONS)
    return [python, "-c", _FASTER_SNIPPET, audio_path, model, language,
            str(int(beam_size or 1)), initial_prompt or ""]


def _run_faster_whisper(audio_path, language, model, beam_size=1,
                        initial_prompt=""):
    """One-shot subprocess transcription. Returns metadata dict
    (text + timings/peak). CLI --file/--record use this; pill
    dictation uses the warm worker instead."""
    argv = faster_whisper_argv(audio_path, language, model,
                               beam_size=beam_size,
                               initial_prompt=initial_prompt)
    proc = subprocess.run(argv, capture_output=True, text=True,
                          timeout=1800)
    if proc.returncode != 0:
        raise _engine_failure(
            "faster-whisper",
            "interpreter: %s\n%s" % (argv[0],
                                      proc.stderr or proc.stdout))
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if isinstance(data, dict) and "text" in data:
            return data
    except Exception:
        pass
    return {"text": proc.stdout.strip()}


# ------------------------------------------------------------ warm worker
class WarmWorkerError(RuntimeError):
    """Worker unreachable/died — caller falls back to one-shot."""


def worker_script_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "worker.py")


class WarmWorkerClient:
    """Persistent faster-whisper worker owned by the pill process.

    Model loads once (warmed on pill start / first toggle, in
    parallel with the user speaking) and stays resident, so stopping
    dictation only pays transcription, not model load + interpreter
    startup. JSON lines over stdin/stdout; a dead worker is
    restarted once per request, then WarmWorkerError tells the
    caller to fall back to the one-shot subprocess.
    """

    def __init__(self, python=None, argv=None, popen_factory=None,
                 timeout=180):
        self._python = python
        self._argv = argv            # test override (fake worker)
        self._popen = popen_factory or subprocess.Popen
        self._timeout = timeout
        self._proc = None
        self._lock = threading.Lock()
        self._next_id = 0
        self.warmed_models = set()

    def _command(self):
        if self._argv:
            return list(self._argv)
        python = self._python or faster_whisper_python()
        if not python:
            raise WarmWorkerError("no faster-whisper interpreter")
        return [python, worker_script_path()]

    def _ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = self._popen(
            self._command(), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1)
        self.warmed_models = set()
        return self._proc

    @property
    def running(self):
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self):
        return self._proc.pid if self._proc is not None else None

    def _request_once(self, payload):
        proc = self._ensure_started()
        self._next_id += 1
        payload = dict(payload, id=self._next_id)
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except Exception as exc:
            raise WarmWorkerError("worker write failed: %s" % exc)
        # Read with a deadline via a helper thread (portable select
        # on pipes is POSIX-only; pill is Linux, but tests are not
        # worth a platform branch).
        box = {}

        def _read():
            try:
                box["line"] = proc.stdout.readline()
            except Exception as exc:
                box["error"] = exc

        reader = threading.Thread(target=_read, daemon=True)
        reader.start()
        reader.join(self._timeout)
        if reader.is_alive() or not box.get("line"):
            self._kill()
            raise WarmWorkerError(
                "worker did not reply within %ss" % self._timeout)
        try:
            reply = json.loads(box["line"])
        except Exception as exc:
            self._kill()
            raise WarmWorkerError("worker bad reply: %s" % exc)
        if not reply.get("ok"):
            # Engine-level error (bad audio/model): surface short,
            # keep worker alive, do NOT silently one-shot retry.
            detail = reply.get("traceback") or reply.get("error") or ""
            raise _engine_failure("faster-whisper (warm worker)",
                                  detail)
        return reply

    def _kill(self):
        proc, self._proc = self._proc, None
        self.warmed_models = set()
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass

    def request(self, payload):
        with self._lock:
            try:
                return self._request_once(payload)
            except WarmWorkerError:
                # Restart once (fresh worker reloads the model),
                # then give up to the one-shot fallback.
                self._kill()
                return self._request_once(payload)

    def warm(self, model="base"):
        """Load `model` now so dictation stop does not pay for it.
        Safe to call from a background thread; failures are logged
        in the reply/exception for the caller to ignore or show."""
        reply = self.request({"cmd": "warm", "model": model})
        self.warmed_models.add(model)
        return reply

    def warm_async(self, model="base"):
        def _warm():
            try:
                self.warm(model)
            except Exception:
                pass  # transcribe path will retry/fallback + report
        threading.Thread(target=_warm, daemon=True).start()

    def transcribe(self, audio_path, language="auto", model="base",
                   beam_size=1, initial_prompt=""):
        reply = self.request({
            "cmd": "transcribe", "path": audio_path,
            "language": language, "model": model,
            "beam_size": int(beam_size or 1),
            "initial_prompt": initial_prompt or ""})
        self.warmed_models.add(model)
        return reply

    def shutdown(self):
        with self._lock:
            if self.running:
                try:
                    self._request_once({"cmd": "shutdown"})
                except Exception:
                    pass
            self._kill()
