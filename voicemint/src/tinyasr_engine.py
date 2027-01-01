"""VoiceMint Turbo engine: TinyASR (Telegram) via its C API + ctypes.

DEFAULT engine since Harsh's 2027-01-01 A/B on his Mint (Turbo
0.5-0.6s vs Whisper base 3.7-4.2s, Hindi perfect). Whisper remains
the selectable fallback (--engine whisper / Engine picker) and takes
over automatically if Turbo is missing or fails mid-dictation.
Live pill words use the session API (partial events, display only);
the inserted text always comes from the file-mode full-context pass.

Upstream: https://github.com/dkaraush/tinyasr, Apache License 2.0,
pinned commit 82df8aaa266baacd80f54f80459028dd24e55b31 (library
version 10). The shipped native/libtinyasr.so was built from that
commit with `cargo build --release --features c-api` and
RUSTFLAGS="-C target-cpu=x86-64-v2" (generic; AVX2/AVX512 kernels are
runtime-dispatched inside the library, so AVX-only CPUs such as the
i5-2430M take the AVX/scalar path), then linked shared with
native/glibc_shim.c so it needs at most GLIBC_2.34 (Mint 21+).

Model packs are NOT in the ZIP. `voicemint --setup-tinyasr` downloads
them once (~64 MiB total) into <data_dir>/tinyasr/:
  en-ru-uk.tzf   English (+Russian/Ukrainian)  ~32 MiB gz / 37 MiB
  hi-mr-ur.tzf   Hindi/Marathi/Urdu            ~30 MiB gz / 41 MiB
  silero_vad.onnx speech detection (required)  ~2 MiB
Audio in: mono 16 kHz float [-1, 1]. One language per recognition —
"auto" is handled by the caller falling back to Whisper.
"""
import ctypes
import gzip
import json
import os
import shutil
import tempfile
import time
import urllib.request

TINYASR_COMMIT = "82df8aaa266baacd80f54f80459028dd24e55b31"
SETUP_COMMAND = "voicemint --setup-tinyasr"
_BASE_URL = ("https://huggingface.co/TelegramMessenger/TinyASR"
             "/resolve/main/models/")

# VoiceMint language -> (pack file, TinyASR language code).
# hi/mr use the Devanagari variants so output matches Whisper's script
# (plain "hi"/"mr" in this pack are the romanised variants).
LANGUAGE_PACKS = {
    "en": ("en-ru-uk.tzf", "en"),
    "hi": ("hi-mr-ur.tzf", "hi-Deva"),
    "mr": ("hi-mr-ur.tzf", "mr-Deva"),
}
PACK_FILES = ["en-ru-uk.tzf", "hi-mr-ur.tzf", "silero_vad.onnx"]
_DOWNLOAD_MB = {"en-ru-uk.tzf": 32, "hi-mr-ur.tzf": 30,
                "silero_vad.onnx": 2}


class TinyASRError(RuntimeError):
    pass


def pack_for_language(language):
    """(pack_file, tinyasr_code) or None for auto/unknown."""
    return LANGUAGE_PACKS.get(language)


def tinyasr_dir(data_dir):
    return os.path.join(data_dir, "tinyasr")


def library_candidates(data_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.get("VOICEMINT_TINYASR_LIB")
    candidates = []
    if env:
        candidates.append(env)
    candidates += [
        os.path.join(here, "native", "libtinyasr.so"),       # installed
        os.path.join(here, "..", "native", "libtinyasr.so"),  # repo
        os.path.join(tinyasr_dir(data_dir), "libtinyasr.so"),
    ]
    return candidates


def find_library(data_dir):
    for path in library_candidates(data_dir):
        if os.path.isfile(path):
            return os.path.normpath(path)
    return None


def pack_status(data_dir):
    """{filename: size_bytes or 0} for every required pack file."""
    folder = tinyasr_dir(data_dir)
    out = {}
    for name in PACK_FILES:
        path = os.path.join(folder, name)
        out[name] = os.path.getsize(path) if os.path.isfile(path) else 0
    return out


def missing_packs(data_dir, language=None):
    """Pack files still needed (for one language, or all)."""
    status = pack_status(data_dir)
    needed = ["silero_vad.onnx"]
    if language:
        pack = pack_for_language(language)
        if pack:
            needed.append(pack[0])
    else:
        needed = list(PACK_FILES)
    return [name for name in needed if not status.get(name)]


def is_ready(data_dir, language=None):
    return bool(find_library(data_dir)) and not missing_packs(
        data_dir, language)


def status_line(data_dir):
    lib = find_library(data_dir)
    packs = pack_status(data_dir)
    have = [n for n in PACK_FILES if packs[n]]
    if lib and len(have) == len(PACK_FILES):
        return "ready (Turbo, default) — library + en/hi-mr packs"
    bits = []
    bits.append("library %s" % ("found" if lib else "MISSING"))
    bits.append("packs %s" % (", ".join(have) if have else "none"))
    return "not set up (%s) — run: %s" % ("; ".join(bits), SETUP_COMMAND)


def download_packs(data_dir, log=print, opener=None):
    """Download + unpack missing packs into <data_dir>/tinyasr/.

    ~64 MiB once. Each file: download .gz to temp, gunzip to temp,
    rename into place — an interrupted download never leaves a
    half-written pack that the loader would choke on.
    """
    folder = tinyasr_dir(data_dir)
    os.makedirs(folder, exist_ok=True)
    todo = missing_packs(data_dir)
    if not todo:
        log("TinyASR packs already downloaded in %s" % folder)
        return folder
    total_mb = sum(_DOWNLOAD_MB.get(n, 0) for n in todo)
    log("Downloading TinyASR Turbo packs (~%d MiB, one-time) to %s"
        % (total_mb, folder))
    for name in todo:
        url = _BASE_URL + name + ".gz"
        log("  %s (~%d MiB) ..." % (name, _DOWNLOAD_MB.get(name, 0)))
        tmp_gz = tmp_out = None
        try:
            fd, tmp_gz = tempfile.mkstemp(dir=folder, suffix=".gz.part")
            os.close(fd)
            if opener is not None:
                opener(url, tmp_gz)
            else:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "VoiceMint"})
                with urllib.request.urlopen(req, timeout=120) as resp, \
                        open(tmp_gz, "wb") as fh:
                    shutil.copyfileobj(resp, fh, 1024 * 256)
            fd, tmp_out = tempfile.mkstemp(dir=folder, suffix=".part")
            os.close(fd)
            with gzip.open(tmp_gz, "rb") as src, \
                    open(tmp_out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 256)
            if os.path.getsize(tmp_out) < 100000:
                raise TinyASRError(
                    "downloaded %s looks truncated (%d bytes)"
                    % (name, os.path.getsize(tmp_out)))
            os.replace(tmp_out, os.path.join(folder, name))
            tmp_out = None
        except TinyASRError:
            raise
        except Exception as exc:
            raise TinyASRError(
                "TinyASR pack download failed (%s): %s\n"
                "Check internet, then re-run: %s"
                % (name, exc, SETUP_COMMAND))
        finally:
            for tmp in (tmp_gz, tmp_out):
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)
    log("TinyASR packs ready — Turbo is the default engine now. "
        "Try dictating (Super+Shift+V), or:  voicemint --record 5")
    return folder


def join_words(words):
    """TinyASR word dicts -> text, honouring join=true (no space)."""
    out = ""
    for word in words or []:
        text = (word or {}).get("text") or ""
        if not text:
            continue
        if out and not word.get("join"):
            out += " "
        out += text
    return out.strip()


class TinyASREngine:
    """Loaded TinyASR packs, cached per pack file (warm dictations).

    One instance per process (module-level singleton below): the pill
    process keeps packs loaded between dictations, like the warm
    Whisper worker. Each loaded pack is ~120 MiB RAM per upstream.
    """

    def __init__(self, data_dir, lib_path=None):
        self.data_dir = data_dir
        self.lib_path = lib_path or find_library(data_dir)
        self._lib = None
        self._models = {}  # pack file -> (models_ptr, load_seconds)

    def _load_lib(self):
        if self._lib is not None:
            return self._lib
        if not self.lib_path or not os.path.isfile(self.lib_path):
            raise TinyASRError(
                "TinyASR library (libtinyasr.so) not found. Reinstall "
                "VoiceMint from the latest voicemint.zip, or set "
                "VOICEMINT_TINYASR_LIB to the library path.")
        try:
            lib = ctypes.CDLL(self.lib_path)
        except OSError as exc:
            raise TinyASRError(
                "TinyASR library failed to load (%s): %s\n"
                "Whisper is unaffected — switch back with "
                "--engine whisper." % (self.lib_path, exc))
        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_load_file.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p,
                                            ctypes.c_uint32]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_float]
        lib.tinyasr_file_push.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t]
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_new.restype = ctypes.c_void_p
        lib.tinyasr_session_new.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_session_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_float]
        lib.tinyasr_session_push.restype = ctypes.c_char_p
        lib.tinyasr_session_push.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t]
        lib.tinyasr_session_finish.restype = ctypes.c_char_p
        lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        self._lib = lib
        return lib

    def version(self):
        return int(self._load_lib().tinyasr_version())

    def _models_for(self, pack_file):
        if pack_file in self._models:
            return self._models[pack_file][0], 0.0
        lib = self._load_lib()
        folder = tinyasr_dir(self.data_dir)
        pack_path = os.path.join(folder, pack_file)
        vad_path = os.path.join(folder, "silero_vad.onnx")
        for path in (pack_path, vad_path):
            if not os.path.isfile(path):
                raise TinyASRError(
                    "TinyASR pack missing: %s\n"
                    "Download the Turbo packs once (~64 MiB):\n"
                    "  %s" % (path, SETUP_COMMAND))
        err = ctypes.create_string_buffer(512)
        started = time.time()
        models = lib.tinyasr_load_file(
            pack_path.encode(), vad_path.encode(), err, len(err))
        if not models:
            raise TinyASRError(
                "TinyASR could not load %s: %s\n"
                "The pack may be corrupt — delete %s and re-run %s"
                % (pack_file, err.value.decode("utf-8", "replace"),
                   folder, SETUP_COMMAND))
        lib.tinyasr_set_threads(
            models, min(4, os.cpu_count() or 2))
        load_seconds = time.time() - started
        self._models[pack_file] = (models, load_seconds)
        return models, load_seconds

    def transcribe_samples(self, samples, language, context=""):
        """16 kHz mono float samples -> (text, meta dict).

        File mode (full-context pass, the accurate one). `context`
        is the names/jargon bias text (TinyASR set_context).
        """
        pack = pack_for_language(language)
        if pack is None:
            raise TinyASRError(
                "TinyASR needs an explicit language (en/hi/mr); "
                "'%s' falls back to Whisper." % language)
        pack_file, code = pack
        lib = self._load_lib()
        models, load_seconds = self._models_for(pack_file)
        err = ctypes.create_string_buffer(512)
        handle = lib.tinyasr_file_new(
            models, code.encode(), 0, err, len(err))
        if not handle:
            raise TinyASRError(
                "TinyASR session failed (%s): %s"
                % (code, err.value.decode("utf-8", "replace")))
        started = time.time()
        words = []
        try:
            if context:
                lib.tinyasr_file_set_context(
                    handle, context.encode(), None, None, 0.0)
            buf = (ctypes.c_float * len(samples))(*samples) \
                if samples else (ctypes.c_float * 1)(0.0)
            count = len(samples)
            chunk = 16000  # 1s chunks; any size is accepted
            for start in range(0, count, chunk):
                n = min(chunk, count - start)
                lib.tinyasr_file_push(
                    handle,
                    ctypes.cast(ctypes.byref(buf, start * 4),
                                ctypes.POINTER(ctypes.c_float)), n)
                words.extend(self._drain(handle))
            lib.tinyasr_file_finish(handle)
            words.extend(self._drain(handle))
        finally:
            lib.tinyasr_file_free(handle)
        meta = {"model": pack_file, "warm": load_seconds == 0.0,
                "model_load_seconds": load_seconds,
                "transcribe_seconds": time.time() - started,
                "language_detected": code}
        return join_words(words), meta

    def warm(self, language):
        """Preload a language pack (pill start, while user speaks)."""
        pack = pack_for_language(language)
        if pack:
            self._models_for(pack[0])

    def live_session(self, language, context=""):
        return LiveSession(self, language, context=context)

    def _drain(self, handle):
        words = []
        while True:
            raw = self._lib.tinyasr_file_next(handle)
            if not raw:
                return words
            try:
                words.extend(json.loads(raw.decode("utf-8")))
            except Exception:
                continue


def apply_live_events(state, events):
    """Fold TinyASR live events into display state (pure, tested).

    state: {"committed": [word...], "partial": [word...]}.
    commit appends final words; partial (open+tail) replaces the
    previous partial; replace swaps everything; eou is display-
    irrelevant. Returns the state."""
    for event in events or []:
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "commit":
            state["committed"].extend(event.get("words") or [])
            state["partial"] = []
        elif kind == "partial":
            state["partial"] = list(event.get("open") or []) \
                + list(event.get("tail") or [])
        elif kind == "replace":
            state["committed"] = list(event.get("words") or [])
            state["partial"] = []
    return state


def live_display_text(state):
    return join_words(list(state.get("committed") or [])
                      + list(state.get("partial") or []))


def cap_pill_text(text, max_words=9):
    """Last ~max_words words for the pill, '…' when earlier words
    are hidden. Keeps the pill small however long the dictation."""
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return "… " + " ".join(words[-max_words:])


class LiveSession:
    """Streaming session for live pill words (display only).

    low_cpu=1 + greedy beam: bounded cost on the AVX-only i5; the
    caller feeds ~0.5s chunks from a worker thread and abandons
    live display if it falls far behind — the inserted text always
    comes from the file-mode pass after stopping, so a live hiccup
    can never lose or corrupt a dictation.
    """

    def __init__(self, engine, language, context=""):
        pack = pack_for_language(language)
        if pack is None:
            raise TinyASRError(
                "Live Turbo words need an explicit language "
                "(en/hi/mr); '%s' uses Whisper." % language)
        pack_file, code = pack
        self._engine = engine
        self._lib = engine._load_lib()
        models, _load = engine._models_for(pack_file)
        err = ctypes.create_string_buffer(512)
        # beam=1 greedy (fastest; streaming text is greedy anyway),
        # low_cpu=1 for the i5-2430M.
        self._handle = self._lib.tinyasr_session_new(
            models, code.encode(), None, 1, 1, err, len(err))
        if not self._handle:
            raise TinyASRError(
                "TinyASR live session failed (%s): %s"
                % (code, err.value.decode("utf-8", "replace")))
        if context:
            self._lib.tinyasr_session_set_context(
                self._handle, context.encode(), None, None, 0.0)
        self._state = {"committed": [], "partial": []}
        self.text = ""

    def push(self, samples):
        """Feed 16 kHz mono floats; return current display text."""
        if not self._handle or not samples:
            return self.text
        buf = (ctypes.c_float * len(samples))(*samples)
        raw = self._lib.tinyasr_session_push(
            self._handle, buf, len(samples))
        return self._absorb(raw)

    def finish(self):
        if self._handle:
            raw = self._lib.tinyasr_session_finish(self._handle)
            self._absorb(raw)
        return self.text

    def _absorb(self, raw):
        if raw:
            try:
                apply_live_events(
                    self._state, json.loads(raw.decode("utf-8")))
            except Exception:
                pass  # display only; never break dictation
            self.text = live_display_text(self._state)
        return self.text

    def close(self):
        if self._handle:
            try:
                self._lib.tinyasr_session_free(self._handle)
            except Exception:
                pass
            self._handle = None


_ENGINE = None


def get_engine(data_dir):
    """Process-wide warm engine (pill process reuses loaded packs)."""
    global _ENGINE
    if _ENGINE is None or _ENGINE.data_dir != data_dir:
        _ENGINE = TinyASREngine(data_dir)
    return _ENGINE
