#!/usr/bin/env python3
"""VoiceMint warm transcription worker (runs in the venv Python).

Spawned and owned by the pill process so the Whisper model is loaded
ONCE and kept warm — previously every dictation spawned a fresh
subprocess that reloaded the model, which dominated the wait after
stopping. Protocol: JSON lines on stdin/stdout.

  -> {"id": 1, "cmd": "warm", "model": "base"}
  <- {"id": 1, "ok": true, "model": "base", "model_load_seconds": 1.2,
      "warm": true}
  -> {"id": 2, "cmd": "transcribe", "path": "...wav", "model": "base",
      "language": "en", "beam_size": 1, "initial_prompt": "Harsh, VIT"}
  <- {"id": 2, "ok": true, "text": "...", "transcribe_seconds": 0.8,
      "model_load_seconds": 0.0, "audio_seconds": 4.0,
      "trimmed_seconds": 3.1, "peak": 0.99, "clipping": true,
      "language_detected": "en", "warm": true}
  -> {"cmd": "ping"}     <- {"ok": true, "pong": true, "models": [...]}
  -> {"cmd": "shutdown"} <- {"ok": true} then exits

Errors reply {"ok": false, "error": "..."} and the worker stays
alive. Audio prep (silence trim + peak normalize) happens here in
numpy; WAVs are decoded by our own loader so faster-whisper's PyAV
decode_audio never runs for VoiceMint recordings.
"""
import json
import os
import sys
import time
import wave

CLIPPING_PEAK = 0.99
CLIPPING_FRACTION = 0.001  # >0.1% clipped samples; lone spike is OK
TARGET_PEAK = 0.9


def load_audio(path):
    """WAV -> float32 numpy array (16k mono), or the path itself for
    non-WAV inputs (faster-whisper/PyAV fallback)."""
    import numpy as np
    try:
        with wave.open(path, "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except Exception:
        return path
    if width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8)
                 .astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        audio = (np.frombuffer(raw, dtype="<i2")
                 .astype(np.float32) / 32768.0)
    elif width == 3:
        buf = np.frombuffer(raw, dtype=np.uint8)
        buf = buf[:len(buf) // 3 * 3].reshape(-1, 3).astype(np.int32)
        vals = buf[:, 0] | (buf[:, 1] << 8) | (buf[:, 2] << 16)
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        audio = vals.astype(np.float32) / 8388608.0
    elif width == 4:
        audio = (np.frombuffer(raw, dtype="<i4")
                 .astype(np.float32) / 2147483648.0)
    else:
        return path
    if channels > 1:
        audio = (audio[:len(audio) // channels * channels]
                 .reshape(-1, channels).mean(axis=1))
    if rate != 16000 and len(audio):
        count = max(1, int(round(len(audio) * 16000 / float(rate))))
        audio = np.interp(np.linspace(0, len(audio) - 1, count),
                          np.arange(len(audio)), audio)
    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0),
                                dtype=np.float32)


def prepare_audio(audio, rate=16000):
    """Trim leading/trailing silence + peak-normalize a float array.

    Returns (audio, info) where info carries the ORIGINAL peak /
    clipping flag (so the pill can warn about mic level even though
    we normalized), durations, and the gain applied. Trimming cuts
    dead air Whisper would otherwise chew through; normalize rescues
    quiet recordings and pulls clipped ones back from +-1.0 (the
    distortion itself is already baked in — hence the warning).
    """
    import numpy as np
    info = {"peak": 0.0, "clipping": False, "gain": 1.0,
            "audio_seconds": 0.0, "trimmed_seconds": 0.0}
    if audio is None or len(audio) == 0:
        return audio, info
    info["audio_seconds"] = len(audio) / float(rate)
    peak = float(np.max(np.abs(audio)))
    info["peak"] = peak
    info["clipping"] = bool(len(audio)) and float(
        np.mean(np.abs(audio) >= CLIPPING_PEAK)) > CLIPPING_FRACTION
    # Energy trim: 20ms frames, threshold relative to peak with a
    # floor so near-silent recordings are not trimmed to nothing.
    frame = max(1, int(rate * 0.02))
    frames = len(audio) // frame
    if frames > 2 and peak > 0:
        trimmed = audio[:frames * frame].reshape(frames, frame)
        rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
        threshold = max(0.01, float(np.max(rms)) * 0.08)
        loud = np.nonzero(rms >= threshold)[0]
        if len(loud):
            pad = int(rate * 0.1)  # keep 100ms either side
            start = max(0, int(loud[0]) * frame - pad)
            end = min(len(audio), (int(loud[-1]) + 1) * frame + pad)
            audio = audio[start:end]
    info["trimmed_seconds"] = len(audio) / float(rate)
    if peak > TARGET_PEAK or (0 < peak < 0.5):
        gain = min(TARGET_PEAK / peak, 10.0)  # cap: don't amplify hiss
        audio = np.clip(audio * gain, -1.0, 1.0)
        info["gain"] = float(gain)
    return np.ascontiguousarray(audio, dtype=np.float32), info


class Worker:
    """Keeps loaded Whisper models warm across requests."""

    def __init__(self, model_factory=None):
        self._models = {}          # name -> (model, load_seconds)
        self._model_factory = model_factory

    def _load(self, name):
        if name in self._models:
            return self._models[name][0], 0.0
        started = time.time()
        if self._model_factory is not None:
            model = self._model_factory(name)
        else:
            from faster_whisper import WhisperModel
            model = WhisperModel(
                name, device="cpu", compute_type="int8",
                cpu_threads=min(4, os.cpu_count() or 4))
        load_seconds = time.time() - started
        self._models[name] = (model, load_seconds)
        return model, load_seconds

    def handle(self, request):
        cmd = request.get("cmd")
        if cmd == "ping":
            return {"ok": True, "pong": True,
                    "models": sorted(self._models)}
        if cmd == "shutdown":
            return {"ok": True, "shutdown": True}
        if cmd == "warm":
            name = request.get("model") or "base"
            _model, load_seconds = self._load(name)
            return {"ok": True, "model": name, "warm": True,
                    "model_load_seconds": load_seconds}
        if cmd == "transcribe":
            return self._transcribe(request)
        return {"ok": False, "error": "unknown cmd: %r" % (cmd,)}

    def _transcribe(self, request):
        name = request.get("model") or "base"
        model, load_seconds = self._load(name)
        audio = load_audio(request["path"])
        info = {"peak": 0.0, "clipping": False, "gain": 1.0,
                "audio_seconds": 0.0, "trimmed_seconds": 0.0}
        if not isinstance(audio, str):
            audio, info = prepare_audio(audio)
        language = request.get("language") or "auto"
        started = time.time()
        segments, detected = model.transcribe(
            audio,
            language=None if language == "auto" else language,
            beam_size=int(request.get("beam_size") or 1),
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,  # no fallback re-decodes (speed)
            initial_prompt=request.get("initial_prompt") or None)
        text = " ".join(s.text.strip() for s in segments).strip()
        result = {"ok": True, "text": text, "model": name,
                  "warm": load_seconds == 0.0,
                  "model_load_seconds": load_seconds,
                  "transcribe_seconds": time.time() - started,
                  "language_detected":
                      getattr(detected, "language", "") or ""}
        result.update(info)
        return result


def serve(stdin=None, stdout=None, worker=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    worker = worker or Worker()
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except Exception as exc:
            reply = {"ok": False, "error": "bad JSON: %s" % exc}
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
            continue
        try:
            reply = worker.handle(request)
        except Exception as exc:  # stay alive; parent decides fallback
            import traceback
            reply = {"ok": False, "error": str(exc),
                     "traceback": traceback.format_exc()}
        if "id" in request:
            reply["id"] = request["id"]
        stdout.write(json.dumps(reply) + "\n")
        stdout.flush()
        if reply.get("shutdown"):
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(serve())
