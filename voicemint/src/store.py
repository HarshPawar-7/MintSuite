"""VoiceMint history + settings store (SQLite, user-level only)."""
import os
import sqlite3
import time

DATA_DIR = os.path.join(os.path.expanduser("~"), ".local", "share", "voicemint")
DB_PATH = os.path.join(DATA_DIR, "history.db")
AUDIO_DIR = os.path.join(DATA_DIR, "audio")
# Recordings are kept only for replay/debugging; without a cap they
# grow ~1.9 MB per recorded minute forever (Harsh flagged storage).
# Keep the newest few; transcript history (tiny text) is kept.
AUDIO_KEEP = 20


def _audio_files(audio_dir=None):
    folder = audio_dir or AUDIO_DIR
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    files = []
    for name in names:
        if name.endswith(".wav") and name.startswith(
                ("voice-", "mic-test-")):
            path = os.path.join(folder, name)
            try:
                files.append((os.path.getmtime(path),
                              os.path.getsize(path), path))
            except OSError:
                pass
    return sorted(files, reverse=True)  # newest first


def audio_stats(audio_dir=None):
    """(count, total_bytes) of kept recordings."""
    files = _audio_files(audio_dir)
    return len(files), sum(size for _mtime, size, _path in files)


def prune_audio(audio_dir=None, keep=AUDIO_KEEP):
    """Delete oldest recordings beyond `keep`. Returns
    (deleted_count, freed_bytes). Only VoiceMint's own voice-*/
    mic-test-* WAVs are touched; history text stays."""
    deleted = freed = 0
    for _mtime, size, path in _audio_files(audio_dir)[max(0, keep):]:
        try:
            os.remove(path)
            deleted += 1
            freed += size
        except OSError:
            pass
    return deleted, freed

DEFAULTS = {
    "language": "auto",      # auto | en | hi | mr
    "model": "base",         # tiny | base | small (kept in sync
                             # with quality; base is the default —
                             # tiny was too inaccurate on real Mint)
    "quality": "balanced",   # fast=tiny/beam1, balanced=base/beam1,
                             # accurate=small/beam5
    "initial_prompt": "Harsh Pawar, VIT, AIML, VoiceMint, MintSuite.",
    "auto_copy": "1",
    "auto_type": "0",
    "backend": "tinyasr",    # tinyasr (Turbo, default since the
                             # 2027-01-01 A/B: 0.5s vs Whisper 3.7s)
                             # | auto (Whisper) | whisper.cpp |
                             # openai-whisper | faster-whisper.
                             # Turbo missing/failing falls back to
                             # Whisper for that dictation.
    # Custom-words fix list, applied after transcription (both
    # engines): "heard = wanted" pairs separated by ";" or newlines,
    # case-insensitive, whole words. Editable in the full window.
    "custom_words": "voicemen = VoiceMint",
    # Dictation pill (voicemint --toggle): seconds of silence after
    # speech before auto-stop; "0" = off, toggle press stops (default).
    "dictation_auto_stop": "0",
    "dictation_max_seconds": "120",  # hard guard, then transcribe
    # Fetch-update manifest URL (https .../version.json). Empty =
    # `voicemint --update` uses newest ~/Downloads/voicemint*.zip.
    "update_url": "",
}


def _connect(db_path=None):
    path = db_path or DB_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS history(
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at REAL NOT NULL,
               text TEXT NOT NULL,
               language TEXT DEFAULT 'auto',
               model TEXT DEFAULT 'base',
               backend TEXT DEFAULT '',
               audio_path TEXT DEFAULT '',
               duration REAL DEFAULT 0)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS settings(
               key TEXT PRIMARY KEY, value TEXT NOT NULL)"""
    )
    conn.commit()
    return conn


def add_entry(text, language="auto", model="base", backend="",
              audio_path="", duration=0, db_path=None):
    conn = _connect(db_path)
    cur = conn.execute(
        "INSERT INTO history(created_at,text,language,model,backend,audio_path,duration)"
        " VALUES(?,?,?,?,?,?,?)",
        (time.time(), text, language, model, backend, audio_path, duration),
    )
    conn.commit()
    entry_id = cur.lastrowid
    conn.close()
    return entry_id


def list_history(limit=50, db_path=None):
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT * FROM history ORDER BY id DESC LIMIT ?", (int(limit),)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def search_history(word, limit=50, db_path=None):
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT * FROM history WHERE text LIKE ? ORDER BY id DESC LIMIT ?",
        ("%" + word + "%", int(limit)),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_entry(entry_id, db_path=None):
    conn = _connect(db_path)
    row = conn.execute("SELECT audio_path FROM history WHERE id=?",
                       (entry_id,)).fetchone()
    conn.execute("DELETE FROM history WHERE id=?", (entry_id,))
    conn.commit()
    conn.close()
    if row and row["audio_path"] and os.path.isfile(row["audio_path"]):
        try:
            os.remove(row["audio_path"])
        except OSError:
            pass
    return True


def clear_history(db_path=None):
    conn = _connect(db_path)
    conn.execute("DELETE FROM history")
    conn.commit()
    conn.close()
    return True


def _turbo_ready(db_path):
    """True when TinyASR library + packs are present (migration gate).
    Never raises; unknown = not ready, Whisper stays."""
    try:
        import tinyasr_engine as ta
        data_dir = os.path.dirname(os.path.abspath(db_path or DB_PATH))
        return ta.is_ready(data_dir)
    except Exception:
        return False


def get_settings(db_path=None, turbo_ready=None):
    conn = _connect(db_path)
    rows = conn.execute("SELECT key,value FROM settings").fetchall()
    stored = {r["key"]: r["value"] for r in rows}
    out = dict(DEFAULTS)
    out.update(stored)
    # One-time migration (pre-quality installs): tiny was the old
    # setup default and gave wrong transcripts, so a stored tiny
    # with no quality choice yet moves to balanced/base. Once a
    # quality exists (including explicit fast=tiny) it is respected
    # forever — this runs only while "quality" is absent.
    if "quality" not in stored:
        migrated = {"quality": "balanced"}
        if stored.get("model") == "tiny":
            migrated["model"] = "base"
            out["model"] = "base"
        out["quality"] = "balanced"
        for key, value in migrated.items():
            conn.execute(
                "INSERT INTO settings(key,value) VALUES(?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value))
        conn.commit()
    # One-time Turbo-default migration (2027-01-01 A/B verdict):
    # existing installs on Whisper ("auto"/unset) switch to Turbo
    # ONLY when its library+packs are already present; otherwise
    # they stay on Whisper (the --backends/GUI hint says to run
    # --setup-tinyasr) and this retries on a later launch, so
    # running setup later still flips them. The flag is written
    # once the switch happens — or immediately when an explicit
    # non-auto backend is stored — and the GUI Engine picker sets
    # it too, so a later manual Whisper choice NEVER flips back.
    if "turbo_default_migrated" not in stored:
        backend = stored.get("backend")
        ready = (_turbo_ready(db_path) if turbo_ready is None
                 else bool(turbo_ready))
        if backend not in (None, "auto"):
            set_setting("turbo_default_migrated", "1", db_path=db_path)
        elif ready:
            set_setting("backend", "tinyasr", db_path=db_path)
            set_setting("turbo_default_migrated", "1", db_path=db_path)
            out["backend"] = "tinyasr"
        elif backend == "auto":
            out["backend"] = "auto"  # packs missing: stay Whisper
        # backend unset + not ready: DEFAULTS says tinyasr, runtime
        # falls back to Whisper with a setup hint until packs land.
    conn.close()
    return out


def set_setting(key, value, db_path=None):
    conn = _connect(db_path)
    conn.execute(
        "INSERT INTO settings(key,value) VALUES(?,?)"
        " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )
    conn.commit()
    conn.close()
    return True
