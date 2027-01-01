"""VoiceMint self-updater — one command, no unzip/install dance.

    voicemint --update                      newest ~/Downloads/voicemint*.zip
                                            (or fetch, if update_url set)
    voicemint --update ~/path/voicemint.zip local zip
    voicemint --update https://.../voicemint.zip [--sha256 HEX]

How it works: verify the zip really is a VoiceMint release, stage
the new app beside the old one, self-check it (imports +
--backends), back up the current app, atomically swap directories,
roll back on any failure, restart the pill daemon if it was
running. Only the app code directory is swapped — settings,
history, Whisper venv/model, Turbo packs and recordings in
~/.local/share/voicemint/ are never touched.

Fetch updates (future hosting): set `update_url` in settings to an
https URL serving version.json:
    {"version": "1.2.0",
     "url": "https://.../voicemint-1.2.0.zip",
     "sha256": "<hex sha256 of the zip>"}
Then plain `voicemint --update` fetches it, compares versions,
downloads, verifies sha256, and updates. Default is empty (no
hosting invented); local-zip update works today.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

__version__ = "1.1.0"

APP_FILES = ["main.py", "audio.py", "store.py", "transcribe.py",
             "dictation.py", "worker.py", "tinyasr_engine.py",
             "updater.py"]
REQUIRED_FILES = ["main.py", "audio.py", "store.py",
                  "transcribe.py", "dictation.py"]
KEEP_BACKUPS = 2


class UpdateError(RuntimeError):
    pass


def data_dir():
    return (os.environ.get("VOICEMINT_DATA_DIR")
            or os.path.join(os.path.expanduser("~"), ".local",
                            "share", "voicemint"))


def app_dir():
    return (os.environ.get("VOICEMINT_APP_DIR")
            or os.path.join(data_dir(), "app"))


def read_version(folder=None):
    """VERSION file in folder (or beside this module / its parent),
    falling back to __version__."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if folder:
        candidates.append(os.path.join(folder, "VERSION"))
    candidates += [os.path.join(here, "VERSION"),
                   os.path.join(here, "..", "VERSION")]
    for path in candidates:
        try:
            with open(path, encoding="utf-8") as fh:
                value = fh.read().strip()
            if value:
                return value
        except OSError:
            continue
    return __version__


def version_tuple(value):
    parts = []
    for piece in str(value or "0").split("."):
        digits = "".join(c for c in piece if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts) or (0,)


def find_newest_zip(downloads=None):
    folder = downloads or os.path.join(os.path.expanduser("~"),
                                       "Downloads")
    try:
        names = [n for n in os.listdir(folder)
                 if n.startswith("voicemint") and n.endswith(".zip")]
    except OSError:
        names = []
    if not names:
        return None
    return max((os.path.join(folder, n) for n in names),
               key=os.path.getmtime)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 256), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_url(url):
    if url.startswith("https://"):
        return
    if url.startswith(("http://127.0.0.1", "http://localhost")):
        return  # local test server only
    raise UpdateError("Update URL must be https:// (got %s)" % url)


def download(url, dest, opener=None):
    _check_url(url)
    if opener is not None:
        opener(url, dest)
        return dest
    req = urllib.request.Request(url,
                                 headers={"User-Agent": "VoiceMint"})
    with urllib.request.urlopen(req, timeout=120) as resp, \
            open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh, 1024 * 256)
    return dest


def fetch_manifest(update_url, opener=None):
    """GET version.json -> {version, url, sha256} (validated)."""
    _check_url(update_url)
    if opener is not None:
        raw = opener(update_url)
    else:
        req = urllib.request.Request(
            update_url, headers={"User-Agent": "VoiceMint"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
    try:
        manifest = json.loads(raw.decode("utf-8")
                              if isinstance(raw, bytes) else raw)
    except Exception as exc:
        raise UpdateError("Update manifest is not valid JSON: %s"
                          % exc)
    for key in ("version", "url"):
        if not manifest.get(key):
            raise UpdateError(
                "Update manifest missing '%s' (need version, url, "
                "sha256)" % key)
    _check_url(manifest["url"])
    return manifest


def stage_zip(zip_path, staging):
    """Verify + extract a release zip into staging app layout.
    Returns the new version string. Raises UpdateError on a zip
    that is not a VoiceMint release; nothing outside staging is
    touched."""
    if not os.path.isfile(zip_path):
        raise UpdateError("Update zip not found: %s" % zip_path)
    try:
        archive = zipfile.ZipFile(zip_path)
    except Exception as exc:
        raise UpdateError("Not a readable zip (%s): %s"
                          % (zip_path, exc))
    names = archive.namelist()
    # Locate src/main.py (voicemint/src/main.py or src/main.py).
    prefix = None
    for name in names:
        if name.endswith("src/main.py"):
            prefix = name[:-len("src/main.py")]
            break
    if prefix is None:
        raise UpdateError(
            "%s is not a VoiceMint release zip (no src/main.py "
            "inside). Nothing changed." % os.path.basename(zip_path))
    os.makedirs(staging, exist_ok=True)
    for filename in APP_FILES:
        member = prefix + "src/" + filename
        if member in names:
            with archive.open(member) as src, \
                    open(os.path.join(staging, filename), "wb") as dst:
                shutil.copyfileobj(src, dst)
    missing = [f for f in REQUIRED_FILES
               if not os.path.isfile(os.path.join(staging, f))]
    if missing:
        raise UpdateError(
            "Release zip is incomplete (missing %s). Nothing changed."
            % ", ".join(missing))
    lib_member = prefix + "native/libtinyasr.so"
    if lib_member in names:
        os.makedirs(os.path.join(staging, "native"), exist_ok=True)
        with archive.open(lib_member) as src, open(
                os.path.join(staging, "native", "libtinyasr.so"),
                "wb") as dst:
            shutil.copyfileobj(src, dst)
    version = __version__
    version_member = prefix + "VERSION"
    if version_member in names:
        version = archive.read(version_member).decode(
            "utf-8", "replace").strip() or version
    with open(os.path.join(staging, "VERSION"), "w",
              encoding="utf-8") as fh:
        fh.write(version + "\n")
    return version


def self_check(staging, data=None, runner=None):
    """Import the staged code + run its --backends. Raises
    UpdateError with the tail of the failure output."""
    runner = runner or subprocess.run
    env = dict(os.environ)
    if data:
        env["VOICEMINT_DATA_DIR"] = data
    checks = [
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r); "
         "import main, audio, store, transcribe, dictation, "
         "tinyasr_engine, updater; print('imports ok')" % staging],
        [sys.executable, os.path.join(staging, "main.py"),
         "--backends"],
    ]
    for argv in checks:
        try:
            proc = runner(argv, capture_output=True, text=True,
                          timeout=90, env=env)
        except Exception as exc:
            raise UpdateError("Self-check could not run (%s): %s"
                              % (argv[-1], exc))
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise UpdateError(
                "New version failed its self-check (%s). "
                "Keeping the current version.\n%s"
                % (" ".join(argv[1:])[:60], tail))


def _prune_backups(backups_dir):
    try:
        names = sorted(os.listdir(backups_dir), reverse=True)
    except OSError:
        return
    for name in names[KEEP_BACKUPS:]:
        shutil.rmtree(os.path.join(backups_dir, name),
                      ignore_errors=True)


def pill_running():
    try:
        import dictation
        return dictation.send_command("status", timeout=2) is not None
    except Exception:
        return False


def restart_pill(app, data, log=print):
    """Kill the old pill daemon (old code in memory) and spawn the
    new one. Best-effort: failure just means next Super+Shift+V
    spawns the new pill."""
    killed = False
    try:
        for pid in os.listdir("/proc"):
            if not pid.isdigit() or int(pid) == os.getpid():
                continue
            try:
                with open("/proc/%s/cmdline" % pid, "rb") as fh:
                    cmd = fh.read().decode("utf-8", "replace")
            except OSError:
                continue
            if "main.py" in cmd and "--pill" in cmd \
                    and "voicemint" in cmd:
                os.kill(int(pid), 15)  # SIGTERM
                killed = True
    except Exception:
        pass
    if killed:
        time.sleep(0.5)
    try:
        log_path = os.path.join(data, "pill.log")
        with open(log_path, "ab") as log_fh:
            subprocess.Popen(
                [sys.executable, os.path.join(app, "main.py"),
                 "--pill"],
                stdout=log_fh, stderr=log_fh,
                stdin=subprocess.DEVNULL, start_new_session=True)
        log("Pill daemon restarted with the new version.")
    except Exception as exc:
        log("Pill will pick up the new version on next "
            "Super+Shift+V (%s)." % exc)


def update_from_zip(zip_path, app=None, data=None, log=print,
                    check=True, restart=True, expected_sha256=None):
    """Verify, stage, self-check, back up, swap, roll back on
    failure. Returns {old_version, new_version, backup}."""
    app = app or app_dir()
    data = data or data_dir()
    if expected_sha256:
        actual = sha256_file(zip_path)
        if actual.lower() != expected_sha256.strip().lower():
            raise UpdateError(
                "sha256 mismatch — download is corrupt or tampered. "
                "Nothing changed.\n  expected %s\n  actual   %s"
                % (expected_sha256, actual))
        log("sha256 verified ✓")
    old_version = read_version(app)
    os.makedirs(data, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".app-new-", dir=data)
    backup = None
    try:
        new_version = stage_zip(zip_path, staging)
        log("Updating VoiceMint %s → %s ..." % (old_version,
                                                new_version))
        if check:
            self_check(staging, data=data)
            log("Self-check passed (imports + --backends) ✓")
        was_running = restart and pill_running()
        if os.path.isdir(app):
            backups_dir = os.path.join(data, "backups")
            os.makedirs(backups_dir, exist_ok=True)
            backup = os.path.join(
                backups_dir,
                "app-%s-v%s" % (time.strftime("%Y%m%d-%H%M%S"),
                                old_version))
            shutil.copytree(app, backup)
            _prune_backups(backups_dir)
        old_aside = None
        try:
            if os.path.isdir(app):
                old_aside = app + ".old-%d" % os.getpid()
                os.rename(app, old_aside)
            os.rename(staging, app)
            staging = None
        except OSError as exc:
            # Roll back: put the previous app dir back.
            if old_aside and os.path.isdir(old_aside) \
                    and not os.path.isdir(app):
                os.rename(old_aside, app)
                old_aside = None
            raise UpdateError(
                "Update swap failed, rolled back to %s: %s"
                % (old_version, exc))
        if old_aside:
            shutil.rmtree(old_aside, ignore_errors=True)
        if was_running:
            restart_pill(app, data, log=log)
        log("VoiceMint %s installed ✓ (settings/history/venv/packs "
            "untouched%s)"
            % (new_version,
               "; backup: %s" % backup if backup else ""))
        return {"old_version": old_version,
                "new_version": new_version, "backup": backup}
    finally:
        if staging and os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)


def run_update(target=None, sha256=None, settings=None, log=print,
               downloads=None, opener=None, manifest_opener=None):
    """CLI entry: resolve target (local zip / https zip / manifest
    fetch / newest Downloads zip) then update_from_zip."""
    settings = settings or {}
    tmp_zip = None
    try:
        if target and target.startswith(("https://", "http://")):
            fd, tmp_zip = tempfile.mkstemp(suffix=".zip",
                                           prefix="voicemint-")
            os.close(fd)
            log("Downloading %s ..." % target)
            download(target, tmp_zip, opener=opener)
            zip_path = tmp_zip
        elif target:
            zip_path = os.path.expanduser(target)
        elif settings.get("update_url"):
            manifest = fetch_manifest(settings["update_url"],
                                      opener=manifest_opener)
            current = read_version(app_dir())
            if version_tuple(manifest["version"]) \
                    <= version_tuple(current):
                log("Already on the latest version (%s)." % current)
                return {"old_version": current,
                        "new_version": current, "backup": None,
                        "up_to_date": True}
            log("New version %s available (current %s). Downloading..."
                % (manifest["version"], current))
            fd, tmp_zip = tempfile.mkstemp(suffix=".zip",
                                           prefix="voicemint-")
            os.close(fd)
            download(manifest["url"], tmp_zip, opener=opener)
            zip_path = tmp_zip
            sha256 = sha256 or manifest.get("sha256")
        else:
            zip_path = find_newest_zip(downloads)
            if not zip_path:
                raise UpdateError(
                    "No voicemint*.zip in ~/Downloads and no "
                    "update_url configured.\n"
                    "Download the new voicemint.zip, then run:  "
                    "voicemint --update\n"
                    "(or pass a path/URL: voicemint --update "
                    "<zip-or-https-url>)")
            log("Using newest download: %s" % zip_path)
        return update_from_zip(zip_path, log=log,
                               expected_sha256=sha256)
    finally:
        if tmp_zip and os.path.isfile(tmp_zip):
            os.remove(tmp_zip)
