# Publishing MintSuite to GitHub — exact steps

Prereqs (done by Harsh, once): public repo **MintSuite** created under
**HarshPawar-7** (empty, no README/licence initialised), and a
fine-grained token scoped to **only that repo** with
**Contents: Read and write**, stored in Muse's secure vault.
Never paste the token in chat, code, or this file.

## 1. Push the repo (first time)

Run inside this `mintsuite-github/` folder. The token is read from the
vault/environment by whoever runs this — it is never typed here.

```bash
git init -b main                 # start the repo on branch main
git add -A                       # stage everything (gitignore guards data/secrets)
git status                       # eyeball: no venv/packs/recordings/settings
git commit -m "MintSuite: VoiceMint v1.1.0 (Turbo default, live pill words, --update)"  # first commit
git remote add origin https://github.com/HarshPawar-7/MintSuite.git  # point at Harsh's repo
git push -u origin main          # publish (auth via vault token / credential helper)
```

## 2. Create release v1.1.0

On github.com → HarshPawar-7/MintSuite → **Releases → Draft a new
release**:

- Tag: `v1.1.0` (create new tag on publish, target `main`)
- Title: `VoiceMint v1.1.0 — Turbo default + live pill words`
- Attach binary: `releases/voicemint-1.1.0.zip` from this pack
  (the asset name must stay exactly `voicemint-1.1.0.zip` — the
  manifest URL in `releases/version.json` points at it)
- Notes: Turbo (TinyASR) default with Whisper fallback, live words in
  the pill, Fix-words list, one-command `voicemint --update`.
- Publish release.

Or with GitHub CLI, if authenticated:

```bash
gh release create v1.1.0 releases/voicemint-1.1.0.zip --title "VoiceMint v1.1.0 — Turbo default + live pill words" --notes "Turbo (TinyASR) default, Whisper fallback, live pill words, Fix-words, voicemint --update."  # create release + upload zip
```

## 3. Verify the two public URLs

```bash
curl -sI https://github.com/HarshPawar-7/MintSuite/releases/download/v1.1.0/voicemint-1.1.0.zip | head -1  # expect HTTP 200/302
curl -s https://raw.githubusercontent.com/HarshPawar-7/MintSuite/main/releases/version.json  # expect version/url/sha256 JSON
```

## 4. Turn on fetch updates on Harsh's Mint (once)

Set `update_url` in VoiceMint settings (full window / settings file)
to the raw manifest URL:

```
https://raw.githubusercontent.com/HarshPawar-7/MintSuite/main/releases/version.json
```

Then every future release is: bump `voicemint/VERSION`, rebuild zip,
update `releases/version.json` (version + url + sha256), push, create
the GitHub release with the zip attached — and on the Mint just:

```bash
voicemint --update               # fetch manifest, verify sha256, install, rollback-safe
voicemint --version              # confirm the new version
```

Note: `--update` only installs when the manifest version is **newer**
than the installed one, so v1.1.0 machines correctly report
"Already on the latest version" until v1.1.1+ ships.
