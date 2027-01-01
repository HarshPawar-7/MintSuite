# Third-party native library

`libtinyasr.so` in this folder is built from TinyASR
(https://github.com/dkaraush/tinyasr), copyright its authors,
licensed under the Apache License 2.0 (full text:
https://www.apache.org/licenses/LICENSE-2.0).

- Pinned commit: 82df8aaa266baacd80f54f80459028dd24e55b31
  (library/model version 10)
- Build: `RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release
  --features c-api`, then linked shared with `glibc_shim.c` in this
  folder (keeps the library loadable on glibc >= 2.34, Mint 21+;
  AVX2/AVX512 kernels inside TinyASR are runtime-dispatched).
- Model packs are not redistributed here; VoiceMint downloads them
  from Hugging Face (TelegramMessenger/TinyASR) on explicit
  `voicemint --setup-tinyasr`.
