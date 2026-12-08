# Figure 1 render-profile disposition review, 6 December 2026

**Recommend disposal of these five temporary Edge profiles if the author approves their exact paths.** They occupy 63,292,818 logical bytes (60.36 MiB) across 1,203 files. The Figure 1 project keeps its artwork, inputs, render script and verification receipt outside these profiles. A fresh browser reproduced the saved renders. This review left the five directories in place.

All paths below are direct children of `C:\Users\joaquim\AppData\Local\Temp`. Their path lists, sizes and last-write timestamps matched the [dated filesystem census](<F:/Analysis + Paper/Maintenance/repository-history/2026-12-06-cross-drive-catalogue/catalogue.sqlite>). Each fingerprint hashes files sorted by case-sensitive relative POSIX path. For each file, append the UTF-8 encoding of its path, NUL, decimal byte count, NUL, lowercase hexadecimal file SHA-256 and LF to one SHA-256 stream.

| Exact directory | Files | Logical bytes | Session evidence and proposed disposition | Tree SHA-256 |
|---|---:|---:|---|---|
| `cc-f1-render-EwXR43` | 234 | 12,337,920 | Render-profile structure and producer prefix. No saved tab file. Dispose on approval. | `912a17777b302e724d3c22f3ae90a89279977d2a5094be605d9527be515df988` |
| `cc-f1-render-ViI4rQ` | 234 | 12,337,920 | Same file count and size as EwXR43, different fingerprint. No saved tab file. Dispose on approval. | `22a8143d280ceb1c1f43fba50cd6fa50da3f85c1d44907b6724b35fa9b332eec` |
| `cc-f1-render-oAp0kZ` | 235 | 12,346,098 | Render-profile structure and producer prefix. No saved tab file. Dispose on approval. | `c5450416d5e7ca3e7dd3b177fd9f055ea18fe36ff662c9f36aeaaf66cca05e81` |
| `cc-f1-render-Rj7Vx8` | 261 | 13,919,413 | Saved tab refers to the verified Figure 1 review HTML. Dispose on approval. | `f65dc00525493b447f74524b63888598eaf5be0b4528aa28df1442d5b9e7e94d` |
| `cc-f1-render-i3ibUD` | 239 | 12,351,467 | Saved tab refers to the same verified review HTML. Dispose on approval. | `83a4779dd76d5356270deeb911560d9cc864fc632fc54f31c2ea1835b397ff78` |

## Closure and contents

At 11:54 UTC, all 22 Edge, WebView and other matching browser processes exposed readable command lines. None referenced any of these five names. Windows Restart Manager returned zero affected processes for each full file list. Exclusive read probes succeeded on every file and directory. Every file had one filesystem link, and the trees contained zero reparse points. All five profiles recorded a crashed exit and retained SQLite journals. Their last writes occurred on 4 December between 19:32 and 19:41 UTC. These observations establish inactivity at inspection. Repeat the path, fingerprint and live-use checks immediately before any authorized disposal.

The only standalone image found in each profile was the same 256 × 256 Edge profile picture. There were no standalone figure SVGs, HTML pages, PDFs, tables or note documents. The committed browser history, visit and download tables each had zero rows. No bookmarks file or IndexedDB payload was present. The local and session storage LevelDB logs contained one setup version key each. Two profiles retained a tab reference to the same Figure 1 review. The evidence supports disposing of transient session, cache and journal state. It cannot establish the contents of every transient cache entry or recover the exact state of a discarded browser profile.

## Recreation and retained evidence

The [render-check script](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/figure1_render_check.cjs>) creates a fresh `cc-f1-render-` profile per invocation and writes its three figure PNGs and five-view geometry receipt into the F: review bundle. The saved tab references point to its [review page](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/index.html>), SHA-256 `a9c11123fc4b60ad7b9df649fef5410946ce288cdd740499de7767ccd152979b`. For the other three profiles, the producer prefix, file structure and close timing supply the attribution.

All 28 hashes in the [saved selection manifest](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/review-selection.json>) matched their files. In an isolated Edge session, the five selected image sources and bounding rectangles matched the [original receipt](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/browser-checks.json>). In-memory captures also matched all three saved PNGs byte for byte. The original profiles did not participate in this verification. Keep the F: review bundle. If exact browser-session recovery is required, retain the corresponding profile.
