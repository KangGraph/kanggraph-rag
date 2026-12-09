# Provider costs and manual checks — 9 December 2026

Before opening the PR, main `4c9815d` (native Cloudflare embeddings, #11) was merged into
the evaluation branch. `uv sync --locked`, **272 tests**, Ruff lint/format and `git diff --check`
pass on the combined tree. The paid smoke below predates that merge and uses Docling/BGE;
it does not verify the new Cloudflare Configuration B worker.

Current implementation records requested/returned models and raw provider costs for both answer
generation and extraction. USD conversion is opt-in and distinguishes assumed from verified
currency. Missing charges stay unknown; valid charges survive malformed token metadata and
invalid extraction output. Existing logs remain readable.

`uv sync`, **253 tests**, Ruff lint and formatting pass. New mock coverage checks invalid charges,
zero charges, all currency policies, actual vs requested models, failed extractions retaining
charges, and isolation from unrelated embedding providers.

Real Kiyara extraction checks passed **8/8** predefined cases, with all eight provider costs and
actual model IDs recorded. A real two-question dataset smoke also completed with no execution
failures: accuracy/F1 0, recall@5 0.75, and reported cost 0.00004 USD assumed. Both incorrect
answers were extracted faithfully. Resume preserved the two results and four charged calls.
See [manual check details](kiyara-checks.md) for run IDs, amounts,
reproduction and the limits of this small calibration. The sections below are historical;
their pending-status statements do not override the latest manual check results.

# Extraction fixes — 9 December 2026

- Malformed provider usage now produces an extraction failure with an unknown-cost call
  record. Reports retain known generation costs and mark total cost incomplete; regenerating
  a report or resuming the run does not lose or double-count the failed call.
- The run fingerprint and comparison hash include effective extractor settings: resolved
  endpoint digest, requested model, generation parameters and prompt hash. Endpoint changes
  block resume before further model calls. Raw endpoint values and API keys are not persisted
  in extractor metadata; rotating a key at the same endpoint still allows resume.
- `uv sync`, all **215 tests**, Ruff lint and Ruff formatting pass. Regression coverage uses
  HTTP mocks, including invalid token totals/types, malformed nested usage, changed endpoint
  hosts/paths, API-key rotation, report regeneration and interrupted runs.
- Real-model smoke and extractor calibration remain pending. Main `97c8753` was subsequently merged into this feature branch. The combined suite
  passes **237 tests**, Ruff lint and formatting. The lockfile was regenerated from the
  merged dependencies without changing main's locked package versions.

# Package layout update

Evaluator code now lives in `src/kanggraph_rag/eval/`, and tests in `tests/eval/`.
Top-level `eval/` retains experiment files. The separate workspace package and Docker
workspace-manifest copy have been removed. Production still includes package source, but
omits evaluation-only dependencies with `--no-dev`. The `kg-eval` command is unchanged.
The verification history below records earlier layouts; current factory imports use
`kanggraph_rag.eval.*`. Existing manifests retain their historical hash and loader metadata.

Layout verification: 203 tests pass, Ruff lint/format pass, and the wheel contains the
extraction prompt. The CLI prepare/run/resume/report checks pass in the new layout;
the existing 200-question manifest hash is unchanged, and the fixture still has eight
unique results after resume. No paid model calls were made.

# Verifikasi evaluator setelah migrasi

Pembaruan 8 Desember 2026: kode berada di `kanggraph-rag/eval/`, branch
`feature/evaluation-harness`, berbasis RAG main `dfc1060`. Paket `kanggraph_rag.eval` dan snapshot
200 pertanyaan dipertahankan. Root `uv.lock` dipakai bersama; dependencies runtime worker
dipertahankan, dan evaluator tidak dipasang pada `--no-dev`.

Adapter Python menjalankan `index_pdf`/`ask`, memakai satu klien penjawab, memisahkan
retrieved pages dari citations, dan menulis event pipeline ke journal evaluator yang sama.
Run menerima strategi/factory Retriever, mencatat comparison hash, serta memulihkan index
saat resume. Tidak ada panggilan model berbayar dalam verifikasi migrasi.

Pemeriksaan terbaru:

- `uv sync`: berhasil, Python 3.12.5. Tidak ada perubahan versi dependency yang sudah
  dikunci di main; hanya paket evaluator dan `pypdf` ditambahkan.
- `uv run pytest -q`: **203 passed** (102 tes pipeline yang sudah ada dan 101 tes evaluator).
- `uv run ruff check .` dan `uv run ruff format --check .`: lolos.
- `uv sync --locked --no-dev --dry-run`: evaluator, pypdf dan dependency development tidak
  masuk install produksi. Docker manifest workspace diperbarui; image Docker belum dibangun.
- `prepare` di lokasi baru memverifikasi kembali 100 PDF dan mempertahankan hash manifest
  `6626bcbd9af2dd1937b82dc045bb90e8c3ba9ac7d4ba5f68b803d256557d4398`.
- CLI `migrated-offline`, resume, dan regenerasi laporan berhasil: tetap delapan pertanyaan
  unik, accuracy fixture 0,75 dan F1 fixture 0,76923; bukan kualitas model nyata.
- Tes adapter menjalankan fungsi pipeline asli dengan converter/embedder/LLM fake. Mencakup
  satu klien, retrieved-vs-cited pages, usage/cache/resume, cache hilang, strategi berbeda
  tanpa fallback, anggaran konteks, fingerprint config, serta biaya tidak diketahui.

Real-model smoke, kalibrasi extractor murah, audit Hub 1.091 baris dan full run B/C masih
belum dilakukan. Angka fixture bukan hasil kualitas KangGraph. Batas API HTTP bukan
blocker untuk adapter Python; lihat [handoff terbaru](metrics-handoff.md).

## Catatan historis sebelum migrasi (lokasi/status di bawah sudah digantikan)

# Verifikasi fondasi evaluator

Pembaruan kompatibilitas API: backend main `5f11e9c` menghapus polling status dan endpoint pertanyaan dokumen. Adapter kini memakai upload -> create chat -> stream question, dengan indexing di dalam request pertanyaan. **91 tests passed** dan Ruff lolos; mencakup stream terfragmentasi, error/abort, akhir stream tidak lengkap, sitasi salah, timeout dan batas ukuran. Verifikasi tetap HTTP mock; belum ada run RAG nyata. Catatan polling/idempotency/retention di bagian historis berikut telah digantikan alur ini. Keterbatasan metrik dan usulan kontrak untuk tim ada di [metrics-handoff.md](metrics-handoff.md).

Pembaruan 7 Desember 2026: branch `feature/evaluation-backend-integration` telah menggabungkan backend main `d05f03f`. Adapter backend dan perintah `backend-smoke` tersedia untuk autentikasi sesi, upload PDF dengan persetujuan, polling indexing dan satu pertanyaan. Semua **78 pengujian** serta pemeriksaan Ruff lolos, termasuk 11 kasus integrasi dengan HTTP mock. Belum ada panggilan ke backend/RAG nyata. Output integrasi berisi jawaban, sitasi dan durasi; skor, recall retrieval dan biaya tetap null. Run ini belum memenuhi acceptance criterion smoke pipeline nyata. Catatan di bawah mendokumentasikan verifikasi fondasi sebelumnya.

Tanggal: 1 Desember 2026 (Asia/Jakarta). Branch lokal: `feature/evaluation-framework`.

Lokasi implementasi: `tools/evaluation` di repository `kanggraph-be`. Folder ini adalah paket Python dalam repository backend, bukan repository Git tersendiri. Dataset dan log run yang sudah dibuat dipertahankan saat pemindahan.

Verifikasi setelah pemindahan: environment Python dibuat ulang; 67 pengujian lolos, termasuk kasus nama PDF panjang pada Windows. Pemeriksaan ulang 100 PDF mempertahankan hash manifest di bawah. Run `relocated-smoke` beserta resume menghasilkan delapan pertanyaan unik tanpa kegagalan operasional; laporan run lama `offline-final` juga berhasil dibuat ulang. Dukungan path Windows mengubah fingerprint kode, sehingga run baru dipakai untuk verifikasi eksekusi setelah pemindahan.

Persiapan dataset nyata dan evaluator offline sudah diverifikasi. Integrasi serta smoke test pipeline PDF nyata tetap menunggu **Kerangka Pipeline sederhana PDF -> jawaban bersitasi halaman**. Angka dari fixture bukan hasil kualitas KangGraph.

## Dataset nyata

- Sumber: MMLongBench-Doc resmi, commit `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384`.
- Populasi metadata: 1.082 pertanyaan, 135 PDF.
- Subset: **200 pertanyaan, 100 PDF**, seed 42; pemeriksaan proporsionalitas lolos.
- Seluruh 100 PDF terpilih tersedia lokal, diperiksa terhadap Git blob ID, diberi SHA-256, dan dihitung halamannya. Ini tidak berarti semua anotasi seluruh populasi sudah diperiksa secara manual.
- Manifest lengkap yang disimpan di Git: [snapshot](../snapshots/mmlongbench-doc-200/manifest.json). Di dalamnya ada daftar pertanyaan, referensi dokumen, kunci jawaban, bukti, checksum, revisi, konfigurasi pemilihan, distribusi, dan masalah anotasi.
- PDF dan hasil run tetap berada di `data/` dan `runs/`, tidak dimasukkan ke Git.

| Cakupan halaman | Pertanyaan |
| --- | ---: |
| Satu halaman | 90 |
| Lintas halaman | 66 |
| Tidak memiliki label halaman valid | 3 |
| Tidak bisa dijawab | 41 |

| Jenis bukti | Pertanyaan |
| --- | ---: |
| Teks | 56 |
| Tabel | 40 |
| Chart | 33 |
| Gambar | 56 |
| Layout | 22 |
| Tidak diketahui | 43 |

Jenis bukti bersifat multilabel, sehingga jumlahnya tidak dijumlahkan menjadi ukuran subset. Ketiga pertanyaan berjawaban tanpa label halaman valid tetap dapat dinilai jawabannya, tetapi dikeluarkan dari denominator recall halaman.

Hash konten manifest:

```text
6626bcbd9af2dd1937b82dc045bb90e8c3ba9ac7d4ba5f68b803d256557d4398
```

Pemilihan diulang melalui proses Python terpisah dengan `PYTHONHASHSEED=17` dan direktori manifest baru. Hash identik dengan hasil pertama. Hash ini dihitung dari konten kanonis manifest tanpa field `manifest_hash`, bukan dari byte file JSON yang sudah diformat.

Untuk mereproduksi di checkout baru, jalankan perintah `prepare` pada README. Loader akan mengunduh sumber yang dikunci dan menghasilkan manifest di `data/manifests/mmlongbench-doc-200/`. Bandingkan field `manifest_hash` dengan snapshot di atas. Snapshot merupakan catatan eksperimen, bukan pengganti unduhan PDF.

## Pemeriksaan implementasi

- `ruff check .`: lolos.
- `ruff format --check src tests examples`: lolos.
- `pytest -q`: **67 passed**, Python 3.13.3.
- Kasus scorer mencakup 25 hasil acuan dari implementasi upstream yang dikunci, serta penanganan input tidak valid dan denominator F1.
- Loader tambahan dengan format berbeda dan adapter pipeline kedua dijalankan melalui CLI yang sama tanpa perubahan runner/metrik.
- Pengujian mencakup kebocoran label melalui kontrak request, proporsi subset, halaman invalid, checksum, deduplikasi halaman, retry, usage saat gagal, tracker terkunci, pemulihan log terpotong, dan resume setelah interupsi.
- Transport extractor LLM diverifikasi dengan HTTP mock; tidak ada panggilan API model berbayar.

Perintah smoke yang dijalankan:

```powershell
.\.venv\Scripts\python -m kanggraph_rag.eval run --config configs/offline-smoke.yaml --run-id offline-final
.\.venv\Scripts\python -m kanggraph_rag.eval run --config configs/offline-smoke.yaml --resume offline-final
.\.venv\Scripts\python -m kanggraph_rag.eval report --run runs/offline-final
```

Ketiganya berhasil. Hasil tetap **8 pertanyaan unik, 0 kegagalan operasional** setelah resume. Respons sintetis sengaja mencakup jawaban salah dan retrieval tidak lengkap. Laporan memuat accuracy/F1, recall@1/3/5/10, latensi dan breakdown; biaya ditandai `synthetic` dengan total `null`.

## Batas penyelesaian

Pekerjaan yang bisa dilakukan sebelum pipeline tersedia sudah disiapkan. Acceptance criterion verifikasi beberapa pertanyaan dengan pipeline nyata belum terpenuhi. Berikutnya: sambungkan adapter PDF, periksa sitasi dan ranking halaman, lengkapi usage, pilih serta kalibrasi extractor murah, aktifkan batas anggaran live, lalu jalankan smoke kecil. Full run konfigurasi B dan C tetap di tiket final masing-masing.
