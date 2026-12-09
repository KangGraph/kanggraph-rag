# Handoff: evaluasi Python dan batas API aplikasi

Diperbarui 9 Desember 2026. Acuan kontrak HTTP: `kanggraph-rag` main `dfc1060` dan backend main
`5f11e9c`. KAN-6 masih menjadi fondasi API Python, tetapi kontrak HTTP sudah berubah
melalui PR #2-#4. Evaluator sekarang berada di `kanggraph-rag/src/kanggraph_rag/eval/`.

## Jalur yang dipakai evaluator

`RagPipeline` memanggil `index_pdf` lalu `ask` secara langsung. `AskResult` menyediakan
`retrieved_pages`, `cited_pages`, chunk/rank/score dan model respons. Tracker menyediakan
usage dan durasi tahap. Semua event masuk ke satu journal evaluator; biaya yang tidak
diketahui tetap null. Tidak perlu perubahan backend untuk memakai jalur ini.

| Kebutuhan | Python evaluator | HTTP aplikasi saat ini |
| --- | --- | --- |
| Jawaban dan sitasi | Tersedia | Tersedia |
| Recall halaman | Dari retrieved pages, sesudah batas konteks | Tidak tersedia; hanya sitasi |
| Accuracy/F1 | Runner + extractor murah + aturan resmi | Backend smoke tidak melakukan scoring |
| Biaya | `usage.cost` dengan kebijakan mata uang eksplisit, atau tarif; sebagian bisa unknown | Usage/cost tidak diekspos |
| Latensi | Tahap dan total evaluator | Upload dan gabungan indexing/answer request |
| Dokumen panjang | Tidak memakai batas HTTP 5 MiB/10 halaman | Terkena batas tersebut |

`strategy` dicatat di setiap header run dan laporan. Vector memakai Retriever bawaan;
KG/hybrid harus memasok implementasi Retriever yang sama lewat factory. Belum ada
implementasi KG/hybrid baru di migrasi ini. Subset, model penjawab, prompt dan batas konteks
harus sama; `comparison_hash` membantu mengeceknya. Caption model masih null karena
baseline belum mengimplementasikan captioning gambar.

**Definisi k di harness:** k halaman unik pertama menurut urutan rank chunk yang masuk
konteks. `retrieval.top_k` tetap jumlah chunk. Lima chunk bisa menghasilkan empat halaman;
recall@5 memakai empat halaman itu tanpa menambah retrieval. Jika tim memilih kebijakan
ambil chunk sampai k halaman, jadikan konfigurasi/protokol baru dan jalankan ulang semua
strategi secara konsisten.

## Yang masih perlu ditindaklanjuti

- Kiyara/DeepSeek lolos delapan kasus kalibrasi awal; perlu sampel lebih luas sebelum klaim
  kesetaraan dengan extractor paper. Hasil dan cakupan smoke nyata ada di
  [catatan verifikasi](kiyara-checks.md); pengujian otomatis tetap memakai fake/mocked provider.
- Konfirmasi mata uang `usage.cost`: run Kiyara memakai asumsi USD yang dicatat eksplisit.
  Model yang diminta dan model respons disimpan terpisah. Biaya LlamaParse yang tidak dilaporkan tetap
  unknown; biaya historis pembuatan cache dan CPU lokal tidak masuk biaya run.
- Audit sumber Hugging Face sebagai revisi terpisah bila akan dipakai. Snapshot saat ini
  tetap GitHub 1.082 baris, bukan Hub 1.091; defect `mi_phone.pdf` di Hub tidak boleh dianggap
  otomatis berlaku pada sumber lain. Jangan ubah subset B/C diam-diam.
- Run penuh vector/KG (dan hybrid opsional) tetap di tiket run final.

## Bila evaluasi melalui HTTP juga diperlukan

Ini pekerjaan opsional terpisah, bukan blocker evaluator Python. Worker dan backend perlu
menyepakati metadata terautentikasi: `request_id`, fingerprint konfigurasi/index,
`retrieved_pages` berurutan, `index_cache_hit`, usage per call dengan model aktual,
status biaya, dan durasi tahap. Bisa melalui satu event sebelum `finish` atau endpoint
hasil; format tersebut masih usulan dan belum didukung adapter.

Jangan mengganti ranking retrieval dengan sitasi, menganggap model chat sebagai model
worker, atau mengisi usage yang hilang dengan nol. Field baru harus diteruskan melewati
schema worker, service backend, dan serialisasi stream. Uji retrieval tiga halaman dengan
sitasi satu halaman, cache hit, dan kegagalan setelah call berbayar.

## Pesan untuk tim

> Evaluator dipindah ke kanggraph-rag/src/kanggraph_rag/eval dan memakai index_pdf/ask langsung. Retrieved
> pages dan usage bisa dibaca dari API Python/tracker, jadi perubahan telemetry backend
> bukan blocker jalur evaluasi ini. HTTP chat tetap belum mengekspos ranking dan usage;
> itu baru perlu dikerjakan jika kita ingin evaluasi end-to-end melalui aplikasi. Kita
> masih perlu kalibrasi extractor murah dan smoke model nyata. Recall k di harness
> menghitung halaman unik dari chunk yang masuk konteks; top_k pipeline tetap chunk.
