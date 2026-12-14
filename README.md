# 🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)

Aplikasi web **Retrieval-Augmented Generation (RAG)** berbasis **Streamlit** untuk membaca banyak dokumen sekaligus (`PDF`, `DOCX`, `CSV`, `TXT`) dengan **pembelajaran inkremental otomatis (*auto-learn*)**, daftar status file di sidebar, serta **perbandingan dua jendela jawaban (*side-by-side*)** antara:
- 🔹 **`google/flan-t5-base`** (Encoder-Decoder / Seq2Seq, ~250M parameter)
- 🔸 **`Qwen/Qwen2.5-1.5B-Instruct`** (Decoder-only CausalLM Instruct, ~1.5B parameter)

---

## 📁 Struktur Proyek

```text
transformer/
├── app/
│   ├── app.py                      # Aplikasi utama Streamlit (multi-file auto-learn, FAISS persisten, 2 jendela LLM)
│   └── Aplikasi AI yang bisa membaca buku dan menjawab pertanyaan.py
├── data/                           # Penyimpanan seluruh dokumen unggahan user (.pdf, .docx, .csv, .txt)
│   └── .knowledge_base/            # Indeks FAISS & learned_manifest.json persisten (di-ignore Git)
├── testing/
│   ├── test_30_questions.py           # Skrip evaluasi otomatis (20 soal lintas 5 dokumen + 10 di luar dokumen)
│   ├── hasil_testing_30_pertanyaan.txt # Log hasil uji & analisis lengkap 5 dokumen (1.447 chunks)
│   └── Paparan_RAG_Kelompok 1.pptx    # Slide presentasi paparan proyek (37 slide)
├── requirements.txt                # Daftar dependensi Python
├── run.bat                         # Skrip cepat Windows untuk menjalankan app\app.py
└── README.md
```

---

## 🔄 Alur Aplikasi Berjalan

### 1. Versi Singkat
1. **Auto-Save & Auto-Learn Inkremental:** File diunggah (`PDF/DOCX/CSV/TXT`) → otomatis disimpan ke `data/` → diekstrak & dipecah (*chunks*) → di-embed oleh **MiniLM** → digabungkan ke **FAISS Knowledge Base** (`add_documents`) dan dicatat di `learned_manifest.json`.
2. **Monitoring Status Sidebar:** Navbar sebelah kiri menampilkan seluruh file di `data/` beserta status `✅ Sudah di-learn` atau `⏳ Belum di-learn`.
3. **Retrieval & Filtering:** Pertanyaan dibersihkan → dicari `Top-K` potongan paling mirip dari seluruh gabungan dokumen → disaring dengan batas jarak **L2 Threshold**. Jika semua jarak melebihi batas, pertanyaan langsung ditolak.
4. **Dual Generation & Display:** Konteks yang lolos dikirim ke **`flan-t5-base`** dan **`Qwen2.5-1.5B-Instruct`**, lalu ditampilkan berdampingan dalam dua jendela beserta kutipan sumber dan skor jarak L2-nya.

```text
[Upload PDF/DOCX/CSV/TXT] ──▶ [Simpan ke data/] ──▶ [Cek SHA-256 Manifest]
                                                             │ (File baru / berubah)
                                                             ▼
[Pertanyaan User] ──▶ [Normalisasi] ──▶ [FAISS Search] ◀── [MiniLM + FAISS add_documents]
                                               │
                 ┌─────────────────────────────┴─────────────────────────────┐
                 ▼ (Semua L2 > Threshold)                                    ▼ (Ada L2 <= Threshold)
     [Tolak: Di luar konteks]                                   [Gabung Konteks + Prompt]
                                                                             │
                                                        ┌────────────────────┴────────────────────┐
                                                        ▼                                         ▼
                                              [google/flan-t5-base]                 [Qwen/Qwen2.5-1.5B-Instruct]
                                                        └────────────────────┬────────────────────┘
                                                                             ▼
                                                            [2 Jendela Jawaban + Kutipan Sumber]
```

### 2. Versi Lengkap (Langkah demi Langkah)

1. **Unggah, Simpan ke `data/`, & Auto-Learn (`learn_specific_files`)**
   - Pengguna mengunggah satu atau banyak file `.pdf`, `.docx`, `.csv`, atau `.txt` melalui sidebar Streamlit.
   - Setiap file langsung disimpan ke folder `data/` dan dicek hash SHA-256-nya terhadap `data/.knowledge_base/learned_manifest.json`.
   - Jika file belum pernah di-*learn* atau isinya berubah, sistem langsung mengekstrak teks (`PyPDFLoader`, `Docx2txtLoader`, `CSVLoader`, atau `TextLoader`) dan memecahnya dengan `RecursiveCharacterTextSplitter` (`chunk_size=900`, `chunk_overlap=150`).
2. **Knowledge Base Gabungan Persisten (`FAISS`)**
   - Setiap chunk dikonversi menjadi vektor oleh `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (mendukung Bahasa Indonesia dan Inggris).
   - File baru digabungkan ke indeks FAISS yang sudah ada via `vector_store.add_documents(chunks)` dan disimpan ke `data/.knowledge_base/`, sehingga pengetahuan dari banyak file terakumulasi dalam satu basis pengetahuan.
3. **Daftar File & Status di Sidebar**
   - Panel kiri menampilkan seluruh file di `data/` dengan indikator **`✅ Sudah di-learn (X chunks)`** atau **`⏳ Belum di-learn`**, lengkap dengan tombol **"Learn File yang Belum Diproses"** dan **"Reset & Learn Ulang Semua"**.
4. **Normalisasi Pertanyaan (`normalize_query`)**
   - Pertanyaan pengguna dibersihkan dari tanda kutip pembungkus (`"`, `'`, `“`, `”`) dan spasi berlebih agar hasil pencarian vektor konsisten.
5. **Pencarian Semantik & Filter L2 (`similarity_search_with_score`)**
   - FAISS mengambil `k = top_k` potongan teks paling dekat (default `3`) dari gabungan seluruh dokumen yang sudah di-*learn*.
   - Setiap potongan disaring dengan syarat `score <= distance_threshold` (default `28.0`). Jika tidak ada potongan yang lolos, sistem langsung menolak tanpa memanggil LLM.
6. **Generasi Jawaban Dua Model (`FlanT5LLM` & `QwenInstructLLM`)**
   - Potongan teks yang lolos digabung menjadi `{context}` dan dimasukkan ke `PromptTemplate` yang meminta jawaban dalam 2–3 kalimat lengkap hanya berdasarkan konteks.
   - **`FlanT5LLM`** menjalankan `google/flan-t5-base` (`max_length=1024`, `max_new_tokens=256`, `min_new_tokens=15`, `num_beams=4`, `repetition_penalty=1.3`, `no_repeat_ngram_size=3`).
   - **`QwenInstructLLM`** membungkus prompt ke format chat (`apply_chat_template`) dengan *system prompt* anti-halusinasi, menjalankan `Qwen/Qwen2.5-1.5B-Instruct` (`max_length=2048`, `max_new_tokens=256`, `do_sample=False`, `repetition_penalty=1.1`), dan memotong token prompt agar hanya jawaban barunya yang didekode.
7. **Tampilan Hasil (`render_dual_answers` & `render_sources`)**
   - Jawaban kedua model ditampilkan berdampingan dalam 2 kolom (`st.columns(2)`) beserta expander **"Lihat Sumber Referensi (Konteks Transformer)"** yang mencantumkan nama file sumber dan nilai **Jarak L2** masing-masing chunk.

---

## 🚀 Cara Menjalankan Program

### Prasyarat
- Python 3.10+ (disarankan memakai virtual environment `venv`)
- Koneksi internet pada **run pertama** untuk mengunduh bobot model dari HuggingFace (`MiniLM`, `google/flan-t5-base`, dan `Qwen/Qwen2.5-1.5B-Instruct` ~3 GB). Setelah terunduh, model otomatis tersimpan di cache lokal HuggingFace.

### Opsi 1: Menggunakan `run.bat` (Windows)
Jika `venv` sudah terpasang di dalam folder proyek, cukup klik dua kali atau jalankan:
```bat
run.bat
```

### Opsi 2: Menjalankan Manual Lewat Terminal
1. Buat dan aktifkan virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install semua dependensi:
   ```powershell
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```powershell
   streamlit run app\app.py
   ```
4. Buka browser ke alamat yang muncul (biasanya `http://localhost:8501`), unggah dokumen di sidebar kiri (otomatis tersimpan ke `data/` dan langsung di-*learn*), atau klik **"Learn File yang Belum Diproses"** untuk file yang sudah ada di `data/`.

### Menjalankan Skrip Pengujian Otomatis (Opsional)
Untuk mereproduksi pengujian 30 pertanyaan (20 terkait dokumen + 10 di luar dokumen):
```powershell
.\venv\Scripts\python.exe testing\test_30_questions.py
```
*(Skrip ini memuat Knowledge Base gabungan dari `data\.knowledge_base\` dan menyimpan log hasil beserta analisis lengkap ke `testing\hasil_testing_30_pertanyaan.txt`.)*

---

## 📏 Mengapa Menggunakan L2 Scores (Euclidean Distance)?

Pada `langchain_community.vectorstores.FAISS`, fungsi `similarity_search_with_score()` secara default mengembalikan **jarak Euclidean (L2)** antara vektor pertanyaan dan vektor potongan teks:
- **Semakin kecil nilai L2 (`0.0` = identik), semakin dekat/relevan makna teksnya.**
- **Semakin besar nilai L2, semakin jauh topik pertanyaan dari isi dokumen.**

### Fungsi L2 Score Threshold dalam Sistem Ini
1. **Guardrail Anti-Halusinasi:** Jika menerima potongan konteks yang tidak relevan, model LLM lokal berukuran kecil tetap berpotensi menghasilkan jawaban karangan. Melalui gerbang `score <= distance_threshold`, pertanyaan di luar topik dokumen dapat **ditolak sebelum diteruskan ke LLM**, sekaligus menghemat waktu komputasi.
2. **Transparansi Evaluasi:** Nilai L2 ditampilkan pada setiap kutipan di UI (`Jarak L2: 10.77`), sehingga pengguna maupun penguji dapat langsung menilai kedekatan semantik antara pertanyaan dan paragraf sumber.

### Temuan Kalibrasi L2 dari Uji 30 Pertanyaan (Fase 1: 1 PDF vs Fase 2: 5 PDF)
- **Fase 1 (`NIST.SP.800-82r3.pdf`, `1.087` chunks, `L2 Threshold=28.0`):**
  - `20/20` pertanyaan dalam dokumen berada di rentang L2 **`6.23` hingga `15.00`**; `8/10` pertanyaan luar dokumen ditolak (`28.31` sampai `38.39`), sedangkan `2/10` lolos tipis (`24.84` dan `27.32`).
- **Fase 2 (Knowledge Base 5 PDF gabungan, `1.447` chunks, `L2 Threshold=28.0`):**
  - `20/20` pertanyaan dalam dokumen lolos dengan jarak L2 Top-1 **`4.13` hingga `12.00`** (rata-rata **`8.89`**) dan berhasil menghimpun konteks **lintas-PDF** (`s10207-025-00990-9.pdf`, `NIST.SP.800-82r3.pdf`, `applsci-15-02316.pdf`, `Cyber Security ISA 99 / IEC 62443`).
  - `5/10` pertanyaan luar dokumen ditolak (`29.81` sampai `37.93`), sementara `5/10` lolos tipis di bawah `28.0` (`22.76` sampai `27.55`, misalnya kata `"Bitcoin"` menyentuh slide ransomware WannaCry pada jarak `22.76`).
- **Kesimpulan Kalibrasi:** Bertambahnya jumlah dokumen di indeks memperbesar peluang kemiripan parsial pada batas `28.0`. Karena terdapat **margin pemisah bersih `10.76` poin** antara jarak in-doc terjauh (`12.00`) dan out-doc terdekat (`22.76`), menyetel slider `L2 Threshold` ke kisaran **`18.0` sampai `21.0`** menghasilkan pemisahan **100%** (`20/20` lolos, `10/10` ditolak).

---

## 🧠 Analisis Penggunaan Model

### 1. Retriever: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Dipilih karena ringan, cepat di CPU, dan mendukung **multibahasa** (Inggris dan Indonesia).
- Pada uji coba 5 dokumen (`1.447` chunks), vektor MiniLM konsisten memetakan bagian dokumen yang tepat bagi seluruh `20/20` pertanyaan teknis sekaligus memadukan kutipan lintas PDF.

### 2. Generator: `google/flan-t5-base` vs `Qwen/Qwen2.5-1.5B-Instruct`

Rincian hasil tiap pertanyaan tersimpan pada `testing/hasil_testing_30_pertanyaan.txt`, dengan ringkasan perbandingan pada uji 5 dokumen sebagai berikut:

| Aspek Evaluasi | `google/flan-t5-base` (250M) | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B) |
| :--- | :--- | :--- |
| **Arsitektur** | Encoder-Decoder (Seq2Seq) | Decoder-only (CausalLM Instruct) |
| **Rata-rata Panjang Jawaban (In-Doc)** | `15,3` kata (ekstraktif pendek / sering terpotong) | `58,3` kata (**2 sampai 3 kalimat utuh** merangkum konteks) |
| **Sintesis Multi-Chunk & Lintas PDF** | Cenderung terpaku pada 1 frasa di chunk teratas | Mampu menggabungkan informasi dari beberapa kutipan & PDF |
| **Ketahanan Halusinasi (Saat Lolos L2)** | Rentan mengambil teks acak/halusinasi (mis. No. 21 & No. 24) | Menolak menjawab di luar konteks pada No. 24 dan No. 27 (meski tetap perlu ambang L2 ketat pada No. 25 dan No. 26) |
| **Kecepatan di CPU** | Cepat (beberapa detik per pertanyaan) | Lebih berat di CPU (`float32`); total uji 30 soal (25 lolos L2) memakan `1.648,6 detik` |

### Kesimpulan Pemilihan Model
- **`google/flan-t5-base`** sesuai untuk perangkat dengan sumber daya terbatas atau ekstraksi fakta pendek, tetapi kurang andal untuk sintesis dokumen teknis panjang dan rentan berhalusinasi saat filter jarak vektor kebobolan.
- **`Qwen/Qwen2.5-1.5B-Instruct`** menghasilkan jawaban yang jauh lebih utuh dalam pemahaman konteks, sintesis lintas-dokumen, dan kepatuhan instruksi, sehingga lebih layak dijadikan generator utama RAG (terutama jika dijalankan memakai GPU CUDA `float16` dengan ambang L2 `18.0` sampai `21.0`).
