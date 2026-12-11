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
│   ├── test_30_questions.py        # Skrip evaluasi otomatis (20 pertanyaan dalam dokumen + 10 di luar dokumen)
│   └── hasil_testing_30_pertanyaan.txt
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
*(Skrip membaca `data\NIST.SP.800-82r3.pdf` dan menyimpan log hasil ke `testing\hasil_testing_30_pertanyaan.txt`.)*

---

## 📏 Mengapa Menggunakan L2 Scores (Euclidean Distance)?

Pada `langchain_community.vectorstores.FAISS`, fungsi `similarity_search_with_score()` secara default mengembalikan **jarak Euclidean (L2)** antara vektor pertanyaan dan vektor potongan teks:
- **Semakin kecil nilai L2 (`0.0` = identik), semakin dekat/relevan makna teksnya.**
- **Semakin besar nilai L2, semakin jauh topik pertanyaan dari isi dokumen.**

### Fungsi L2 Score Threshold dalam Sistem Ini
1. **Guardrail Anti-Halusinasi:** Model LLM lokal berukuran kecil tetap akan mencoba menjawab (atau mengarang) jika dipaksa menerima konteks yang tidak nyambung. Dengan memasang gerbang `score <= distance_threshold`, pertanyaan di luar topik dokumen dapat **ditolak lebih awal sebelum menyentuh LLM**, sekaligus menghemat waktu komputasi.
2. **Transparansi Evaluasi:** Nilai L2 ditampilkan pada setiap kutipan di UI (`Jarak L2: 10.77`), sehingga pengguna atau penguji dapat langsung melihat seberapa kuat kecocokan semantik antara pertanyaan dan paragraf sumber.

### Temuan Kalibrasi L2 dari Uji 30 Pertanyaan (`NIST.SP.800-82r3.pdf`)
Pada pengujian 30 pertanyaan terhadap dokumen 316 halaman (`1087 chunks`) dengan `Top-K=3` dan `L2 Threshold=28.0`:
- **20/20 pertanyaan terkait dokumen** memiliki jarak L2 Top-1 di rentang **`6.23 – 15.00`** (dan seluruh Top-3 di bawah `16.63`).
- **8/10 pertanyaan di luar dokumen** langsung ditolak dengan jarak L2 Top-1 di rentang **`28.31 – 38.39`**.
- **2 pertanyaan di luar dokumen lolos tipis** di bawah `28.0` (*"Who won the 2022 FIFA World Cup?"* dengan L2 `24.84`, dan *"What is the current price of Bitcoin?"* dengan L2 `27.32`) karena kemiripan kata umum seperti `"2022"` atau `"current"`.
- **Kesimpulan Kalibrasi:** Nilai default `28.0` masih cukup aman sebagai batas atas awal, namun untuk dokumen teknis berbahasa Inggris seperti NIST SP 800-82r3, menurunkan slider `L2 Threshold` ke **`20.0 – 22.0`** memberikan pemisahan sempurna (**20/20** pertanyaan valid lolos, **10/10** pertanyaan luar dokumen ditolak).

---

## 🧠 Analisis Penggunaan Model

### 1. Retriever: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Dipilih karena ringan, cepat di CPU, dan mendukung **multibahasa** (Inggris & Indonesia).
- Pada uji coba `NIST.SP.800-82r3.pdf`, MiniLM konsisten menarik bagian dokumen yang tepat untuk seluruh 20 pertanyaan teknis (definisi OT, IT vs OT, SCADA, DCS, PLC, HMI, Purdue Model, COTS, firewall, wireless, dll.).

### 2. Generator: `google/flan-t5-base` vs `Qwen/Qwen2.5-1.5B-Instruct`

Hasil lengkap dapat dilihat di `testing/hasil_testing_30_pertanyaan.txt`. Berikut ringkasan perbandingannya:

| Aspek Evaluasi | `google/flan-t5-base` (250M) | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B) |
| :--- | :--- | :--- |
| **Arsitektur** | Encoder-Decoder (Seq2Seq) | Decoder-only (CausalLM Instruct) |
| **Kelengkapan Jawaban** | Sering memetik 1 frasa pendek atau terpotong di tengah kalimat (mis. *"For example,"*) | Konsisten menjawab **2–3 kalimat utuh** sesuai instruksi prompt |
| **Sintesis Multi-Chunk** | Cenderung terpaku pada 1 kalimat di chunk teratas | Mampu menggabungkan informasi dari beberapa kutipan sekaligus |
| **Ketepatan Konsep Teknis** | Beberapa kali meleset (mis. HMI dijawab sebagai *closed-loop control*; RTU dijawab *sub-control server*) | Akurat pada seluruh konsep inti OT, SCADA, DCS, PLC, RTU, Purdue Model, dan NIST SP 800-53 |
| **Ketahanan Halusinasi (No. 24 & 27)** | **Gagal** — mengarang pemenang Piala Dunia 2022 (*United States*) & menjelaskan Bitcoin dari memori pra-latih | **Patuh (100% Grounded)** — jujur menyatakan konteks tidak memuat informasi tersebut |
| **Kecepatan di CPU** | Cepat (beberapa detik per pertanyaan) | Lebih berat di CPU (`float32`), total uji 30 pertanyaan (22 lolos threshold) memakan `1218.5 detik` (~20,3 menit) |

### Kesimpulan Pemilihan Model
- **`google/flan-t5-base`** cocok untuk perangkat dengan resource sangat terbatas atau ekstraksi fakta pendek, tetapi kurang andal untuk sintesis dokumen teknis panjang dan masih rentan berhalusinasi ketika filter jarak vektor kebobolan.
- **`Qwen/Qwen2.5-1.5B-Instruct`** memberikan peningkatan kualitas yang sangat signifikan dalam hal pemahaman konteks, kepatuhan instruksi (*instruction following*), dan ketahanan terhadap halusinasi, sehingga jauh lebih layak dipakai sebagai generator utama RAG (terutama jika dijalankan dengan GPU CUDA `float16`).
