# 🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)

Aplikasi web **Retrieval-Augmented Generation (RAG)** berbasis **Streamlit** untuk membaca dokumen (`PDF`, `DOCX`, `TXT`) dan menjawab pertanyaan pengguna berdasarkan isi dokumen, lengkap dengan **perbandingan dua jendela jawaban (*side-by-side*)** antara:
- 🔹 **`google/flan-t5-base`** (Encoder-Decoder / Seq2Seq, ~250M parameter)
- 🔸 **`Qwen/Qwen2.5-1.5B-Instruct`** (Decoder-only CausalLM Instruct, ~1.5B parameter)

---

## 📁 Struktur Proyek

| File | Fungsi |
| :--- | :--- |
| `app.py` | Aplikasi utama Streamlit (upload dokumen, FAISS indexing, L2 threshold filter, dan tampilan 2 jendela jawaban) |
| `requirements.txt` | Daftar dependensi Python (`streamlit`, `langchain`, `transformers`, `torch`, `faiss-cpu`, dll.) |
| `run.bat` | Skrip cepat Windows untuk menjalankan `app.py` menggunakan `venv` lokal |
| `test_30_questions.py` | Skrip evaluasi otomatis untuk menguji 20 pertanyaan terkait dokumen + 10 pertanyaan di luar dokumen |
| `hasil_testing_30_pertanyaan.txt` | Log hasil pengujian lengkap pada dokumen `NIST.SP.800-82r3.pdf` (316 halaman, 1087 chunks) |

---

## 🔄 Alur Aplikasi Berjalan

### 1. Versi Singkat
1. **Ingest & Indexing:** Dokumen diunggah → teks diekstrak dan dipecah menjadi potongan (*chunks*) → diubah menjadi vektor oleh **MiniLM** → disimpan di **FAISS Vector Store**.
2. **Retrieval & Filtering:** Pertanyaan dibersihkan → dicari `Top-K` potongan paling mirip → disaring dengan batas jarak **L2 Threshold**. Jika semua jarak melebihi batas, pertanyaan langsung ditolak.
3. **Dual Generation:** Potongan konteks yang lolos digabung ke dalam prompt → dikirim ke **`flan-t5-base`** dan **`Qwen2.5-1.5B-Instruct`**.
4. **Display:** Jawaban kedua model ditampilkan berdampingan dalam dua jendela beserta kutipan sumber dan skor jarak L2-nya.

```text
[Dokumen PDF/DOCX/TXT] ──▶ [Chunking] ──▶ [MiniLM Embedding] ──▶ [FAISS Index]
                                                                       │
[Pertanyaan User] ──▶ [Normalisasi] ──▶ [FAISS Search (Top-K + L2)] ◀──┘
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

1. **Unggah & Ekstraksi Dokumen (`process_uploaded_files`)**
   - Pengguna mengunggah file `.pdf`, `.docx`, atau `.txt` melalui sidebar Streamlit.
   - File dibaca menggunakan `PyPDFLoader`, `Docx2txtLoader`, atau `TextLoader`.
   - Teks dipecah menggunakan `RecursiveCharacterTextSplitter` dengan `chunk_size=900` karakter dan `chunk_overlap=150` karakter (pemisah `["\n\n", "\n", ".", " ", ""]`) agar konteks antar-paragraf tetap terjaga.
2. **Embedding & Vector Store (`load_embedding_model`)**
   - Setiap chunk dikonversi menjadi vektor numerik menggunakan `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (mendukung Bahasa Inggris dan Indonesia).
   - Vektor disimpan ke memori menggunakan `FAISS.from_documents(...)`.
3. **Normalisasi Pertanyaan (`normalize_query`)**
   - Pertanyaan pengguna dibersihkan dari tanda kutip pembungkus (`"`, `'`, `“`, `”`) dan spasi berlebih agar hasil pencarian vektor konsisten.
4. **Pencarian Semantik & Filter L2 (`similarity_search_with_score`)**
   - FAISS mengambil `k = top_k` potongan teks paling dekat (default `3`).
   - Setiap potongan disaring dengan syarat `score <= distance_threshold` (default `28.0`).
   - Jika tidak ada potongan yang lolos, sistem langsung membalas bahwa pertanyaan tidak ditemukan/tidak relevan dengan dokumen tanpa memanggil LLM.
5. **Generasi Jawaban Dua Model (`FlanT5LLM` & `QwenInstructLLM`)**
   - Potongan teks yang lolos digabung menjadi `{context}` dan dimasukkan ke `PromptTemplate` yang meminta jawaban dalam 2–3 kalimat lengkap hanya berdasarkan konteks.
   - **`FlanT5LLM`** menjalankan `google/flan-t5-base` dengan `max_length=1024`, `max_new_tokens=256`, `min_new_tokens=15`, `num_beams=4`, `repetition_penalty=1.3`, dan `no_repeat_ngram_size=3`.
   - **`QwenInstructLLM`** membungkus prompt ke format chat (`apply_chat_template`) dengan *system prompt* anti-halusinasi, lalu menjalankan `Qwen/Qwen2.5-1.5B-Instruct` (`max_length=2048`, `max_new_tokens=256`, `do_sample=False`, `repetition_penalty=1.1`) dan memotong token prompt agar hanya jawaban barunya yang didekode.
6. **Tampilan Hasil (`render_dual_answers` & `render_sources`)**
   - Jawaban kedua model ditampilkan berdampingan dalam 2 kolom (`st.columns(2)`) dan disimpan ke `st.session_state.chat_history`.
   - Di bawahnya tersedia expander **"Lihat Sumber Referensi (Konteks Transformer)"** yang menampilkan kutipan asli beserta nilai **Jarak L2** masing-masing chunk.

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
   streamlit run app.py
   ```
4. Buka browser ke alamat yang muncul (biasanya `http://localhost:8501`), unggah dokumen di sidebar kiri, klik **"Proses & Latih Pengetahuan AI"**, lalu ajukan pertanyaan.

### Menjalankan Skrip Pengujian Otomatis (Opsional)
Untuk mereproduksi pengujian 30 pertanyaan (20 terkait dokumen + 10 di luar dokumen):
```powershell
.\venv\Scripts\python.exe test_30_questions.py
```
*(Pastikan `PDF_PATH` di dalam `test_30_questions.py` mengarah ke lokasi file PDF yang ingin diuji.)*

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

Hasil lengkap dapat dilihat di `hasil_testing_30_pertanyaan.txt`. Berikut ringkasan perbandingannya:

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
