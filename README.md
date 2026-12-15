# 🛡️ CyberKM AI — OT & ICS Cybersecurity Knowledge Management Portal (Transformer RAG)

Aplikasi web **Retrieval-Augmented Generation (RAG)** berbasis **Streamlit** dengan arsitektur Python modular untuk manajemen pengetahuan domain **Operational Technology (OT) & Industrial Control Systems (ICS) Cybersecurity** (20 dokumen jurnal & standar, >356.000 kata).

Sistem ini dilengkapi:
- **Dual Generative Transformer:** perbandingan langsung **`google/flan-t5-base`** (Seq2Seq) vs **`Qwen/Qwen2.5-1.5B-Instruct`** (CausalLM).
- **Dual Chunking Strategy:** perbandingan **Recursive Chunking (`900/150`)** vs **Fixed-Size Chunking (`900/0`)**.
- **Optimasi Lanjutan:** **Cross-Encoder Re-ranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`), **Conversational Memory** (multi-turn context), dan **Prompt Grounding + Sitasi Sumber**.
- **Evaluasi Kuantitatif & Ablasi (Level Magister):** **20 pasang soal & ground truth** (`10 single_hop`, `5 multi_hop`, `5 out_of_domain`) dengan metrik `Recall@3`, `Context Precision@3`, `Faithfulness`, dan `Answer Relevance`.
- **Antarmuka Modern:** UI portal *Knowledge Management* dengan **Light Mode & Dark Mode toggle**, animasi CSS halus, KPI cards, dan ekspor hasil CSV/JSON.

---

## 📁 Struktur Proyek Modular

```text
transformer/
├── app/
│   ├── app.py                      # Antarmuka Web Streamlit (Light/Dark Mode, Q&A, Dashboard Evaluasi)
│   ├── ingest.py                   # Ekstraksi PDF/DOCX/CSV/TXT, 2 strategi chunking, & FAISS persisten
│   ├── rag_pipeline.py             # Transformer Encoder, Cross-Encoder Re-ranker, Memory, & Dual LLM
│   └── evaluate.py                 # Metrik Retrieval & Generation + Runner Analisis Ablasi (4 konfigurasi)
├── data/                           # 20 dokumen sumber OT/ICS Cybersecurity (.pdf, .docx, .csv, .txt)
│   ├── .knowledge_base/            # Indeks FAISS Recursive Chunking & learned_manifest.json
│   └── .knowledge_base_fixed/      # Indeks FAISS Fixed-Size Chunking (dibangun otomatis saat ablasi)
├── testing/
│   ├── eval_dataset.json           # 20 soal uji + ground truth (10 single-hop, 5 multi-hop, 5 out-of-domain)
│   ├── ablation_results.json       # Output hasil evaluasi & perbandingan ablasi
│   ├── test_30_questions.py        # Skrip uji regresi 30 pertanyaan historis
│   ├── hasil_testing_30_pertanyaan.txt
│   └── Paparan_RAG_Kelompok 1.pptx
├── requirements.txt                # Daftar dependensi Python
├── run.bat                         # Skrip cepat Windows untuk menjalankan app\app.py
└── README.md
```

---

## 🔄 Arsitektur & Alur Sistem

```text
[Upload PDF/DOCX/CSV/TXT] ──▶ [ingest.py: Ekstraksi + Recursive / Fixed-Size Chunking]
                                             │
                                             ▼
                               [MiniLM-L12-v2 Embedding ──▶ FAISS Vector DB]
                                             │
[Pertanyaan User + Memory] ──▶ [FAISS Top-N Retrieval + Filter L2 <= 28.0]
                                             │
                 ┌───────────────────────────┴───────────────────────────┐
                 ▼ (Lolos Threshold)                                     ▼ (Semua L2 > Threshold)
   [Cross-Encoder Re-ranking (Top-K)]                       [Tolak: Di luar konteks dokumen]
                 │
                 ▼
   [Prompt Grounding + Tag [Source: file.pdf]]
                 │
        ┌────────┴────────┐
        ▼                 ▼
  [Flan-T5-Base]   [Qwen2.5-1.5B-Instruct]
        └────────┬────────┘
                 ▼
  [Dual Answer Cards + Sumber Referensi + Skor L2 & Re-rank]
```

### Penjelasan Per Modul
1. **`app/ingest.py`:** Menangani hash SHA-256 inkremental, pembacaan `PDF/DOCX/CSV/TXT` dengan penanganan error aman, pembandingan dua *splitter* (`RecursiveCharacterTextSplitter` vs `CharacterTextSplitter`), dan persistensi indeks FAISS.
2. **`app/rag_pipeline.py`:** Memuat `paraphrase-multilingual-MiniLM-L12-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `google/flan-t5-base`, dan `Qwen/Qwen2.5-1.5B-Instruct` (dengan `torch.no_grad()` & `model.eval()`), menyusun *Conversational Memory*, melakukan *re-ranking*, dan memformat *prompt* bersitasi.
3. **`app/evaluate.py`:** Menghitung `Recall@3`, `Context Precision@3`, `Faithfulness` (berbasis *semantic grounding* kalimat terhadap konteks + akurasi penolakan *out-of-domain*), `Answer Relevance` (MiniLM *cosine similarity* + Token F1), dan menjalankan 4 skenario ablasi:
   - `Baseline LLM (Tanpa RAG)`
   - `RAG + Fixed-Size Chunking`
   - `RAG + Recursive Chunking`
   - `RAG + Recursive + Cross-Encoder Re-ranking`
4. **`app/app.py`:** Lapisan UI Streamlit yang mengorkestrasi ketiga modul di atas ke dalam 2 tab utama (**💬 Tanya Jawab Dokumen** & **📊 Evaluasi & Analisis Ablasi**), lengkap dengan *Light/Dark Mode switch*.

---

## 🚀 Panduan Instalasi & Menjalankan Aplikasi

### Prasyarat
- Python 3.10+ (disarankan memakai virtual environment `venv`)
- Koneksi internet pada **run pertama** untuk mengunduh bobot model HuggingFace (`MiniLM`, `ms-marco-MiniLM-L-6-v2`, `google/flan-t5-base`, dan `Qwen/Qwen2.5-1.5B-Instruct`). Setelah terunduh, seluruh model tersimpan di cache lokal.

### Langkah Instalasi Manual
```bash
# 1. Buat dan aktifkan virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# 2. Instal seluruh dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi Streamlit
streamlit run app/app.py
```

### Opsi Cepat Windows (`run.bat`)
Jika `venv` sudah terpasang di dalam folder proyek, cukup jalankan:
```bat
run.bat
```
*(Jika port `8501` mengalami cache browser lama, jalankan `.\venv\Scripts\streamlit.exe run app\app.py --server.port 8502`.)*
