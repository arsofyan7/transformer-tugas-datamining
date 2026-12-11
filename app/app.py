import hashlib
import json
import os
import shutil
from datetime import datetime
from typing import Any, List, Optional

import streamlit as st
import torch
from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

# ==============================================================================
# KONFIGURASI HALAMAN WEB (STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="AI Document Q&A (Transformer RAG)",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)")
st.markdown(
    """
**Modul Praktikum Kecerdasan Buatan**  
Sistem ini menggunakan arsitektur **Transformer Encoder** (*MiniLM*) untuk pencarian semantik 
dan membandingkan dua model **Generative Transformer** (**Flan-T5** vs **Qwen2.5-1.5B-Instruct**) untuk generasi jawaban berdasarkan dokumen.
"""
)


# ==============================================================================
# WRAPPER LLM UNTUK TRANSFORMER SEQ2SEQ (KOMPATIBEL TRANSFORMERS v5 & LANGCHAIN)
# ==============================================================================
class FlanT5LLM(LLM):
    tokenizer: Any
    model: Any
    max_new_tokens: int = 256
    temperature: float = 0.2

    @property
    def _llm_type(self) -> str:
        return "flan_t5_seq2seq"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            min_new_tokens=15,
            num_beams=4,
            do_sample=False,
            early_stopping=True,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


class QwenInstructLLM(LLM):
    """Wrapper LLM untuk model CausalLM Instruksi (Qwen2.5-1.5B-Instruct)."""

    tokenizer: Any
    model: Any
    max_new_tokens: int = 256

    @property
    def _llm_type(self) -> str:
        return "qwen_instruct_causal_lm"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise document QA assistant. Answer strictly based on the provided context "
                    "in 2-3 complete sentences. If the context does not contain the answer, state that it is not mentioned."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        chat_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            [chat_prompt],
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ==============================================================================
# FUNGSI PEMUATAN MODEL TRANSFORMER (DI-CACHE AGAR CEPAT)
# ==============================================================================
@st.cache_resource
def load_embedding_model():
    """
    Memuat model Transformer Encoder untuk mengubah teks menjadi vektor (Embedding).
    Model 'paraphrase-multilingual-MiniLM-L12-v2' mendukung Bahasa Indonesia & Inggris.
    """
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    return HuggingFaceEmbeddings(model_name=model_name)


@st.cache_resource
def load_llm_model():
    """
    Memuat model Generative Transformer (Flan-T5) untuk menjawab pertanyaan.
    Catatan Dosen: Untuk GPU dengan VRAM besar, 'flan-t5-base' bisa diganti ke 'flan-t5-large'.
    """
    model_id = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    return FlanT5LLM(tokenizer=tokenizer, model=model, max_new_tokens=256, temperature=0.2)


@st.cache_resource
def load_qwen_model():
    """Memuat model Generative Transformer CausalLM (Qwen2.5-1.5B-Instruct)."""
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=model_dtype)
    model.to(device)
    model.eval()
    return QwenInstructLLM(tokenizer=tokenizer, model=model, max_new_tokens=256)


# ==============================================================================
# FUNGSI PEMROSESAN DOKUMEN & KNOWLEDGE BASE PERSISTEN (PDF, DOCX, CSV, TXT)
# ==============================================================================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(DATA_DIR, ".knowledge_base")
MANIFEST_PATH = os.path.join(INDEX_DIR, "learned_manifest.json")
SUPPORTED_EXTS = {".pdf", ".docx", ".csv", ".txt"}


def compute_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_manifest(manifest: dict):
    os.makedirs(INDEX_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def list_data_files() -> List[str]:
    os.makedirs(DATA_DIR, exist_ok=True)
    files = []
    for name in sorted(os.listdir(DATA_DIR)):
        full_path = os.path.join(DATA_DIR, name)
        ext = os.path.splitext(name)[1].lower()
        if os.path.isfile(full_path) and ext in SUPPORTED_EXTS:
            files.append(name)
    return files


def is_file_learned(filename: str, manifest: dict) -> bool:
    info = manifest.get(filename)
    if not info:
        return False
    full_path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(full_path):
        return False
    return info.get("hash") == compute_file_hash(full_path)


def extract_chunks_from_path(file_path: str, source_name: str):
    ext = os.path.splitext(source_name)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext == ".csv":
        loader = CSVLoader(file_path, encoding="utf-8-sig")
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8", autodetect_encoding=True)
    else:
        return []

    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = source_name

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return text_splitter.split_documents(docs)


def load_persisted_vector_store():
    faiss_file = os.path.join(INDEX_DIR, "index.faiss")
    if os.path.exists(faiss_file):
        embeddings = load_embedding_model()
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    return None


def learn_specific_files(filenames: List[str], manifest: dict):
    """Mengekstrak, meng-embed, dan menggabungkan file baru ke FAISS knowledge base secara inkremental."""
    embeddings = load_embedding_model()
    learned_count = 0
    total_chunks = 0
    empty_files = []

    for fname in filenames:
        full_path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(full_path):
            continue
        chunks = extract_chunks_from_path(full_path, fname)
        if not chunks:
            empty_files.append(fname)
            continue

        if st.session_state.vector_store is None:
            st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
        else:
            st.session_state.vector_store.add_documents(chunks)

        manifest[fname] = {
            "hash": compute_file_hash(full_path),
            "size_kb": round(os.path.getsize(full_path) / 1024.0, 1),
            "chunks": len(chunks),
            "learned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        learned_count += 1
        total_chunks += len(chunks)

    if learned_count > 0 and st.session_state.vector_store is not None:
        os.makedirs(INDEX_DIR, exist_ok=True)
        st.session_state.vector_store.save_local(INDEX_DIR)
        save_manifest(manifest)

    return learned_count, total_chunks, empty_files


def normalize_query(query: str) -> str:
    """Membersihkan tanda kutip pembungkus dan spasi berlebih agar hasil retrieval konsisten."""
    cleaned = query.strip().strip("\"'“”‘’").strip()
    return " ".join(cleaned.split())


def render_dual_answers(flan_answer: str, qwen_answer: str):
    """Menampilkan jawaban Flan-T5 dan Qwen2.5-1.5B-Instruct berdampingan dalam dua jendela."""
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("#### 🔹 `google/flan-t5-base`")
            st.markdown(flan_answer)
    with col2:
        with st.container(border=True):
            st.markdown("#### 🔸 `Qwen/Qwen2.5-1.5B-Instruct`")
            st.markdown(qwen_answer)


def render_sources(sources):
    """Menampilkan daftar kutipan konteks yang diambil oleh FAISS."""
    if not sources:
        return
    with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
        for idx, item in enumerate(sources):
            if isinstance(item, tuple):
                src, score = item
                header = f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}` | Jarak L2: `{score:.2f}`):"
            else:
                src = item
                header = f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}`):"
            st.markdown(header)
            st.caption(src.page_content)


# ==============================================================================
# ANTARMUKA PENGGUNA (SIDEBAR & MAIN AREA)
# ==============================================================================
# Inisialisasi Session State untuk Vector Store, Manifest, dan Riwayat Chat
if "manifest" not in st.session_state:
    st.session_state.manifest = load_manifest()
if "vector_store" not in st.session_state:
    st.session_state.vector_store = load_persisted_vector_store()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("1. Unggah Data Referensi")
    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, CSV, TXT)",
        type=["pdf", "docx", "csv", "txt"],
        accept_multiple_files=True,
        help="Setiap file yang diunggah otomatis disimpan ke folder data/ dan langsung di-learn ke Knowledge Base.",
    )

    # Auto-save & auto-learn setiap ada file baru atau file yang berubah isinya
    if uploaded_files:
        files_to_learn = []
        os.makedirs(DATA_DIR, exist_ok=True)
        for uf in uploaded_files:
            safe_name = os.path.basename(uf.name)
            raw_bytes = uf.getvalue()
            new_hash = compute_bytes_hash(raw_bytes)
            target_path = os.path.join(DATA_DIR, safe_name)

            disk_matches = os.path.exists(target_path) and compute_file_hash(target_path) == new_hash
            if not disk_matches:
                with open(target_path, "wb") as f:
                    f.write(raw_bytes)

            if not is_file_learned(safe_name, st.session_state.manifest) or st.session_state.vector_store is None:
                files_to_learn.append(safe_name)

        if files_to_learn:
            with st.spinner(f"Menyimpan & mempelajari {len(files_to_learn)} file baru ke Knowledge Base..."):
                n_ok, n_chunks, empties = learn_specific_files(files_to_learn, st.session_state.manifest)
            if n_ok > 0:
                st.success(f"Berhasil learn {n_ok} file ({n_chunks} chunks)!")
            for ef in empties:
                st.warning(f"Tidak ada teks yang berhasil diekstrak dari {ef}.")

    st.divider()
    st.subheader("2. Daftar File di Folder data/")
    data_files = list_data_files()
    unlearned_files = [fn for fn in data_files if not is_file_learned(fn, st.session_state.manifest)]

    if not data_files:
        st.caption("Belum ada file di folder `data/`.")
    else:
        for fn in data_files:
            if is_file_learned(fn, st.session_state.manifest):
                chunks_n = st.session_state.manifest[fn].get("chunks", 0)
                st.markdown(f"✅ **`{fn}`**  \n<small>Sudah di-learn ({chunks_n} chunks)</small>", unsafe_allow_html=True)
            else:
                st.markdown(f"⏳ **`{fn}`**  \n<small>Belum di-learn</small>", unsafe_allow_html=True)

        if unlearned_files or (data_files and st.session_state.vector_store is None):
            target_batch = unlearned_files if unlearned_files else data_files
            if st.button("Learn File yang Belum Diproses", type="primary", use_container_width=True):
                with st.spinner(f"Mempelajari {len(target_batch)} file dari folder data/..."):
                    n_ok, n_chunks, empties = learn_specific_files(target_batch, st.session_state.manifest)
                if n_ok > 0:
                    st.success(f"Berhasil learn {n_ok} file ({n_chunks} chunks)!")
                    st.rerun()
                for ef in empties:
                    st.warning(f"Tidak ada teks yang berhasil diekstrak dari {ef}.")

        if st.button("Reset & Learn Ulang Semua", use_container_width=True):
            if os.path.exists(INDEX_DIR):
                shutil.rmtree(INDEX_DIR, ignore_errors=True)
            st.session_state.vector_store = None
            st.session_state.manifest = {}
            with st.spinner(f"Membangun ulang Knowledge Base dari {len(data_files)} file..."):
                n_ok, n_chunks, _ = learn_specific_files(data_files, st.session_state.manifest)
            st.success(f"Knowledge Base dibangun ulang: {n_ok} file ({n_chunks} chunks)!")
            st.rerun()

    st.divider()
    st.markdown("### Parameter Teknis")
    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)",
        min_value=1,
        max_value=5,
        value=3,
        help="Jumlah paragraf paling relevan yang diambil dari Vector DB untuk dibaca oleh LLM.",
    )
    distance_threshold = st.slider(
        "Batas Jarak Maksimum (L2 Threshold)",
        min_value=15.0,
        max_value=45.0,
        value=28.0,
        step=0.5,
        help="Semakin kecil jarak L2 berarti semakin relevan. Potongan teks dengan jarak di atas batas ini akan ditolak.",
    )

# Area Utama: Tanya Jawab
st.header("2. Ajukan Pertanyaan ke Dokumen")

if st.session_state.vector_store is None:
    st.info(
        "👈 Silakan unggah dokumen (PDF/DOCX/CSV/TXT) untuk otomatis di-learn, atau klik **'Learn File yang Belum Diproses'** jika file sudah tersedia di folder `data/`."
    )
else:
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            if chat["role"] == "assistant" and "flan_answer" in chat and "qwen_answer" in chat:
                render_dual_answers(chat["flan_answer"], chat["qwen_answer"])
            else:
                st.markdown(chat["content"])
            render_sources(chat.get("sources"))

    user_question = st.chat_input("Tanyakan sesuatu berdasarkan isi dokumen Anda...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner(
                "Mencari konteks relevan & menyusun jawaban (Flan-T5 + Qwen2.5-1.5B-Instruct; run pertama akan mengunduh Qwen)..."
            ):
                clean_question = normalize_query(user_question)
                results_with_scores = st.session_state.vector_store.similarity_search_with_score(
                    clean_question, k=top_k
                )
                relevant_results = [
                    (doc, float(score))
                    for doc, score in results_with_scores
                    if float(score) <= distance_threshold
                ]

                if not relevant_results:
                    best_score = float(results_with_scores[0][1]) if results_with_scores else None
                    score_info = f" (Jarak L2 terdekat: {best_score:.2f} > batas {distance_threshold:.1f})" if best_score is not None else ""
                    answer = f"Pertanyaan ini tidak ditemukan atau tidak relevan dengan isi dokumen.{score_info}"
                    st.markdown(answer)
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": [],
                        }
                    )
                else:
                    flan_llm = load_llm_model()
                    qwen_llm = load_qwen_model()
                    context_text = "\n\n".join(doc.page_content for doc, _ in relevant_results)

                    prompt_template = """Answer the question in 2-3 complete sentences based only on the following context. If the context does not contain the answer, state that it is not mentioned.

Context:
{context}

Question: {question}
Answer:"""
                    PROMPT = PromptTemplate(
                        template=prompt_template, input_variables=["context", "question"]
                    )
                    formatted_prompt = PROMPT.format(context=context_text, question=clean_question)

                    answer_flan = flan_llm.invoke(formatted_prompt)
                    answer_qwen = qwen_llm.invoke(formatted_prompt)

                    render_dual_answers(answer_flan, answer_qwen)
                    render_sources(relevant_results)

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer_qwen,
                            "flan_answer": answer_flan,
                            "qwen_answer": answer_qwen,
                            "sources": relevant_results,
                        }
                    )
