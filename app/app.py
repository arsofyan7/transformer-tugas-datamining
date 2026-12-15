"""
Antarmuka Web Interaktif (Streamlit UI) — CyberKM AI.
Mengorkestrasi modul ingest.py, rag_pipeline.py, dan evaluate.py
untuk Knowledge Management & Tanya Jawab Domain OT/ICS Cybersecurity.
"""

import html as html_lib
import json
import os
import shutil

import pandas as pd
import streamlit as st

from evaluate import (
    EVAL_DATASET_PATH,
    load_ablation_results,
    load_eval_dataset,
    run_ablation_experiment,
)
from ingest import (
    DATA_DIR,
    compute_bytes_hash,
    compute_file_hash,
    get_index_dir,
    is_file_learned,
    learn_specific_files,
    list_data_files,
    load_manifest,
    load_persisted_vector_store,
)
from rag_pipeline import (
    build_context_with_citations,
    build_retrieval_query_with_memory,
    create_embedding_model,
    create_flan_model,
    create_qwen_model,
    create_reranker_model,
    format_chat_memory,
    format_rag_prompt,
    normalize_query,
    retrieve_with_optional_rerank,
)

# ==============================================================================
# KONFIGURASI HALAMAN WEB & TEMA LIGHT / DARK MODE
# ==============================================================================
st.set_page_config(
    page_title="CyberKM AI — Knowledge Management & RAG Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_embedding_model():
    return create_embedding_model()


@st.cache_resource
def load_reranker_model():
    return create_reranker_model()


@st.cache_resource
def load_llm_model():
    return create_flan_model()


@st.cache_resource
def load_qwen_model():
    return create_qwen_model()


def inject_theme_css(dark_mode: bool) -> None:
    """Menyuntikkan CSS modern dengan animasi halus serta dukungan penuh Light Mode dan Dark Mode."""
    if dark_mode:
        v = {
            "bg_main": "#090D16",
            "bg_sidebar": "#0F1624",
            "bg_card": "rgba(17, 25, 40, 0.85)",
            "bg_card_solid": "#111928",
            "text_main": "#F1F5F9",
            "text_muted": "#94A3B8",
            "border": "rgba(148, 163, 184, 0.18)",
            "accent": "#38BDF8",
            "accent_2": "#818CF8",
            "hero_bg": "linear-gradient(125deg, #0F172A 0%, #1E1B4B 48%, #0C4A6E 100%)",
            "hero_text": "#F8FAFC",
            "hero_sub": "#CBD5E1",
            "pill_bg": "rgba(56, 189, 248, 0.14)",
            "pill_text": "#7DD3FC",
            "shadow": "0 10px 30px -10px rgba(0, 0, 0, 0.65)",
            "btn_bg": "#1E293B",
            "btn_hover": "#334155",
        }
    else:
        v = {
            "bg_main": "#F4F7FB",
            "bg_sidebar": "#FFFFFF",
            "bg_card": "rgba(255, 255, 255, 0.92)",
            "bg_card_solid": "#FFFFFF",
            "text_main": "#0F172A",
            "text_muted": "#475569",
            "border": "rgba(15, 23, 42, 0.10)",
            "accent": "#2563EB",
            "accent_2": "#4F46E5",
            "hero_bg": "linear-gradient(125deg, #1E3A8A 0%, #3730A3 50%, #0369A1 100%)",
            "hero_text": "#FFFFFF",
            "hero_sub": "#E0F2FE",
            "pill_bg": "rgba(255, 255, 255, 0.18)",
            "pill_text": "#FFFFFF",
            "shadow": "0 10px 28px -10px rgba(15, 23, 42, 0.12)",
            "btn_bg": "#FFFFFF",
            "btn_hover": "#EFF6FF",
        }

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(14px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes gradientFlow {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        @keyframes pulseDot {{
            0% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }}
            70% {{ box-shadow: 0 0 0 8px rgba(34, 197, 94, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }}
        }}

        html, body, [class*="css"], .stApp {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {v['text_main']} !important;
        }}
        code, pre {{
            font-family: 'JetBrains Mono', monospace !important;
        }}
        [data-testid="stAppViewContainer"] {{
            background-color: {v['bg_main']} !important;
            transition: background-color 0.35s ease, color 0.35s ease;
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {v['bg_sidebar']} !important;
            border-right: 1px solid {v['border']} !important;
            transition: background-color 0.35s ease;
        }}
        [data-testid="stSidebar"] * {{
            color: {v['text_main']};
        }}
        .km-hero {{
            background: {v['hero_bg']};
            background-size: 200% 200%;
            animation: gradientFlow 10s ease infinite, fadeSlideUp 0.55s ease-out;
            border-radius: 18px;
            padding: 1.65rem 2rem;
            margin-bottom: 1.15rem;
            box-shadow: {v['shadow']};
            border: 1px solid rgba(255, 255, 255, 0.14);
        }}
        .km-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: {v['pill_bg']};
            color: {v['pill_text']};
            padding: 5px 13px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.75rem;
            backdrop-filter: blur(8px);
        }}
        .km-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #22C55E;
            animation: pulseDot 2s infinite;
        }}
        .km-hero h1 {{
            margin: 0 0 0.45rem 0;
            font-size: 1.85rem;
            font-weight: 800;
            color: {v['hero_text']} !important;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .km-hero p {{
            margin: 0;
            font-size: 0.96rem;
            color: {v['hero_sub']} !important;
            line-height: 1.55;
            max-width: 880px;
        }}
        .km-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.2rem;
            animation: fadeSlideUp 0.65s ease-out;
        }}
        @media (max-width: 900px) {{
            .km-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        .km-kpi-card {{
            background: {v['bg_card']};
            border: 1px solid {v['border']};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: {v['shadow']};
            backdrop-filter: blur(10px);
            transition: transform 0.22s ease, border-color 0.22s ease;
        }}
        .km-kpi-card:hover {{
            transform: translateY(-3px);
            border-color: {v['accent']};
        }}
        .km-kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {v['text_muted']};
            margin-bottom: 0.25rem;
        }}
        .km-kpi-val {{
            font-size: 1.32rem;
            font-weight: 700;
            color: {v['text_main']};
        }}
        .km-kpi-sub {{
            font-size: 0.76rem;
            color: {v['accent']};
            margin-top: 0.15rem;
            font-weight: 500;
        }}
        .km-answer-card {{
            background: {v['bg_card']};
            border: 1px solid {v['border']};
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: {v['shadow']};
            animation: fadeSlideUp 0.45s ease-out;
            transition: transform 0.2s ease, border-color 0.2s ease;
            height: 100%;
        }}
        .km-answer-card:hover {{
            transform: translateY(-2px);
            border-color: {v['accent']};
        }}
        .km-model-tag {{
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 8px;
            margin-bottom: 0.6rem;
            letter-spacing: 0.02em;
        }}
        .km-tag-flan {{
            background: rgba(56, 189, 248, 0.16);
            color: {v['accent']};
            border: 1px solid rgba(56, 189, 248, 0.35);
        }}
        .km-tag-qwen {{
            background: rgba(129, 140, 248, 0.16);
            color: {v['accent_2']};
            border: 1px solid rgba(129, 140, 248, 0.35);
        }}
        .km-answer-body {{
            font-size: 0.94rem;
            line-height: 1.6;
            color: {v['text_main']};
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: {v['bg_card_solid']};
            padding: 6px;
            border-radius: 12px;
            border: 1px solid {v['border']};
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            color: {v['text_muted']} !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(90deg, {v['accent']}, {v['accent_2']}) !important;
            color: #FFFFFF !important;
        }}
        .stButton > button {{
            border-radius: 10px !important;
            border: 1px solid {v['border']} !important;
            background-color: {v['btn_bg']};
            color: {v['text_main']};
            font-weight: 600;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover {{
            transform: translateY(-1px);
            border-color: {v['accent']} !important;
            background-color: {v['btn_hover']};
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, {v['accent']}, {v['accent_2']}) !important;
            color: #FFFFFF !important;
            border: none !important;
        }}
        [data-testid="stExpander"] {{
            background: {v['bg_card']} !important;
            border: 1px solid {v['border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stChatMessage"] {{
            background: {v['bg_card']} !important;
            border: 1px solid {v['border']} !important;
            border-radius: 14px !important;
            padding: 0.85rem 1rem !important;
            animation: fadeSlideUp 0.35s ease-out;
        }}
        [data-testid="stMetric"] {{
            background: {v['bg_card']};
            border: 1px solid {v['border']};
            border-radius: 12px;
            padding: 0.8rem 1rem;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
            color: {v['text_main']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_dual_answers(flan_answer: str, qwen_answer: str) -> None:
    """Menampilkan jawaban Flan-T5 dan Qwen2.5-1.5B-Instruct berdampingan dalam kartu bergaya modern."""
    col1, col2 = st.columns(2)
    with col1:
        safe_flan = html_lib.escape(flan_answer).replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="km-answer-card">
                <div class="km-model-tag km-tag-flan">🔹 google/flan-t5-base</div>
                <div class="km-answer-body">{safe_flan}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        safe_qwen = html_lib.escape(qwen_answer).replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="km-answer-card">
                <div class="km-model-tag km-tag-qwen">🔸 Qwen/Qwen2.5-1.5B-Instruct</div>
                <div class="km-answer-body">{safe_qwen}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sources(sources) -> None:
    """Menampilkan daftar kutipan konteks yang diambil oleh FAISS (+ skor re-ranking jika aktif)."""
    if not sources:
        return
    with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
        for idx, item in enumerate(sources):
            if isinstance(item, tuple):
                src, score = item
                ce_sc = src.metadata.get("rerank_score")
                ce_info = f" | Re-rank Score: `{ce_sc:.2f}`" if ce_sc is not None else ""
                header = f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}` | Jarak L2: `{score:.2f}`{ce_info}):"
            else:
                src = item
                header = f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}`):"
            st.markdown(header)
            st.caption(src.page_content)


# ==============================================================================
# INISIALISASI SESSION STATE, TOP BAR, HERO BANNER & KPI STRIP
# ==============================================================================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "chunk_strategy" not in st.session_state:
    st.session_state.chunk_strategy = "recursive"
if "manifest" not in st.session_state:
    st.session_state.manifest = load_manifest(get_index_dir(st.session_state.chunk_strategy))
if "vector_store" not in st.session_state:
    st.session_state.vector_store = load_persisted_vector_store(
        load_embedding_model(), get_index_dir(st.session_state.chunk_strategy)
    )
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

inject_theme_css(st.session_state.dark_mode)

top_l, top_r = st.columns([5, 1.3])
with top_l:
    st.caption("🛡️ **CyberKM AI** • Public Knowledge Management & RAG Portal")
with top_r:
    toggled_dark = st.toggle(
        "🌙 Dark Mode" if st.session_state.dark_mode else "☀️ Light Mode",
        value=st.session_state.dark_mode,
        key="theme_toggle_widget",
    )
    if toggled_dark != st.session_state.dark_mode:
        st.session_state.dark_mode = toggled_dark
        st.rerun()

n_docs_learned = len(st.session_state.manifest)
n_chunks_total = sum(v.get("chunks", 0) for v in st.session_state.manifest.values())
kb_status_text = (
    f"Knowledge Base Active • {n_docs_learned} Documents • {n_chunks_total:,} Indexed Chunks"
    if st.session_state.vector_store is not None
    else "Knowledge Base Empty • Upload or Learn Documents"
)
strategy_badge = "Recursive (900/150)" if st.session_state.chunk_strategy == "recursive" else "Fixed-Size (900/0)"

st.markdown(
    f"""
    <div class="km-hero">
        <div class="km-badge"><span class="km-dot"></span> {kb_status_text}</div>
        <h1>OT &amp; ICS Cybersecurity Knowledge Hub</h1>
        <p>
            Portal Knowledge Management berbasis <strong>Transformer RAG</strong> untuk menelusuri standar, 
            survei, dan riset keamanan sistem kendali industri secara akurat lengkap dengan sitasi sumber otomatis.
        </p>
    </div>
    <div class="km-kpi-grid">
        <div class="km-kpi-card">
            <div class="km-kpi-label">Dokumen Terindeks</div>
            <div class="km-kpi-val">{n_docs_learned} Sumber</div>
            <div class="km-kpi-sub">PDF • DOCX • CSV • TXT</div>
        </div>
        <div class="km-kpi-card">
            <div class="km-kpi-label">Vector Knowledge Base</div>
            <div class="km-kpi-val">{n_chunks_total:,} Chunks</div>
            <div class="km-kpi-sub">FAISS + MiniLM-L12-v2</div>
        </div>
        <div class="km-kpi-card">
            <div class="km-kpi-label">Strategi Chunking</div>
            <div class="km-kpi-val">{strategy_badge}</div>
            <div class="km-kpi-sub">Dual-Strategy Ready</div>
        </div>
        <div class="km-kpi-card">
            <div class="km-kpi-label">Generative Engine</div>
            <div class="km-kpi-val">Dual Transformer</div>
            <div class="km-kpi-sub">Flan-T5 vs Qwen2.5-1.5B</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SIDEBAR: MANAJEMEN DOKUMEN, CHUNKING & PARAMETER RAG
# ==============================================================================
with st.sidebar:
    st.header("1. Unggah Data Referensi")
    selected_strategy_label = st.radio(
        "Strategi Chunking Aktif (KB)",
        options=["Recursive Chunking (900/150)", "Fixed-Size Chunking (900/0)"],
        index=0 if st.session_state.chunk_strategy == "recursive" else 1,
        help="Membandingkan dua strategi pemotongan teks sesuai spesifikasi pipeline ingestion.",
    )
    new_strategy = "recursive" if selected_strategy_label.startswith("Recursive") else "fixed"
    if new_strategy != st.session_state.chunk_strategy:
        st.session_state.chunk_strategy = new_strategy
        idx_dir = get_index_dir(new_strategy)
        st.session_state.manifest = load_manifest(idx_dir)
        st.session_state.vector_store = load_persisted_vector_store(load_embedding_model(), idx_dir)
        st.rerun()

    active_index_dir = get_index_dir(st.session_state.chunk_strategy)

    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, CSV, TXT)",
        type=["pdf", "docx", "csv", "txt"],
        accept_multiple_files=True,
        help="Setiap file yang diunggah otomatis disimpan ke folder data/ dan langsung di-learn ke Knowledge Base.",
    )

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
                vs, n_ok, n_chunks, empties = learn_specific_files(
                    files_to_learn,
                    st.session_state.manifest,
                    embeddings=load_embedding_model(),
                    vector_store=st.session_state.vector_store,
                    index_dir=active_index_dir,
                    chunk_strategy=st.session_state.chunk_strategy,
                )
                st.session_state.vector_store = vs
            if n_ok > 0:
                st.success(f"Berhasil learn {n_ok} file ({n_chunks} chunks)!")
                st.rerun()
            for ef in empties:
                st.warning(f"Tidak ada teks yang berhasil diekstrak dari {ef}.")

    st.divider()
    st.subheader("2. Daftar File di Folder data/")
    data_files = list_data_files()
    unlearned_files = [fn for fn in data_files if not is_file_learned(fn, st.session_state.manifest)]

    if not data_files:
        st.caption("Belum ada file di folder `data/`.")
    else:
        st.caption(f"Total dokumen: **{len(data_files)}** file | Strategi: **{st.session_state.chunk_strategy}**")
        with st.expander(f"Lihat Daftar {len(data_files)} Dokumen", expanded=False):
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
                    vs, n_ok, n_chunks, empties = learn_specific_files(
                        target_batch,
                        st.session_state.manifest,
                        embeddings=load_embedding_model(),
                        vector_store=st.session_state.vector_store,
                        index_dir=active_index_dir,
                        chunk_strategy=st.session_state.chunk_strategy,
                    )
                    st.session_state.vector_store = vs
                if n_ok > 0:
                    st.success(f"Berhasil learn {n_ok} file ({n_chunks} chunks)!")
                    st.rerun()
                for ef in empties:
                    st.warning(f"Tidak ada teks yang berhasil diekstrak dari {ef}.")

        if st.button("Reset & Learn Ulang Semua", use_container_width=True):
            if os.path.exists(active_index_dir):
                shutil.rmtree(active_index_dir, ignore_errors=True)
            st.session_state.vector_store = None
            st.session_state.manifest = {}
            with st.spinner(f"Membangun ulang Knowledge Base ({st.session_state.chunk_strategy}) dari {len(data_files)} file..."):
                vs, n_ok, n_chunks, _ = learn_specific_files(
                    data_files,
                    st.session_state.manifest,
                    embeddings=load_embedding_model(),
                    vector_store=None,
                    index_dir=active_index_dir,
                    chunk_strategy=st.session_state.chunk_strategy,
                )
                st.session_state.vector_store = vs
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
    use_reranker_ui = st.toggle(
        "🎯 Cross-Encoder Re-ranking",
        value=True,
        help="Optimasi lanjutan: mengambil Top-10 kandidat FAISS lalu menyusun ulang dengan Cross-Encoder MiniLM-L-6-v2.",
    )
    use_memory_ui = st.toggle(
        "💬 Conversational Memory",
        value=True,
        help="Menyertakan ringkasan 2 giliran percakapan terakhir agar chatbot mendukung tanya-jawab multi-turn.",
    )


# ==============================================================================
# AREA UTAMA: 2 TAB (TANYA JAWAB RAG & EVALUASI / ABLASI)
# ==============================================================================
tab_qa, tab_eval = st.tabs(["💬 Tanya Jawab Dokumen (RAG)", "📊 Evaluasi & Analisis Ablasi"])

with tab_qa:
    hdr_col1, hdr_col2 = st.columns([5, 1])
    with hdr_col1:
        st.subheader("💬 Eksplorasi Pengetahuan (Tanya Jawab Dokumen)")
    with hdr_col2:
        if st.session_state.chat_history and st.button("🗑️ Bersihkan Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if st.session_state.vector_store is None:
        st.info(
            "👈 Silakan unggah dokumen (PDF/DOCX/CSV/TXT) untuk otomatis di-learn, atau klik **'Learn File yang Belum Diproses'** jika file sudah tersedia di folder `data/`."
        )
    else:
        if not st.session_state.chat_history:
            st.caption("✨ Contoh pertanyaan cepat untuk dicoba:")
            sq1, sq2, sq3 = st.columns(3)
            with sq1:
                if st.button("📘 What is Operational Technology (OT)?", use_container_width=True):
                    st.session_state.pending_question = "What is Operational Technology (OT) according to NIST SP 800-82r3?"
            with sq2:
                if st.button("🔐 Security zones & conduits in IEC 62443?", use_container_width=True):
                    st.session_state.pending_question = "What are security zones and conduits in IEC 62443?"
            with sq3:
                if st.button("🛡️ ML intrusion detection challenges in ICS?", use_container_width=True):
                    st.session_state.pending_question = "What are the main challenges of applying machine learning-based intrusion detection in operational ICS plants?"

        for chat in st.session_state.chat_history:
            with st.chat_message(chat["role"]):
                if chat["role"] == "assistant" and "flan_answer" in chat and "qwen_answer" in chat:
                    render_dual_answers(chat["flan_answer"], chat["qwen_answer"])
                else:
                    st.markdown(chat["content"])
                render_sources(chat.get("sources"))

        typed_question = st.chat_input("Tanyakan sesuatu tentang OT/ICS Cybersecurity berdasarkan 20 dokumen...")
        user_question = typed_question or st.session_state.pending_question
        if st.session_state.pending_question:
            st.session_state.pending_question = None

        if user_question:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Mencari konteks relevan & menyusun jawaban (Flan-T5 + Qwen2.5-1.5B-Instruct)..."):
                    try:
                        clean_question = normalize_query(user_question)
                        retrieval_query = build_retrieval_query_with_memory(
                            clean_question, st.session_state.chat_history[:-1], use_memory_ui
                        )
                        reranker = load_reranker_model() if use_reranker_ui else None
                        relevant_results, best_score = retrieve_with_optional_rerank(
                            st.session_state.vector_store,
                            retrieval_query,
                            top_k=top_k,
                            distance_threshold=distance_threshold,
                            use_reranker=use_reranker_ui,
                            reranker=reranker,
                        )

                        if not relevant_results:
                            score_info = f" (Jarak L2 terdekat: {best_score:.2f} > batas {distance_threshold:.1f})" if best_score is not None else ""
                            answer = f"Pertanyaan ini tidak ditemukan atau tidak relevan dengan isi dokumen.{score_info}"
                            st.markdown(answer)
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": answer, "sources": []}
                            )
                        else:
                            flan_llm = load_llm_model()
                            qwen_llm = load_qwen_model()
                            context_text = build_context_with_citations(relevant_results)
                            mem_text = format_chat_memory(st.session_state.chat_history[:-1], max_turns=2) if use_memory_ui else ""
                            if mem_text:
                                context_text = f"[Conversation History]\n{mem_text}\n\n{context_text}"

                            formatted_prompt = format_rag_prompt(context_text, clean_question)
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
                    except Exception as exc:
                        err_msg = f"Terjadi kendala saat memproses pertanyaan: {exc}"
                        st.error(err_msg)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": err_msg, "sources": []}
                        )

with tab_eval:
    st.header("📊 Evaluasi Kuantitatif & Analisis Ablasi")
    st.markdown(
        """
Modul ini mengevaluasi performa sistem pada **20 pasang pertanyaan & ground truth** (`10 single_hop`, `5 multi_hop`, `5 out_of_domain`) 
menggunakan metrik **Retrieval (`Recall@K`, `Context Precision@K`)** dan **Generation (`Faithfulness`, `Answer Relevance`)**, serta membandingkan 
**Baseline LLM (Tanpa RAG)** vs **RAG Fixed-Size Chunking** vs **RAG Recursive Chunking** vs **RAG Recursive + Cross-Encoder Re-ranking**.
"""
    )

    eval_dataset = load_eval_dataset()
    if not eval_dataset:
        st.warning(f"Dataset evaluasi belum ditemukan di `{EVAL_DATASET_PATH}`.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Soal Uji", len(eval_dataset))
        c2.metric("Single-Hop", sum(1 for x in eval_dataset if x["category"] == "single_hop"))
        c3.metric("Multi-Hop", sum(1 for x in eval_dataset if x["category"] == "multi_hop"))
        c4.metric("Out-of-Domain", sum(1 for x in eval_dataset if x["category"] == "out_of_domain"))

        with st.expander("📋 Lihat 20 Soal Uji & Ground Truth (`testing/eval_dataset.json`)", expanded=False):
            df_ds = pd.DataFrame(
                [
                    {
                        "ID": item["id"],
                        "Kategori": item["category"],
                        "Pertanyaan": item["question"],
                        "Ground Truth": item["ground_truth"],
                        "Expected Sources": ", ".join(item.get("expected_sources", [])) or "-",
                    }
                    for item in eval_dataset
                ]
            )
            st.dataframe(df_ds, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("⚙️ Konfigurasi Eksperimen Ablasi")
        col_cfg1, col_cfg2 = st.columns(2)
        with col_cfg1:
            selected_configs = st.multiselect(
                "Pilih Konfigurasi untuk Dibandingkan",
                options=[
                    "Baseline LLM (Tanpa RAG)",
                    "RAG + Fixed-Size Chunking",
                    "RAG + Recursive Chunking",
                    "RAG + Recursive + Cross-Encoder Re-ranking",
                ],
                default=[
                    "Baseline LLM (Tanpa RAG)",
                    "RAG + Fixed-Size Chunking",
                    "RAG + Recursive Chunking",
                    "RAG + Recursive + Cross-Encoder Re-ranking",
                ],
            )
        with col_cfg2:
            model_choice = st.selectbox(
                "Model Generatif yang Dievaluasi",
                options=["Qwen/Qwen2.5-1.5B-Instruct", "google/flan-t5-base", "Keduanya"],
                index=0,
            )
            subset_mode = st.radio(
                "Cakupan Soal",
                options=["Semua 20 Soal", "Uji Cepat (6 Soal: 2+2+2)"],
                horizontal=True,
            )

        if st.button("🚀 Jalankan Evaluasi & Ablasi", type="primary"):
            if not selected_configs:
                st.error("Pilih minimal 1 konfigurasi.")
            else:
                run_ds = (
                    [x for x in eval_dataset if x["category"] == "single_hop"][:2]
                    + [x for x in eval_dataset if x["category"] == "multi_hop"][:2]
                    + [x for x in eval_dataset if x["category"] == "out_of_domain"][:2]
                    if subset_mode.startswith("Uji Cepat")
                    else eval_dataset
                )

                prog_bar = st.progress(0.0, text="Menyiapkan model & vector store...")

                def on_progress(done_n, total_n, msg):
                    prog_bar.progress(done_n / max(1, total_n), text=f"[{done_n}/{total_n}] {msg}")

                with st.spinner("Menjalankan eksperimen ablasi..."):
                    llm_models = {}
                    if model_choice in ("Qwen/Qwen2.5-1.5B-Instruct", "Keduanya"):
                        llm_models["Qwen2.5-1.5B-Instruct"] = load_qwen_model()
                    if model_choice in ("google/flan-t5-base", "Keduanya"):
                        llm_models["Flan-T5-Base"] = load_llm_model()

                    reranker = (
                        load_reranker_model()
                        if any("Cross-Encoder Re-ranking" in c for c in selected_configs)
                        else None
                    )
                    run_ablation_experiment(
                        dataset=run_ds,
                        configs=selected_configs,
                        llm_models=llm_models,
                        embeddings=load_embedding_model(),
                        reranker=reranker,
                        top_k=top_k,
                        distance_threshold=distance_threshold,
                        progress_callback=on_progress,
                    )
                st.success("Evaluasi selesai! Hasil disimpan ke `testing/ablation_results.json`.")

        existing_res = load_ablation_results()
        if existing_res and existing_res.get("summary"):
            st.divider()
            st.subheader("📈 Hasil Ringkasan Perbandingan & Ablasi")
            st.caption(
                f"Terakhir dijalankan: `{existing_res.get('generated_at')}` | "
                f"Top-K: `{existing_res.get('top_k')}` | L2 Threshold: `{existing_res.get('distance_threshold')}`"
            )

            df_sum = pd.DataFrame(existing_res["summary"])
            st.dataframe(df_sum, use_container_width=True, hide_index=True)

            chart_df = df_sum.copy()
            chart_df["Label"] = chart_df["Konfigurasi"] + " (" + chart_df["Model"] + ")"
            chart_cols = [
                c
                for c in ["Recall@3", "Context Precision@3", "Faithfulness (All)", "Answer Relevance (SemSim)", "OOD Refusal Acc"]
                if c in chart_df.columns
            ]
            st.bar_chart(chart_df.set_index("Label")[chart_cols].fillna(0.0))

            df_det = pd.DataFrame(existing_res["details"])
            if not df_det.empty:
                st.markdown("#### 🔍 Breakdown Per Kategori Soal")
                df_cat = (
                    df_det.groupby(["config", "model", "category"], as_index=False)
                    .agg(
                        Recall_at_3=("recall_at_k", "mean"),
                        Context_Precision_at_3=("context_precision_at_k", "mean"),
                        Faithfulness=("faithfulness", "mean"),
                        Answer_Relevance=("answer_relevance_sim", "mean"),
                        Token_F1=("token_f1", "mean"),
                        Avg_Latency_s=("latency_s", "mean"),
                    )
                    .round(4)
                )
                st.dataframe(df_cat, use_container_width=True, hide_index=True)

                with st.expander("📄 Lihat Detail Jawaban Per Soal"):
                    st.dataframe(
                        df_det[
                            [
                                "config",
                                "model",
                                "id",
                                "category",
                                "recall_at_k",
                                "context_precision_at_k",
                                "faithfulness",
                                "answer_relevance_sim",
                                "latency_s",
                                "answer",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button(
                        "⬇️ Unduh Ringkasan (CSV)",
                        data=df_sum.to_csv(index=False).encode("utf-8"),
                        file_name="ablation_summary.csv",
                        mime="text/csv",
                    )
                with col_dl2:
                    st.download_button(
                        "⬇️ Unduh Detail Lengkap (JSON)",
                        data=json.dumps(existing_res, indent=2, ensure_ascii=False).encode("utf-8"),
                        file_name="ablation_results.json",
                        mime="application/json",
                    )
        else:
            st.info("Belum ada hasil evaluasi tersimpan. Klik **'🚀 Jalankan Evaluasi & Ablasi'** di atas saat siap menguji.")
