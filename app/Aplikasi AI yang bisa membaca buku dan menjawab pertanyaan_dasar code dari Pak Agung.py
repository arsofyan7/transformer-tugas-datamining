streamlit==1.32.0
langchain==0.1.11
langchain-community==0.0.27
sentence-transformers==2.5.1
transformers==4.38.2
torch==2.2.1
faiss-cpu==1.8.0
pypdf==4.1.0
docx2txt==0.8
pip install -r requirements.txt
import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ==============================================================================
# KONFIGURASI HALAMAN WEB (STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="AI Document Q&A (Transformer RAG)",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)")
st.markdown("""
**Modul Praktikum Kecerdasan Buatan**  
Sistem ini menggunakan arsitektur **Transformer Encoder** (*MiniLM*) untuk pencarian semantik 
dan **Transformer Encoder-Decoder** (*Flan-T5*) untuk generasi jawaban berdasarkan dokumen.
""")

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
    
    # Membuat pipeline Hugging Face untuk text-to-text generation
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_length=512,
        temperature=0.2,  # Rendah agar jawaban fokus pada fakta di dokumen (mengurangi halusinasi)
        do_sample=True
    )
    return HuggingFacePipeline(pipeline=pipe)

# ==============================================================================
# FUNGSI PEMROSESAN DOKUMEN (PDF, WORD, TXT)
# ==============================================================================
def process_uploaded_files(uploaded_files):
    """
    Membaca berbagai format file, mengekstrak teks, dan memecahnya menjadi chunks.
    """
    all_documents = []
    
    for uploaded_file in uploaded_files:
        # Menyimpan file upload sementara ke disk agar bisa dibaca oleh Loader
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            # Memilih Loader berdasarkan ekstensi file
            if file_extension == ".pdf":
                loader = PyPDFLoader(tmp_file_path)
            elif file_extension == ".docx":
                loader = Docx2txtLoader(tmp_file_path)
            elif file_extension == ".txt":
                loader = TextLoader(tmp_file_path, encoding="utf-8")
            else:
                st.warning(f"Format file {uploaded_file.name} tidak didukung.")
                continue
            
            docs = loader.load()
            # Menambahkan metadata nama file asli
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
            all_documents.extend(docs)
            
        finally:
            # Menghapus file sementara
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

    # Memecah dokumen menjadi potongan kecil (Chunking)
    # Chunk size 500 karakter dengan overlap 100 karakter agar konteks kalimat tidak terputus
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(all_documents)
    return chunks

# ==============================================================================
# ANTARMUKA PENGGUNA (SIDEBAR & MAIN AREA)
# ==============================================================================
with st.sidebar:
    st.header("1. Unggah Data Training")
    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    
    process_btn = st.button("Proses & Latih Pengetahuan AI", type="primary")

    st.divider()
    st.markdown("### Parameter Teknis")
    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)", 
        min_value=1, max_value=5, value=3,
        help="Jumlah paragraf paling relevan yang diambil dari Vector DB untuk dibaca oleh LLM."
    )

# Inisialisasi Session State untuk menyimpan Vector Store dan Riwayat Chat
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Proses saat tombol ditekan
if process_btn:
    if not uploaded_files:
        st.sidebar.error("Silakan unggah minimal satu dokumen terlebih dahulu.")
    else:
        with st.spinner("Membaca dokumen, membuat chunks, dan menghitung vektor embedding..."):
            chunks = process_uploaded_files(uploaded_files)
            embeddings = load_embedding_model()
            
            # Membuat Vector Database menggunakan FAISS
            st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
            st.sidebar.success(f"Berhasil memproses {len(chunks)} potongan teks dari {len(uploaded_files)} dokumen!")

# Area Utama: Tanya Jawab
st.header("2. Ajukan Pertanyaan ke Dokumen")

if st.session_state.vector_store is None:
    st.info("👈 Silakan unggah dokumen (PDF/Word/TXT) dan klik **'Proses & Latih Pengetahuan AI'** pada panel di sebelah kiri untuk memulai.")
else:
    # Menampilkan riwayat percakapan
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if "sources" in chat:
                with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                    for idx, src in enumerate(chat["sources"]):
                        st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}`):")
                        st.caption(src.page_content)

    # Input pertanyaan pengguna
    user_question = st.chat_input("Tanyakan sesuatu berdasarkan isi dokumen Anda...")

    if user_question:
        # Tampilkan pertanyaan pengguna di layar
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Proses pencarian jawaban oleh AI
        with st.chat_message("assistant"):
            with st.spinner("Mencari konteks relevan & menyusun jawaban..."):
                llm = load_llm_model()
                
                # Template Prompt untuk mengarahkan perilaku Transformer LLM
                prompt_template = """Gunakan potongan konteks berikut untuk menjawab pertanyaan di akhir. 
Jika jawaban tidak ada di dalam konteks, katakan bahwa informasi tidak ditemukan di dokumen. Jangan mengarang jawaban.

Konteks:
{context}

Pertanyaan: {question}
Jawaban:"""
                PROMPT = PromptTemplate(
                    template=prompt_template, input_variables=["context", "question"]
                )

                # Menggabungkan Retriever (FAISS) dan Generator (Flan-T5)
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=st.session_state.vector_store.as_retriever(search_kwargs={"k": top_k}),
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": PROMPT}
                )

                response = qa_chain.invoke({"query": user_question})
                answer = response["result"]
                source_docs = response["source_documents"]

                st.markdown(answer)
                
                # Menampilkan transparansi konteks yang diambil (Sangat baik untuk pembelajaran)
                with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                    for idx, src in enumerate(source_docs):
                        st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}`):")
                        st.caption(src.page_content)

                # Simpan ke riwayat
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": source_docs
                })
streamlit run app.py