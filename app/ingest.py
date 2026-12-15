"""
Modul Ingestion & Indexing (Retrieval Pipeline).
Menangani ekstraksi teks multi-format (PDF, DOCX, CSV, TXT), dua strategi chunking
(Recursive vs Fixed-Size), serta penyimpanan inkremental ke FAISS Vector Database.
"""

import hashlib
import json
import os
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
TESTING_DIR = os.path.join(BASE_DIR, "testing")
INDEX_DIR_RECURSIVE = os.path.join(DATA_DIR, ".knowledge_base")
INDEX_DIR_FIXED = os.path.join(DATA_DIR, ".knowledge_base_fixed")
SUPPORTED_EXTS = {".pdf", ".docx", ".csv", ".txt"}


def get_index_dir(chunk_strategy: str) -> str:
    return INDEX_DIR_FIXED if chunk_strategy == "fixed" else INDEX_DIR_RECURSIVE


def compute_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(index_dir: str = INDEX_DIR_RECURSIVE) -> dict:
    mpath = os.path.join(index_dir, "learned_manifest.json")
    if os.path.exists(mpath):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_manifest(manifest: dict, index_dir: str = INDEX_DIR_RECURSIVE) -> None:
    os.makedirs(index_dir, exist_ok=True)
    mpath = os.path.join(index_dir, "learned_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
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


def build_text_splitter(
    chunk_strategy: str = "recursive",
    chunk_size: int = 900,
    chunk_overlap: int = 150,
):
    """Memilih strategi chunking: 'recursive' (menjaga batas paragraf/kalimat) atau 'fixed' (potong kaku)."""
    if chunk_strategy == "fixed":
        return CharacterTextSplitter(
            separator="",
            chunk_size=chunk_size,
            chunk_overlap=0,
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )


def extract_chunks_from_path(
    file_path: str,
    source_name: str,
    chunk_strategy: str = "recursive",
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List:
    """Mengekstrak teks dari PDF/DOCX/CSV/TXT dan memecahnya menjadi chunks dengan penanganan error aman."""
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

    try:
        docs = loader.load()
    except Exception:
        return []

    for doc in docs:
        doc.metadata["source"] = source_name

    splitter = build_text_splitter(
        chunk_strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def load_persisted_vector_store(embeddings, index_dir: str = INDEX_DIR_RECURSIVE):
    faiss_file = os.path.join(index_dir, "index.faiss")
    if os.path.exists(faiss_file):
        try:
            return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
        except Exception:
            return None
    return None


def learn_specific_files(
    filenames: List[str],
    manifest: dict,
    embeddings,
    vector_store=None,
    index_dir: str = INDEX_DIR_RECURSIVE,
    chunk_strategy: str = "recursive",
) -> Tuple[Optional[FAISS], int, int, List[str]]:
    """Mengekstrak, meng-embed, dan menggabungkan file baru ke FAISS knowledge base secara inkremental."""
    learned_count = 0
    total_chunks = 0
    empty_files = []

    for fname in filenames:
        full_path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(full_path):
            continue
        chunks = extract_chunks_from_path(full_path, fname, chunk_strategy=chunk_strategy)
        if not chunks:
            empty_files.append(fname)
            continue

        if vector_store is None:
            vector_store = FAISS.from_documents(chunks, embeddings)
        else:
            vector_store.add_documents(chunks)

        manifest[fname] = {
            "hash": compute_file_hash(full_path),
            "size_kb": round(os.path.getsize(full_path) / 1024.0, 1),
            "chunks": len(chunks),
            "chunk_strategy": chunk_strategy,
            "learned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        learned_count += 1
        total_chunks += len(chunks)

    if learned_count > 0 and vector_store is not None:
        os.makedirs(index_dir, exist_ok=True)
        vector_store.save_local(index_dir)
        save_manifest(manifest, index_dir=index_dir)

    return vector_store, learned_count, total_chunks, empty_files


def ensure_vector_store_for_strategy(chunk_strategy: str, embeddings):
    """Memuat vector store untuk strategi tertentu; jika belum ada, bangun otomatis dari folder data/."""
    idx_dir = get_index_dir(chunk_strategy)
    vs = load_persisted_vector_store(embeddings, idx_dir)
    if vs is not None:
        return vs
    data_files = list_data_files()
    if not data_files:
        return None
    manifest: Dict = {}
    vs, _, _, _ = learn_specific_files(
        data_files,
        manifest,
        embeddings=embeddings,
        vector_store=None,
        index_dir=idx_dir,
        chunk_strategy=chunk_strategy,
    )
    return vs
