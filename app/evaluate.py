"""
Modul Evaluasi Kuantitatif & Analisis Ablasi (Level Magister).
Menghitung metrik Retrieval (Recall@K, Context Precision@K) dan Generation
(Faithfulness, Answer Relevance, OOD Refusal Accuracy, Token F1) serta
membandingkan 4 konfigurasi ablasi.
"""

import json
import os
import re
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ingest import TESTING_DIR, ensure_vector_store_for_strategy
from rag_pipeline import (
    QwenInstructLLM,
    build_context_with_citations,
    format_baseline_prompt,
    format_rag_prompt,
    normalize_query,
    retrieve_with_optional_rerank,
)

EVAL_DATASET_PATH = os.path.join(TESTING_DIR, "eval_dataset.json")
ABLATION_RESULTS_PATH = os.path.join(TESTING_DIR, "ablation_results.json")

REFUSAL_PATTERNS = [
    "not mentioned",
    "does not contain",
    "do not contain",
    "does not provide",
    "do not provide",
    "not provided",
    "no information",
    "cannot answer",
    "i do not know",
    "do not know",
    "tidak ditemukan",
    "tidak relevan",
    "tidak membahas",
    "tidak disebutkan",
    "tidak tersedia",
]


def is_refusal_response(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in REFUSAL_PATTERNS)


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), 0.0, 1.0))


def compute_recall_at_k(retrieved_sources: List[str], expected_sources: List[str], k: int = 3) -> Optional[float]:
    """Proporsi dokumen target yang berhasil terambil pada Top-K (khusus single_hop & multi_hop)."""
    if not expected_sources:
        return None
    top_sources = set(retrieved_sources[:k])
    expected_set = set(expected_sources)
    hits = len(top_sources.intersection(expected_set))
    return hits / len(expected_set)


def compute_context_precision_at_k(retrieved_sources: List[str], expected_sources: List[str], k: int = 3) -> Optional[float]:
    """Average Precision@K untuk menilai apakah dokumen relevan berada pada peringkat teratas Top-K."""
    if not expected_sources:
        return None
    expected_set = set(expected_sources)
    rels = [1 if s in expected_set else 0 for s in retrieved_sources[:k]]
    total_rel = sum(rels)
    if total_rel == 0:
        return 0.0
    prec_sum = 0.0
    cum_rel = 0
    for idx, rel in enumerate(rels, start=1):
        if rel == 1:
            cum_rel += 1
            prec_sum += cum_rel / idx
    return prec_sum / total_rel


def compute_faithfulness(
    answer: str,
    retrieved_contexts: List[str],
    category: str,
    is_rejected: bool,
    embeddings_model,
    sim_threshold: float = 0.42,
) -> float:
    """
    Mengukur kepatuhan jawaban terhadap konteks (bebas halusinasi).
    - Untuk out_of_domain: 1.0 jika sistem menolak/mengakui tidak tahu, 0.0 jika mengarang.
    - Untuk in-domain: proporsi kalimat klaim dalam jawaban yang didukung oleh retrieved_contexts.
    """
    if category == "out_of_domain":
        return 1.0 if (is_rejected or is_refusal_response(answer)) else 0.0

    if is_rejected or not retrieved_contexts or not answer.strip():
        return 0.0

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.strip()) >= 12]
    if not sentences:
        sentences = [answer.strip()]

    ctx_vecs = np.array(embeddings_model.embed_documents(retrieved_contexts))
    sent_vecs = np.array(embeddings_model.embed_documents(sentences))

    supported = 0
    for sv in sent_vecs:
        max_sim = max(cosine_sim(sv, cv) for cv in ctx_vecs)
        if max_sim >= sim_threshold:
            supported += 1
    return supported / len(sentences)


def compute_token_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"\w+", pred.lower())
    r_toks = re.findall(r"\w+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    common: Dict[str, int] = {}
    for t in p_toks:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in r_toks:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def compute_answer_relevance(answer: str, ground_truth: str, embeddings_model) -> Dict[str, float]:
    """Mengukur relevansi jawaban terhadap ground truth (Semantic Similarity + Token F1)."""
    if not answer.strip() or not ground_truth.strip():
        return {"semantic_sim": 0.0, "token_f1": 0.0}
    vecs = embeddings_model.embed_documents([answer, ground_truth])
    sem = cosine_sim(np.array(vecs[0]), np.array(vecs[1]))
    f1 = compute_token_f1(answer, ground_truth)
    return {"semantic_sim": sem, "token_f1": f1}


def load_eval_dataset() -> List[dict]:
    if os.path.exists(EVAL_DATASET_PATH):
        with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_ablation_results() -> Optional[dict]:
    if os.path.exists(ABLATION_RESULTS_PATH):
        try:
            with open(ABLATION_RESULTS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
    return None


def save_ablation_results(payload: dict) -> None:
    os.makedirs(TESTING_DIR, exist_ok=True)
    with open(ABLATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def run_ablation_experiment(
    dataset: List[dict],
    configs: List[str],
    llm_models: dict,
    embeddings,
    reranker=None,
    top_k: int = 3,
    distance_threshold: float = 28.0,
    progress_callback=None,
) -> dict:
    """
    Menjalankan evaluasi & ablasi pada dataset uji untuk membandingkan konfigurasi RAG dan Baseline LLM.
    """
    vector_stores = {}
    if any(c in configs for c in ("RAG + Recursive Chunking", "RAG + Recursive + Cross-Encoder Re-ranking")):
        vector_stores["recursive"] = ensure_vector_store_for_strategy("recursive", embeddings)
    if "RAG + Fixed-Size Chunking" in configs:
        vector_stores["fixed"] = ensure_vector_store_for_strategy("fixed", embeddings)

    total_steps = len(configs) * len(dataset) * len(llm_models)
    step_idx = 0
    detailed_rows = []

    for cfg in configs:
        is_rag = cfg != "Baseline LLM (Tanpa RAG)"
        use_rerank = "Cross-Encoder Re-ranking" in cfg
        vs_key = "fixed" if "Fixed-Size" in cfg else "recursive"
        vs = vector_stores.get(vs_key) if is_rag else None

        for item in dataset:
            qid = item["id"]
            cat = item["category"]
            q_raw = item["question"]
            gt = item["ground_truth"]
            exp_sources = item.get("expected_sources", [])
            q_clean = normalize_query(q_raw)

            retrieved_sources = []
            retrieved_contexts = []
            l2_scores = []
            is_rejected = False
            recall_k = None
            ctx_prec_k = None
            relevant = []

            if is_rag and vs is not None:
                relevant, best_sc = retrieve_with_optional_rerank(
                    vs,
                    q_clean,
                    top_k=top_k,
                    distance_threshold=distance_threshold,
                    use_reranker=use_rerank,
                    reranker=reranker,
                )
                l2_scores = (
                    [round(sc, 2) for _, sc in relevant]
                    if relevant
                    else ([round(best_sc, 2)] if best_sc is not None else [])
                )
                retrieved_sources = [doc.metadata.get("source", "Unknown") for doc, _ in relevant]
                retrieved_contexts = [doc.page_content for doc, _ in relevant]
                is_rejected = len(relevant) == 0
                recall_k = compute_recall_at_k(retrieved_sources, exp_sources, k=top_k)
                ctx_prec_k = compute_context_precision_at_k(retrieved_sources, exp_sources, k=top_k)

            for m_name, llm in llm_models.items():
                t0 = time.time()
                try:
                    if not is_rag:
                        formatted = format_baseline_prompt(q_clean)
                        if isinstance(llm, QwenInstructLLM):
                            ans = llm.invoke(
                                formatted,
                                system_prompt="You are a helpful assistant. Answer concisely in 2-3 sentences. If unsure, state that you do not know.",
                            )
                        else:
                            ans = llm.invoke(formatted)
                    else:
                        if is_rejected:
                            best_val = l2_scores[0] if l2_scores else 0.0
                            ans = (
                                f"Pertanyaan ini tidak ditemukan atau tidak relevan dengan isi dokumen. "
                                f"(Jarak L2 terdekat: {best_val:.2f} > batas {distance_threshold:.1f})"
                            )
                        else:
                            ctx_text = build_context_with_citations(relevant)
                            formatted = format_rag_prompt(ctx_text, q_clean)
                            ans = llm.invoke(formatted)
                except Exception as exc:
                    ans = f"[Error during generation: {exc}]"
                latency = round(time.time() - t0, 2)

                faith = compute_faithfulness(ans, retrieved_contexts, cat, is_rejected, embeddings)
                rel_scores = compute_answer_relevance(ans, gt, embeddings)

                detailed_rows.append(
                    {
                        "config": cfg,
                        "model": m_name,
                        "id": qid,
                        "category": cat,
                        "question": q_raw,
                        "expected_sources": exp_sources,
                        "retrieved_sources": retrieved_sources,
                        "l2_scores": l2_scores,
                        "is_rejected": is_rejected,
                        "recall_at_k": recall_k,
                        "context_precision_at_k": ctx_prec_k,
                        "faithfulness": round(faith, 4),
                        "answer_relevance_sim": round(rel_scores["semantic_sim"], 4),
                        "token_f1": round(rel_scores["token_f1"], 4),
                        "latency_s": latency,
                        "answer": ans,
                    }
                )
                step_idx += 1
                if progress_callback is not None:
                    progress_callback(step_idx, total_steps, f"{cfg} | {m_name} | {qid}")

    summary_rows = []
    df = pd.DataFrame(detailed_rows)
    if not df.empty:
        for (cfg, m_name), grp in df.groupby(["config", "model"], sort=False):
            in_doc = grp[grp["category"].isin(["single_hop", "multi_hop"])]
            ood = grp[grp["category"] == "out_of_domain"]
            summary_rows.append(
                {
                    "Konfigurasi": cfg,
                    "Model": m_name,
                    "Recall@3": round(in_doc["recall_at_k"].dropna().mean(), 4)
                    if not in_doc["recall_at_k"].dropna().empty
                    else None,
                    "Context Precision@3": round(in_doc["context_precision_at_k"].dropna().mean(), 4)
                    if not in_doc["context_precision_at_k"].dropna().empty
                    else None,
                    "Faithfulness (All)": round(grp["faithfulness"].mean(), 4),
                    "Answer Relevance (SemSim)": round(in_doc["answer_relevance_sim"].mean(), 4)
                    if not in_doc.empty
                    else 0.0,
                    "Token F1": round(in_doc["token_f1"].mean(), 4) if not in_doc.empty else 0.0,
                    "OOD Refusal Acc": round(ood["faithfulness"].mean(), 4) if not ood.empty else None,
                    "Avg Latency (s)": round(grp["latency_s"].mean(), 2),
                }
            )

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "top_k": top_k,
        "distance_threshold": distance_threshold,
        "summary": summary_rows,
        "details": detailed_rows,
    }
    save_ablation_results(payload)
    return payload
