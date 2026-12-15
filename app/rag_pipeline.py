"""
Modul RAG Pipeline & Transformer Models.
Menyediakan wrapper Generative Transformer (Flan-T5-Base, Qwen2.5-1.5B-Instruct),
Embedding Encoder (MiniLM-L12-v2), Cross-Encoder Re-ranker (ms-marco-MiniLM-L-6-v2),
Conversational Memory, serta Prompt Grounding dengan sitasi sumber dokumen.
"""

from typing import Any, List, Optional, Tuple

import torch
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

RAG_PROMPT_TEMPLATE = """Answer the question in 2-3 complete sentences based only on the following context. Include source citations in brackets such as [Source: filename.pdf]. If the context does not contain the answer, state that it is not mentioned.

Context:
{context}

Question: {question}
Answer:"""

BASELINE_NO_RAG_PROMPT = """Answer the following question in 2-3 complete sentences based on your general knowledge. If you are not sure or do not know the answer, state that you do not know.

Question: {question}
Answer:"""


class FlanT5LLM(LLM):
    """Wrapper LLM untuk model Seq2Seq Transformer (google/flan-t5-base)."""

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
        with torch.no_grad():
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
    """Wrapper LLM untuk model CausalLM Instruksi (Qwen/Qwen2.5-1.5B-Instruct)."""

    tokenizer: Any
    model: Any
    max_new_tokens: int = 256
    system_prompt: str = (
        "You are a precise document QA assistant. Answer strictly based on the provided context "
        "in 2-3 complete sentences and cite the source document filenames in brackets like [Source: filename.pdf]. "
        "If the context does not contain the answer, state that it is not mentioned."
    )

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
        sys_msg = kwargs.get("system_prompt", self.system_prompt)
        messages = [
            {"role": "system", "content": sys_msg},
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


def create_embedding_model():
    """Memuat Transformer Encoder multibahasa (384-dim)."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


def create_reranker_model():
    """Memuat Cross-Encoder Re-ranker untuk penyusunan ulang relevansi kandidat."""
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def create_flan_model():
    """Memuat google/flan-t5-base dalam mode evaluasi."""
    model_id = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    model.eval()
    return FlanT5LLM(tokenizer=tokenizer, model=model, max_new_tokens=256, temperature=0.2)


def create_qwen_model():
    """Memuat Qwen/Qwen2.5-1.5B-Instruct dalam mode evaluasi."""
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=model_dtype)
    model.to(device)
    model.eval()
    return QwenInstructLLM(tokenizer=tokenizer, model=model, max_new_tokens=256)


def normalize_query(query: str) -> str:
    """Membersihkan tanda kutip pembungkus dan spasi berlebih agar hasil retrieval konsisten."""
    cleaned = query.strip().strip("\"'“”‘’").strip()
    return " ".join(cleaned.split())


def build_context_with_citations(relevant_results: List[Tuple[Any, float]]) -> str:
    """Menyusun konteks dengan label nama file sumber agar LLM menyertakan sitasi pada jawaban."""
    blocks = []
    for doc, _ in relevant_results:
        src = doc.metadata.get("source", "Unknown")
        blocks.append(f"[Source: {src}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def format_chat_memory(chat_history: List[dict], max_turns: int = 2) -> str:
    """Mengambil riwayat percakapan terakhir untuk Conversational Memory (multi-turn context)."""
    if not chat_history:
        return ""
    recent = chat_history[-(max_turns * 2) :]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:350]}")
    return "\n".join(lines)


def build_retrieval_query_with_memory(clean_question: str, chat_history: List[dict], use_memory: bool) -> str:
    """Memperkaya query retrieval dengan pertanyaan sebelumnya jika pertanyaan saat ini singkat/lanjutan."""
    if not use_memory or not chat_history:
        return clean_question
    last_user = None
    for msg in reversed(chat_history):
        if msg.get("role") == "user" and msg.get("content") != clean_question:
            last_user = normalize_query(msg.get("content", ""))
            break
    if last_user and len(clean_question.split()) <= 6:
        return f"{last_user} {clean_question}"
    return clean_question


def retrieve_with_optional_rerank(
    vector_store,
    query: str,
    top_k: int,
    distance_threshold: float,
    use_reranker: bool = False,
    reranker=None,
) -> Tuple[List[Tuple[Any, float]], Optional[float]]:
    """
    Mengambil dokumen dari FAISS. Jika use_reranker=True, mengambil kandidat lebih banyak (max(10, top_k*3))
    lalu melakukan Cross-Encoder Re-ranking untuk memilih Top-K terbaik.
    """
    fetch_k = max(10, top_k * 3) if use_reranker else top_k
    results_with_scores = vector_store.similarity_search_with_score(query, k=fetch_k)
    best_score = float(results_with_scores[0][1]) if results_with_scores else None
    relevant = [(doc, float(sc)) for doc, sc in results_with_scores if float(sc) <= distance_threshold]

    if not relevant:
        return [], best_score

    if use_reranker and len(relevant) > 1 and reranker is not None:
        pairs = [(query, doc.page_content) for doc, _ in relevant]
        ce_scores = reranker.predict(pairs)
        ranked = sorted(
            zip(relevant, ce_scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:top_k]
        reranked_results = []
        for (doc, l2_sc), ce_sc in ranked:
            doc.metadata["rerank_score"] = float(ce_sc)
            reranked_results.append((doc, l2_sc))
        return reranked_results, best_score

    return relevant[:top_k], best_score


def format_rag_prompt(context_text: str, question: str) -> str:
    prompt = PromptTemplate(template=RAG_PROMPT_TEMPLATE, input_variables=["context", "question"])
    return prompt.format(context=context_text, question=question)


def format_baseline_prompt(question: str) -> str:
    prompt = PromptTemplate(template=BASELINE_NO_RAG_PROMPT, input_variables=["question"])
    return prompt.format(question=question)
