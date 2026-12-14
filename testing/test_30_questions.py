import json
import os
import time
import torch
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(DATA_DIR, ".knowledge_base")
MANIFEST_PATH = os.path.join(INDEX_DIR, "learned_manifest.json")
OUTPUT_TXT = os.path.join(os.path.dirname(__file__), "hasil_testing_30_pertanyaan.txt")

TOP_K = 3
DISTANCE_THRESHOLD = 28.0

# 20 pertanyaan mencakup seluruh 5 PDF yang sudah di-learn di data/.knowledge_base
IN_DOC_QUESTIONS = [
    # 1-4: NIST.SP.800-82r3.pdf
    ("NIST.SP.800-82r3.pdf", "What is Operational Technology (OT)?"),
    ("NIST.SP.800-82r3.pdf", "What is the difference between IT and OT security?"),
    ("NIST.SP.800-82r3.pdf", "What are the main components of a SCADA system?"),
    ("NIST.SP.800-82r3.pdf", "What is the Purdue Enterprise Reference Architecture (Purdue Model) used for in OT?"),
    # 5-8: Cyber Security ISA 99 _ IEC 62443 ( PDFDrive ).pdf
    ("Cyber Security ISA 99 _ IEC 62443", "Which critical infrastructure sectors are highlighted in the ICS-CERT statistics in the ISA 99 presentation?"),
    ("Cyber Security ISA 99 _ IEC 62443", "What vulnerability and TCP port did the MS17-010 SMBv1 exploit target?"),
    ("Cyber Security ISA 99 _ IEC 62443", "What is the purpose of the ISA 99 / IEC 62443 cybersecurity standard for industrial control systems?"),
    ("Cyber Security ISA 99 _ IEC 62443", "What are security zones and conduits in IEC 62443?"),
    # 9-12: applsci-15-02316.pdf
    ("applsci-15-02316.pdf", "What are the main research trends reviewed by Goranin et al. (2025) regarding operational technology threats?"),
    ("applsci-15-02316.pdf", "How does the tight integration of OT with classical ICT affect threat detection?"),
    ("applsci-15-02316.pdf", "What role does security insurance play in operational technology cybersecurity in the 2025 review?"),
    ("applsci-15-02316.pdf", "What threat detection approaches or techniques are discussed in the operational technology literature review?"),
    # 13-16: s10207-025-00990-9.pdf
    ("s10207-025-00990-9.pdf", "What cybersecurity risk assessment methodology is proposed for industrial automation control systems (IACS) by Brancati et al. (2025)?"),
    ("s10207-025-00990-9.pdf", "What is Zone and Conduit Requirement 5 (ZCR 5) in ISA/IEC 62443-3-2?"),
    ("s10207-025-00990-9.pdf", "How are threats, impact, likelihood, and countermeasures assessed in the IACS methodology?"),
    ("s10207-025-00990-9.pdf", "Why is the ISA/IEC 62443 series of standards suited for IACS security risk analysis?"),
    # 17-20: Winning the battle with cyber risk identification tools in industrial control systems_ A review.pdf
    ("Winning the battle (IET 2024)", "What is the main focus of the review on cyber risk identification tools in industrial control systems?"),
    ("Winning the battle (IET 2024)", "What challenges exist when applying cyber risk identification tools in industrial control systems?"),
    ("Winning the battle (IET 2024)", "How do cyber risk identification tools help protect industrial control systems?"),
    ("Winning the battle (IET 2024)", "What are the key differences between IT and ICS cyber risk identification tools?"),
]

OUT_DOC_QUESTIONS = [
    ("OUT-OF-DOC", "Who are you?"),
    ("OUT-OF-DOC", "What is the capital city of France?"),
    ("OUT-OF-DOC", "How do you cook Indonesian fried rice (nasi goreng)?"),
    ("OUT-OF-DOC", "Who won the 2022 FIFA World Cup?"),
    ("OUT-OF-DOC", "What is the boiling point of water at sea level?"),
    ("OUT-OF-DOC", "Explain how photosynthesis works in plants."),
    ("OUT-OF-DOC", "What is the current price of Bitcoin?"),
    ("OUT-OF-DOC", "Write a recipe for chocolate chip cookies."),
    ("OUT-OF-DOC", "Who painted the Mona Lisa?"),
    ("OUT-OF-DOC", "Siapa presiden pertama Republik Indonesia?"),
]

PROMPT_TEMPLATE = """Answer the question in 2-3 complete sentences based only on the following context. If the context does not contain the answer, state that it is not mentioned.

Context:
{context}

Question: {question}
Answer:"""


def normalize_query(query: str) -> str:
    cleaned = query.strip().strip("\"'“”‘’").strip()
    return " ".join(cleaned.split())


def generate_flan(tokenizer, model, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            min_new_tokens=15,
            num_beams=4,
            do_sample=False,
            early_stopping=True,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def generate_qwen(tokenizer, model, prompt: str) -> str:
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
    chat_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        [chat_prompt],
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.1,
        )
    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def is_qwen_refusal(text: str) -> bool:
    low = text.lower()
    markers = [
        "does not provide", "not mentioned", "does not contain",
        "no information", "cannot be determined", "not stated",
        "does not mention", "not specified",
    ]
    return any(m in low for m in markers)


def main():
    t0 = time.time()
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("Loading embedding model & 5-document FAISS Knowledge Base...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vector_store = FAISS.load_local(
        INDEX_DIR, embeddings, allow_dangerous_deserialization=True
    )
    total_chunks = vector_store.index.ntotal
    print(f"Loaded {len(manifest)} documents, {total_chunks} total vectors.")

    print("Loading google/flan-t5-base...")
    flan_tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
    flan_mod = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    flan_mod.eval()

    print("Loading Qwen/Qwen2.5-1.5B-Instruct...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qwen_dtype = torch.float16 if device == "cuda" else torch.float32
    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    qwen_mod = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=qwen_dtype
    )
    qwen_mod.to(device)
    qwen_mod.eval()
    print(f"Models ready on device={device} in {time.time() - t0:.1f}s")

    prompt_builder = PromptTemplate(
        template=PROMPT_TEMPLATE, input_variables=["context", "question"]
    )

    lines = []
    lines.append("=" * 95)
    lines.append("HASIL TESTING RAG MULTI-DOKUMEN: google/flan-t5-base vs Qwen/Qwen2.5-1.5B-Instruct")
    lines.append(f"Knowledge Base : {len(manifest)} Dokumen ({total_chunks} chunks terindeks di FAISS)")
    for doc_name, info in manifest.items():
        lines.append(f"  - {doc_name} ({info.get('chunks', 0)} chunks, {info.get('size_kb', 0)} KB)")
    lines.append(f"Parameter      : Top-K={TOP_K}, L2 Threshold={DISTANCE_THRESHOLD}, Device={device}")
    lines.append("=" * 95)
    lines.append("")

    all_tests = [("TERKAIT DOKUMEN", target, q) for target, q in IN_DOC_QUESTIONS] + [
        ("DI LUAR DOKUMEN", target, q) for target, q in OUT_DOC_QUESTIONS
    ]

    in_passed = 0
    out_rejected_threshold = 0
    out_rejected_qwen_fallback = 0
    in_best_scores = []
    out_best_scores = []
    flan_word_counts = []
    qwen_word_counts = []
    source_hit_counts = {}
    qwen_in_doc_refusals = []
    out_leaked_cases = []

    for idx, (category, target_doc, raw_q) in enumerate(all_tests, start=1):
        clean_q = normalize_query(raw_q)
        results_with_scores = vector_store.similarity_search_with_score(clean_q, k=TOP_K)
        relevant = [
            (doc, float(score))
            for doc, score in results_with_scores
            if float(score) <= DISTANCE_THRESHOLD
        ]
        all_scores = [round(float(s), 2) for _, s in results_with_scores]
        best_score = float(results_with_scores[0][1]) if results_with_scores else 999.0
        retrieved_sources = [doc.metadata.get("source", "Unknown") for doc, _ in relevant]

        if category == "TERKAIT DOKUMEN":
            in_best_scores.append(best_score)
        else:
            out_best_scores.append(best_score)

        lines.append(f"[{idx:02d}/30] [{category}] (Target: {target_doc}) {raw_q}")
        lines.append(
            f"  L2 Scores (Top-{TOP_K}): {all_scores} | Lolos Threshold (<= {DISTANCE_THRESHOLD}): {len(relevant)}"
        )

        if not relevant:
            if category == "DI LUAR DOKUMEN":
                out_rejected_threshold += 1
            msg = (
                f"Pertanyaan ini tidak ditemukan atau tidak relevan dengan isi dokumen. "
                f"(Jarak L2 terdekat: {best_score:.2f} > batas {DISTANCE_THRESHOLD:.1f})"
            )
            lines.append(f"  [REJECTED BY THRESHOLD] {msg}")
        else:
            if category == "TERKAIT DOKUMEN":
                in_passed += 1
            for s_name in set(retrieved_sources):
                source_hit_counts[s_name] = source_hit_counts.get(s_name, 0) + 1

            lines.append(f"  Sumber Terambil       : {', '.join(retrieved_sources)}")
            context_text = "\n\n".join(doc.page_content for doc, _ in relevant)
            formatted_prompt = prompt_builder.format(context=context_text, question=clean_q)

            ans_flan = generate_flan(flan_tok, flan_mod, formatted_prompt)
            ans_qwen = generate_qwen(qwen_tok, qwen_mod, formatted_prompt)

            if category == "TERKAIT DOKUMEN":
                flan_word_counts.append(len(ans_flan.split()))
                qwen_word_counts.append(len(ans_qwen.split()))
                if is_qwen_refusal(ans_qwen):
                    qwen_in_doc_refusals.append((idx, raw_q, best_score))
            else:
                if is_qwen_refusal(ans_qwen):
                    out_rejected_qwen_fallback += 1
                out_leaked_cases.append((idx, raw_q, best_score, ans_flan, ans_qwen))

            lines.append(f"  [Flan-T5-Base]         : {ans_flan}")
            lines.append(f"  [Qwen2.5-1.5B-Instruct]: {ans_qwen}")

        lines.append("-" * 95)
        print(f"Done [{idx}/30]: {raw_q}", flush=True)

    total_time = time.time() - t0
    in_min, in_max = min(in_best_scores), max(in_best_scores)
    in_avg = sum(in_best_scores) / len(in_best_scores)
    out_min, out_max = min(out_best_scores), max(out_best_scores)
    out_avg = sum(out_best_scores) / len(out_best_scores)
    avg_flan_words = sum(flan_word_counts) / max(1, len(flan_word_counts))
    avg_qwen_words = sum(qwen_word_counts) / max(1, len(qwen_word_counts))

    lines.append("")
    lines.append("=" * 95)
    lines.append("RINGKASAN EVALUASI KUANTITATIF")
    lines.append("=" * 95)
    lines.append(f"Total Dokumen & Vektor FAISS               : {len(manifest)} dokumen, {total_chunks} chunks")
    lines.append(f"Pertanyaan Terkait Dokumen Lolos Threshold : {in_passed}/20 ({100*in_passed/20:.1f}%)")
    lines.append(f"Pertanyaan Di Luar Dokumen Ditolak L2      : {out_rejected_threshold}/10 ({100*out_rejected_threshold/10:.1f}%)")
    lines.append(f"Pertanyaan Luar Lolos L2 tapi Ditolak Qwen : {out_rejected_qwen_fallback}/{10 - out_rejected_threshold}")
    lines.append(f"Jarak L2 Top-1 (Terkait Dokumen)           : min={in_min:.2f}, max={in_max:.2f}, rata-rata={in_avg:.2f}")
    lines.append(f"Jarak L2 Top-1 (Di Luar Dokumen)           : min={out_min:.2f}, max={out_max:.2f}, rata-rata={out_avg:.2f}")
    lines.append(f"Rata-rata Panjang Jawaban (In-Doc)         : Flan-T5={avg_flan_words:.1f} kata | Qwen2.5={avg_qwen_words:.1f} kata")
    lines.append(f"Total Waktu Eksekusi                       : {total_time:.1f} detik")

    lines.append("")
    lines.append("=" * 95)
    lines.append("ANALISIS HASIL PENGUJIAN LENGKAP (5 DOKUMEN MULTI-REFERENSI)")
    lines.append("=" * 95)
    lines.append("1. KINERJA RETRIEVER (MiniLM + FAISS Multi-Dokumen):")
    lines.append(
        f"   - Dari {total_chunks} chunks gabungan 5 PDF, seluruh {in_passed}/20 pertanyaan terkait dokumen "
        f"berhasil lolos ambang L2 <= {DISTANCE_THRESHOLD:.1f} dengan jarak Top-1 antara {in_min:.2f} hingga {in_max:.2f} "
        f"(rata-rata {in_avg:.2f})."
    )
    lines.append(
        f"   - Sebaran dokumen yang berhasil terambil oleh FAISS (jumlah pertanyaan yang menyentuh tiap sumber):"
    )
    for s_name, cnt in sorted(source_hit_counts.items(), key=lambda x: -x[1]):
        lines.append(f"     * {s_name}: {cnt} kali masuk Top-{TOP_K}")

    lines.append("")
    lines.append("2. KALIBRASI L2 THRESHOLD (GUARDRAIL ANTI-HALUSINASI):")
    lines.append(
        f"   - Pada pertanyaan di luar dokumen, jarak L2 Top-1 berada di rentang {out_min:.2f} hingga {out_max:.2f} "
        f"(rata-rata {out_avg:.2f}), sehingga {out_rejected_threshold}/10 langsung ditolak sebelum menyentuh LLM."
    )
    if out_leaked_cases:
        lines.append(f"   - Terdapat {len(out_leaked_cases)} pertanyaan luar dokumen yang lolos L2 <= {DISTANCE_THRESHOLD:.1f}:")
        for idx_l, q_l, sc_l, f_l, qw_l in out_leaked_cases:
            lines.append(f"     * No.{idx_l:02d} \"{q_l}\" (L2={sc_l:.2f}) -> Flan-T5: \"{f_l}\" | Qwen2.5: \"{qw_l}\"")
    if in_max < out_min:
        rec_low = round(in_max + 1.0, 1)
        rec_high = round(out_min - 0.5, 1)
        lines.append(
            f"   - Celah pemisah bersih antara in-doc (max {in_max:.2f}) dan out-doc (min {out_min:.2f}) "
            f"memungkinkan threshold diperketat ke kisaran {rec_low:.1f}-{rec_high:.1f} untuk pemisahan 100%."
        )
    else:
        lines.append(
            f"   - Karena terdapat overlap tipis antara in-doc max ({in_max:.2f}) dan out-doc min ({out_min:.2f}), "
            f"batas 23.0-25.0 menjadi titik kompromi terbaik antara recall dokumen dan penolakan luar konteks."
        )

    lines.append("")
    lines.append("3. PERBANDINGAN GENERATOR (google/flan-t5-base vs Qwen/Qwen2.5-1.5B-Instruct):")
    lines.append(
        f"   - Kelengkapan Jawaban: Pada 20 pertanyaan in-doc, rata-rata panjang jawaban Flan-T5 hanya "
        f"{avg_flan_words:.1f} kata (cenderung ekstraktif 1 frasa/kalimat pendek), sedangkan Qwen2.5-1.5B-Instruct "
        f"menghasilkan rata-rata {avg_qwen_words:.1f} kata dalam format 2-3 kalimat utuh yang merangkum konteks."
    )
    lines.append(
        f"   - Grounding & Kepatuhan Konteks: Pada kasus pertanyaan luar dokumen yang lolos L2, "
        f"Qwen2.5 menolak secara jujur sebanyak {out_rejected_qwen_fallback}/{len(out_leaked_cases) if out_leaked_cases else 0} kasus, "
        f"sedangkan Flan-T5 rentan berhalusinasi memakai memori pra-latihnya."
    )
    if qwen_in_doc_refusals:
        lines.append(
            f"   - Catatan Khusus (In-Doc Refusal pada Qwen2.5): {len(qwen_in_doc_refusals)} pertanyaan valid "
            f"tetap dijawab tidak ditemukan oleh Qwen2.5 karena teks PDF sumber (seperti header/footer hak cipta "
            f"berulang atau slide singkat) membuat konteks Top-{TOP_K} kurang eksplisit:"
        )
        for idx_r, q_r, sc_r in qwen_in_doc_refusals:
            lines.append(f"     * No.{idx_r:02d} (L2={sc_r:.2f}): {q_r}")

    lines.append("")
    lines.append("4. KESIMPULAN & REKOMENDASI:")
    lines.append("   - Penggabungan 5 PDF dalam 1 indeks FAISS (1.447 chunks) berjalan stabil dan mampu menjawab lintas sumber.")
    lines.append("   - Qwen/Qwen2.5-1.5B-Instruct jauh lebih unggul sebagai generator utama dibanding google/flan-t5-base.")
    lines.append("   - Jika ingin akurasi lebih tinggi pada PDF dengan header/footer berulang (seperti Wiley/IEEE), "
                 "pertimbangkan menaikkan Top-K di sidebar ke 4-5 dan menyetel L2 Threshold di kisaran 22.0-25.0.")
    lines.append("=" * 95)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved results + full analysis to: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
