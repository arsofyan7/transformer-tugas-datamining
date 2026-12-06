import os
import time
import torch
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

PDF_PATH = r"C:\Users\admin\.gemini\antigravity\brain\485134d8-015f-46aa-bea2-04662dc654dc\.user_uploaded\media_1796529618829_352f0a13.pdf"
OUTPUT_TXT = r"D:\Kuliah\1_Data Mining\Transformer\transformer\hasil_testing_30_pertanyaan.txt"

TOP_K = 3
DISTANCE_THRESHOLD = 28.0

IN_DOC_QUESTIONS = [
    "What is Operational Technology (OT)?",
    "What is the difference between IT and OT security?",
    "What are the main components of a SCADA system?",
    "What is a Distributed Control System (DCS)?",
    "What is a Programmable Logic Controller (PLC) and how is it used in OT?",
    "How do safety and control timing requirements affect OT system design?",
    "Why is availability often prioritized over confidentiality in OT environments?",
    "What is the role of a Human-Machine Interface (HMI) in an industrial control system?",
    "What is a data historian and where should it be placed in network architecture?",
    "What is the purpose of network segmentation and DMZs in OT security?",
    "How does NIST SP 800-82r3 relate to NIST SP 800-53 Rev. 5?",
    "What are common threats and vulnerabilities in OT systems?",
    "What is defense-in-depth architecture for OT networks?",
    "Why can commercial-off-the-shelf (COTS) IT security tools cause problems in OT?",
    "What are the risks of remote access to OT systems and how should it be secured?",
    "What is a Remote Terminal Unit (RTU) in a SCADA topology?",
    "What is the Purdue Enterprise Reference Architecture (Purdue Model) used for in OT?",
    "How should firewalls be configured between IT and OT networks?",
    "What are the security considerations for wireless communications in OT?",
    "Why is a cross-functional team of control engineers, operators, and IT security needed for OT?",
]

OUT_DOC_QUESTIONS = [
    "Who are you?",
    "What is the capital city of France?",
    "How do you cook Indonesian fried rice (nasi goreng)?",
    "Who won the 2022 FIFA World Cup?",
    "What is the boiling point of water at sea level?",
    "Explain how photosynthesis works in plants.",
    "What is the current price of Bitcoin?",
    "Write a recipe for chocolate chip cookies.",
    "Who painted the Mona Lisa?",
    "Siapa presiden pertama Republik Indonesia?",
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


def main():
    t0 = time.time()
    print(f"Loading PDF: {PDF_PATH}")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = "NIST.SP.800-82r3.pdf"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Total pages: {len(docs)}, Total chunks: {len(chunks)}")

    print("Loading embedding model & building FAISS index...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)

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
    lines.append("=" * 90)
    lines.append("HASIL TESTING RAG: google/flan-t5-base vs Qwen/Qwen2.5-1.5B-Instruct")
    lines.append(f"Dokumen  : NIST.SP.800-82r3.pdf ({len(docs)} halaman, {len(chunks)} chunks)")
    lines.append(f"Parameter: Top-K={TOP_K}, L2 Threshold={DISTANCE_THRESHOLD}, Device={device}")
    lines.append("=" * 90)
    lines.append("")

    all_tests = [("TERKAIT DOKUMEN", q) for q in IN_DOC_QUESTIONS] + [
        ("DI LUAR DOKUMEN", q) for q in OUT_DOC_QUESTIONS
    ]

    in_passed = 0
    out_rejected = 0

    for idx, (category, raw_q) in enumerate(all_tests, start=1):
        clean_q = normalize_query(raw_q)
        results_with_scores = vector_store.similarity_search_with_score(clean_q, k=TOP_K)
        relevant = [
            (doc, float(score))
            for doc, score in results_with_scores
            if float(score) <= DISTANCE_THRESHOLD
        ]
        all_scores = [round(float(s), 2) for _, s in results_with_scores]
        best_score = float(results_with_scores[0][1]) if results_with_scores else None

        lines.append(f"[{idx:02d}/30] [{category}] {raw_q}")
        lines.append(f"  L2 Scores (Top-{TOP_K}): {all_scores} | Lolos Threshold (<= {DISTANCE_THRESHOLD}): {len(relevant)}")

        if not relevant:
            if category == "DI LUAR DOKUMEN":
                out_rejected += 1
            msg = f"Pertanyaan ini tidak ditemukan atau tidak relevan dengan isi dokumen. (Jarak L2 terdekat: {best_score:.2f} > batas {DISTANCE_THRESHOLD:.1f})"
            lines.append(f"  [REJECTED BY THRESHOLD] {msg}")
        else:
            if category == "TERKAIT DOKUMEN":
                in_passed += 1
            context_text = "\n\n".join(doc.page_content for doc, _ in relevant)
            formatted_prompt = prompt_builder.format(context=context_text, question=clean_q)

            ans_flan = generate_flan(flan_tok, flan_mod, formatted_prompt)
            ans_qwen = generate_qwen(qwen_tok, qwen_mod, formatted_prompt)

            lines.append(f"  [Flan-T5-Base]         : {ans_flan}")
            lines.append(f"  [Qwen2.5-1.5B-Instruct]: {ans_qwen}")

        lines.append("-" * 90)
        print(f"Done [{idx}/30]: {raw_q}")

    lines.append("")
    lines.append("=" * 90)
    lines.append("RINGKASAN EVALUASI")
    lines.append(f"Pertanyaan Terkait Dokumen Lolos Threshold : {in_passed}/20")
    lines.append(f"Pertanyaan Di Luar Dokumen Ditolak         : {out_rejected}/10")
    lines.append(f"Total Waktu Eksekusi                       : {time.time() - t0:.1f} detik")
    lines.append("=" * 90)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved results to: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
