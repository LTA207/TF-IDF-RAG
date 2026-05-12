import os
import re
from typing import Any, Dict, List
from pathlib import Path

# Load environment variables from .env if present
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
except Exception:
    # dotenv is optional; if not installed, environment variables must be set externally
    pass

from pymongo import MongoClient
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import CrossEncoder

try:
    from datasets import Dataset
    from ragas import evaluate
    try:
        # Ragas v0.2+ imports (Classes)
        from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
        metrics_list = [Faithfulness(), AnswerRelevancy(), ContextRecall(), ContextPrecision()]
    except ImportError:
        # Fallback for older versions (Objects)
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        metrics_list = [faithfulness, answer_relevancy, context_recall, context_precision]
except Exception as e:
    print(f"Cảnh báo: không thể import ragas metrics: {e}")
    Dataset = None
    evaluate = None
    answer_relevancy = None
    context_precision = None
    context_recall = None
    faithfulness = None

# Import Ollama và wrapper riêng biệt
OllamaLLM = None
OllamaEmbeddings = None
try:
    from langchain_ollama import OllamaLLM, OllamaEmbeddings
except Exception as e:
    print(f"Cảnh báo: không thể import OllamaLLM hoặc OllamaEmbeddings: {e}")

URI = os.getenv(
    "MONGO_URI",
    "mongodb+srv://BopBiii:baobao2092004@bopbiii.iivnhmv.mongodb.net/?retryWrites=true&w=majority&tlsAllowInvalidCertificates=true",
)
DB_NAME = os.getenv("MONGO_DB", "pulse_care_db")
COLLECTION_NAME = os.getenv("MONGO_COLLECTION", "medical_knowledge")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

RETRIEVE_TOP_K = int(os.getenv("RAG_RETRIEVE_TOP_K", "15"))
RERANK_TOP_K = int(os.getenv("RAG_RERANK_TOP_K", "8"))
FINAL_TOP_K = int(os.getenv("RAG_FINAL_TOP_K", "3"))
ENABLE_RERANK = os.getenv("RAG_ENABLE_RERANK", "1") == "1"
ENABLE_RAGAS = os.getenv("RAG_ENABLE_RAGAS", "1") == "1"
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "llama3")
GENERATOR_MODEL = os.getenv("RAG_GENERATOR_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("RAG_OLLAMA_BASE_URL", "http://localhost:11434")

# Debug: confirm env loaded
print("Environment vars:", "RAG_ENABLE_RAGAS=", os.getenv("RAG_ENABLE_RAGAS"), "RAG_ENABLE_RERANK=", os.getenv("RAG_ENABLE_RERANK"))
if ENABLE_RAGAS:
    print(f"Using Ollama model: {OLLAMA_MODEL} at {OLLAMA_BASE_URL}")


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", normalize_text(text), flags=re.UNICODE)


def get_doc_text(doc: Dict[str, Any]) -> str:
    question = doc.get("text") or doc.get("title") or ""
    answer = doc.get("answer") or doc.get("content") or doc.get("body") or ""
    
    if question and answer:
        return f"{question}\n{answer}"
    elif answer:
        return str(answer)
    elif question:
        return str(question)

    pieces = []
    for key in ["name", "symptoms", "description", "summary"]:
        value = doc.get(key)
        if value:
            pieces.append(str(value))
    return " ".join(pieces)


def score_to_01(values: List[float]) -> List[float]:
    if not values:
        return []
    min_value = min(values)
    max_value = max(values)
    if max_value == min_value:
        return [1.0 for _ in values]
    return [(value - min_value) / (max_value - min_value) for value in values]


def merge_scores(tfidf_scores: Dict[int, float], bm25_scores: Dict[int, float]) -> Dict[int, float]:
    all_indices = sorted(set(tfidf_scores) | set(bm25_scores))
    tfidf_norm = score_to_01([tfidf_scores.get(idx, 0.0) for idx in all_indices])
    bm25_norm = score_to_01([bm25_scores.get(idx, 0.0) for idx in all_indices])
    return {
        idx: 0.5 * tf_score + 0.5 * bm_score
        for idx, tf_score, bm_score in zip(all_indices, tfidf_norm, bm25_norm)
    }


def connect_db():
    client = MongoClient(URI)
    return client[DB_NAME][COLLECTION_NAME]


def load_documents() -> List[Dict[str, Any]]:
    collection = connect_db()
    docs = list(collection.find({}))
    if not docs:
        raise RuntimeError(f"Không tìm thấy tài liệu nào trong {DB_NAME}.{COLLECTION_NAME}")
    return docs


print("Đang tải dữ liệu từ MongoDB...")
docs = load_documents()
corpus = [get_doc_text(doc) for doc in docs]
print(f"Đã tải {len(docs)} tài liệu từ {DB_NAME}.{COLLECTION_NAME}")

print("Đang xây dựng TF-IDF Vectorizer...")
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
tfidf_matrix = vectorizer.fit_transform(corpus)
print("Xây dựng TF-IDF hoàn tất.")

print("Đang xây dựng BM25 index...")
bm25 = BM25Okapi([tokenize(text) for text in corpus])
print("Xây dựng BM25 hoàn tất.")

print("Đang tải mô hình Reranker (Cross-Encoder)...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Tải mô hình Reranker hoàn tất.")


def retrieve_tfidf(query: str, top_k: int = RETRIEVE_TOP_K) -> Dict[int, float]:
    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    ranked_indices = similarities.argsort()[::-1][:top_k]
    return {int(idx): float(similarities[idx]) for idx in ranked_indices if similarities[idx] > 0}


def retrieve_bm25(query: str, top_k: int = RETRIEVE_TOP_K) -> Dict[int, float]:
    scores = bm25.get_scores(tokenize(query))
    ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
    return {int(idx): float(scores[idx]) for idx in ranked_indices if scores[idx] > 0}


def retrieve_documents(query: str, top_k: int = RETRIEVE_TOP_K):
    tfidf_scores = retrieve_tfidf(query, top_k=top_k)
    bm25_scores = retrieve_bm25(query, top_k=top_k)
    fused_scores = merge_scores(tfidf_scores, bm25_scores)

    ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    results = []
    for idx, fused_score in ranked[:top_k]:
        results.append(
            {
                "score": float(fused_score),
                "tfidf_score": float(tfidf_scores.get(idx, 0.0)),
                "bm25_score": float(bm25_scores.get(idx, 0.0)),
                "document": docs[idx],
            }
        )
    return results


def rerank_documents(query: str, retrieved_docs: List[Dict[str, Any]]):
    if not retrieved_docs:
        return []

    candidates = retrieved_docs[:RERANK_TOP_K]
    pairs = [[query, get_doc_text(item["document"])] for item in candidates]
    scores = reranker.predict(pairs)

    reranked = []
    for item, score in zip(candidates, scores):
        enriched = dict(item)
        enriched["rerank_score"] = float(score)
        reranked.append(enriched)

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return reranked


def generate_answer(query: str, retrieved_docs: List[Dict[str, Any]]):
    if not retrieved_docs:
        return "Xin lỗi, tôi không tìm thấy thông tin nào liên quan đến câu hỏi của bạn."

    context = "\n\n---\n\n".join([get_doc_text(item["document"]) for item in retrieved_docs])
    
    prompt = f"""Bạn là một trợ lý y tế AI. Dựa vào các tài liệu dưới đây, hãy trả lời câu hỏi của người dùng một cách chính xác, ngắn gọn và đầy đủ thành một câu văn hoàn chỉnh.
Nếu tài liệu không chứa thông tin để trả lời, hãy nói "Tôi không tìm thấy thông tin trong tài liệu". Không tự bịa ra thông tin.

--- TÀI LIỆU (CONTEXT) ---
{context}

--- CÂU HỎI ---
{query}

--- TRẢ LỜI ---"""

    try:
        if OllamaLLM is not None:
            # Khởi tạo mô hình Qwen để sinh câu trả lời
            llm = OllamaLLM(model=GENERATOR_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1)
            print(f"Đang gọi mô hình {GENERATOR_MODEL} để sinh câu trả lời...")
            return llm.invoke(prompt).strip()
    except Exception as e:
        print(f"\n[!] Lỗi khi gọi LLM sinh câu trả lời: {e}")
        
    # Fallback nếu lỗi LLM
    return f"Dựa trên các tài liệu tìm được, đây là thông tin liên quan đến '{query}':\n\n{context}"


def run_rag_pipeline(query: str):
    retrieved = retrieve_documents(query, top_k=RETRIEVE_TOP_K)
    if ENABLE_RERANK:
        retrieved = rerank_documents(query, retrieved)

    final_docs = retrieved[:FINAL_TOP_K]
    answer = generate_answer(query, final_docs)
    contexts = [get_doc_text(item["document"]) for item in final_docs]
    return {
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "retrieved_documents": final_docs,
    }


def build_ragas_dataset(samples: List[Dict[str, Any]]):
    if Dataset is None:
        raise RuntimeError("Thiếu thư viện datasets/ragas. Hãy cài ragas và datasets trước.")

    return Dataset.from_dict(
        {
            "question": [sample["question"] for sample in samples],
            "answer": [sample["answer"] for sample in samples],
            "contexts": [sample["contexts"] for sample in samples],
            "ground_truth": [sample["ground_truth"] for sample in samples],
        }
    )


def evaluate_with_ragas():
    if evaluate is None:
        raise RuntimeError("Chưa cài ragas hoặc datasets.")
    if OllamaLLM is None:
        raise RuntimeError("Chưa cài langchain_ollama. Chạy: pip install langchain_ollama")
    if OllamaEmbeddings is None:
        raise RuntimeError("Chưa cài langchain_ollama. Chạy: pip install langchain_ollama")
    
    # Initialize Ollama LLM and Embeddings
    try:
        llm = OllamaLLM(
            model=OLLAMA_MODEL, 
            base_url=OLLAMA_BASE_URL, 
            temperature=0,
            format="json",
            num_predict=1024,
            timeout=300
        )
        embeddings = OllamaEmbeddings(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
        print(f"\nKhởi tạo Ollama LLM: {OLLAMA_MODEL} tại {OLLAMA_BASE_URL}...")
        print(f"Khởi tạo Ollama Embeddings: {OLLAMA_MODEL} tại {OLLAMA_BASE_URL}...")
        # Note: Loại bỏ test connection để tránh OOM. Ollama sẽ kết nối khi cần.
    except Exception as e:
        raise RuntimeError(f"Không thể khởi tạo Ollama LLM/Embeddings: {e}")

    eval_samples = [
        {
            "question": "Triệu chứng của bệnh tiểu đường là gì?",
            "ground_truth": "Các triệu chứng phổ biến của bệnh tiểu đường gồm khát nước nhiều, đi tiểu thường xuyên, mệt mỏi, sụt cân và mờ mắt.",
        },
        {
            "question": "Làm thế nào để phòng ngừa bệnh tim?",
            "ground_truth": "Phòng ngừa bệnh tim bằng chế độ ăn lành mạnh, tập thể dục đều đặn, không hút thuốc, kiểm soát huyết áp, cholesterol và cân nặng.",
        },
    ]

    print("Chạy RAG pipeline trên các ví dụ đánh giá...")
    evaluated = []
    for i, sample in enumerate(eval_samples, 1):
        print(f"  [{i}/{len(eval_samples)}] Xử lý: {sample['question'][:50]}...")
        output = run_rag_pipeline(sample["question"])
        evaluated.append(
            {
                "question": sample["question"],
                "answer": output["answer"],
                "contexts": output["contexts"],
                "ground_truth": sample["ground_truth"],
            }
        )

    dataset = build_ragas_dataset(evaluated)
    
    # Configure metrics with Ollama LLM and Embeddings
    print("\nCấu hình Ragas metrics với Ollama LLM và Embeddings...")
    try:
        # For Ragas v0.1+, set LLM and embeddings for each metric before evaluation
        # Gán llm và embeddings cho từng metric
        for metric in metrics_list:
            metric.llm = llm
            if hasattr(metric, 'embeddings'):
                metric.embeddings = embeddings
        
        print("Chạy đánh giá Ragas (điều này có thể mất vài phút)...")
        result = evaluate(
            dataset,
            metrics=metrics_list,
            embeddings=embeddings,
            raise_exceptions=False,
        )
    except Exception as e:
        print(f"\nLỗi khi đánh giá với Ragas: {e}")
        print("\n💡 Mẹo: Nếu gặp lỗi CUDA OOM:")
        print(f"   1. Thử model nhỏ hơn: RAG_OLLAMA_MODEL=phi (thay mistral)")
        print(f"   2. Hoặc chạy Ollama CPU mode: OLLAMA_NUM_GPU=0 ollama serve")
        print(f"   3. Hoặc tắt Ragas: RAG_ENABLE_RAGAS=0 (trong .env hoặc shell)")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*60)
    print("KẾT QUẢ ĐÁNH GIÁ RAGAS (Ollama " + OLLAMA_MODEL + ")")
    print("="*60)
    print(result.to_pandas())
    print("="*60)


def print_top_documents(rag_result: Dict[str, Any]):
    print(f"Câu hỏi: {rag_result['query']}\n")
    print(f"--- Top {len(rag_result['retrieved_documents'])} tài liệu sau khi Rerank ---")
    for i, item in enumerate(rag_result["retrieved_documents"]):
        doc_id = item["document"].get("_id", "N/A")
        rerank_score = item.get("rerank_score", 0.0)
        print(
            f"  {i+1}. Document ID: {doc_id}, Rerank Score: {rerank_score:.4f} "
            f"(Fused Score: {item['score']:.4f}, TF-IDF: {item['tfidf_score']:.4f}, BM25: {item['bm25_score']:.4f})"
        )


if __name__ == "__main__":
    sample_query = "Triệu chứng của bệnh tiểu đường là gì?"
    rag_result = run_rag_pipeline(sample_query)
    print_top_documents(rag_result)

    print("\n--- Câu trả lời tổng hợp ---\n")
    print(rag_result["answer"])

    if ENABLE_RAGAS:
        evaluate_with_ragas()
    else:
        print("\nBỏ qua Ragas. Đặt RAG_ENABLE_RAGAS=1 để chạy đánh giá.")
