from dotenv import load_dotenv
import dashscope

from config.reranker_config import reranker_config

load_dotenv()


def rerank_documents(query: str, documents: list[str]) -> list[float]:
    """
    使用 DashScope 的 Reranker 模型对文档进行重排序
    """
    dashscope.api_key = reranker_config.text_rerank_api_key
    response = dashscope.TextReRank.call(
        model=reranker_config.text_rerank_model,
        query=query,
        documents=documents,
        top_n=len(documents),
        return_documents=False,
        instruct=reranker_config.text_rerank_instruct,
    )
    status_code = response.get("status_code", 0)
    if status_code != 200:
        message = response.get("message", "")
        raise RuntimeError(f"Reranker API Error: {status_code} - {message}")
    results = response.output.get("results", [])
    scores = [0.0] * len(documents)
    for result in results:
        rank = result.get("index")
        score = result.get("relevance_score")
        scores[rank] = score
    return scores
