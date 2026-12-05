import copy
from typing import Any, List, TypedDict


class QueryGraphState(TypedDict):
    """
    查询流程图状态
    包含整个查询流程中传递的所有数据。
    """

    session_id: str  # 会话ID
    messgae_id: str  # 消息ID

    original_query: str  # 原始问题

    # 检索过程中的中间数据
    # 普通向量检索回来的切片
    embedding_chunks: list
    # 已向量化的假设性问题切片
    hybe_embedding_chunks: list
    # 网络搜索回来的文档
    web_search_docs: list

    # 排序过程中的数据
    # RRF 融合排序后的切片
    rrf_chunks: list
    # 重排序后的最终 Top-K 文档
    reranked_docs: list

    # 生成过程中的数据
    # 组装好的 Prompt
    prompt: str
    answer: str

    # 辅助信息
    # 提取出的商品名称
    item_names: List[str]
    # 改写后的问题
    rewritten_query: str
    # 历史对话记录
    history: list
    # 是否流式输出
    is_stream: bool


GRAPH_DEFAULT_STATE: QueryGraphState = {
    "session_id": "",
    "messgae_id": "",
    "original_query": "",
    "embedding_chunks": [],
    "hybe_embedding_chunks": [],
    "web_search_docs": [],
    "rrf_chunks": [],
    "reranked_docs": [],
    "prompt": "",
    "answer": "",
    "item_names": [],
    "rewritten_query": "",
    "history": [],
    "is_stream": False,
}


def get_default_state() -> QueryGraphState:
    """获取默认状态副本（避免全局污染）。"""
    return copy.deepcopy(GRAPH_DEFAULT_STATE)


def build_query_state(**overrides: Any) -> QueryGraphState:
    """
    基于默认状态构造 QueryGraphState，只传需要覆盖的字段即可。
    用法: build_query_state(original_query="...", session_id="...")
    """
    state = get_default_state()
    for key, value in overrides.items():
        if key in state:
            state[key] = value  # type: ignore[literal-type]
    return state
