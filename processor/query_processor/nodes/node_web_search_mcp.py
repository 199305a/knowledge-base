import asyncio
import json
from pymilvus.client.iterator import query_iterator
from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from agents.mcp import MCPServerStreamableHttp

from utils.json_format_utils import format_json

class NodeWebSearchMcp(NodeBase):
    """
    节点功能，调用外部搜索引擎补充信息
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:

        query = state.get("rewritten_query", "")
        docs = []
        # 如果没有查询内容，直接返回
        if query:
            result = asyncio.run(self._mcp_call(query))
            if result:
                if result.content:
                    block = result.content[0]
                    if getattr(block, "type") == "text":
                        pages = json.loads(block.text).get("pages", [])
                    else:
                        pages = []
                else:
                    pages = []
                # 统一输出结构化结果，供后续 rerank/引用使用
                # 每条：{title, url, snippet}
                for items in pages:
                    snippet = items.get("snippet", "").strip()
                    url = items.get("url", "").strip()
                    title = items.get("title", "").strip()
                    if not snippet:
                        continue
                    docs.append(
                        {
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                        }
                    )
                logger.info("MCP 搜索结果:", docs)  # type: ignore
        if docs:
            return {"web_search_docs": docs}  # type: ignore

        return {}  # type: ignore

    async def _mcp_call(self, query):

        search_mcp = MCPServerStreamableHttp(
            name="AliyunBailianMCP_WebSearch",
            params={
                "url": mcp_config.mcp_base_url,
                "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
                "timeout": 10,
            },
            cache_tools_list=True,
            max_retry_attempts=3,
        )

        try:
            await search_mcp.connect()
            result = await search_mcp.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": query, "count": 5},
            )
            return result
        finally:
            await search_mcp.cleanup()


if __name__ == "__main__":
    init_state = {
        "rewritten_query": "关于brother HAK180烫金机，如何调节转印温度？"
    }

    # 执行节点的业务调用
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)
    logger.info(format_json(result, indent=4))
