import asyncio
import json

from agents.mcp import MCPServerStreamableHttp

from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import BaseNode
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.json_format_utils import format_json
from utils.task_utils import add_done_task


class NodeWebSearchMcp(BaseNode):
    """
    节点功能，调用外部搜索引擎补充信息
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        query = state.get("rewritten_query")
        result = asyncio.run(self._mcp_call(query))
        web_docs = []
        if result:
            json_str = result.content[0].text
            pages = json.loads(result.content[0].text).get("pages") or []
            for item in pages:
                snippet = item.get("snippet")
                url = item.get("url")
                title = item.get("title")

                web_docs.append({
                    "snippet": snippet,
                    "url": url,
                    "title": title
                })

        add_done_task(state.get("session_id"), self.name, state.get("is_stream"))

        if web_docs:
            return {"web_search_docs": web_docs}

        return {}

    async def _mcp_call(self, query: str):
        # 初始化mcp服务
        search_mcp = MCPServerStreamableHttp(
            name="search_mcp",
            params={
                "url": mcp_config.mcp_base_url,
                "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
                "timeout": 10,
            },
            cache_tools_list=True,
            max_retry_attempts=3,
        )

        try:
            # 连接mcp服务
            await search_mcp.connect()

            # 调用mcp服务
            result = await search_mcp.call_tool(
                tool_name="bailian_web_search",
                arguments={
                    "query": query,
                    "count": 3
                }
            )
            return result

        finally:
            # 关闭mcp服务
            await search_mcp.cleanup()

if __name__ == "__main__":

    init_state = {
        "rewritten_query": "关于brother HAK180烫金机，如何调节转印温度？"
    }

    # 执行节点的业务调用
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)
    logger.info(format_json(result, indent=4))