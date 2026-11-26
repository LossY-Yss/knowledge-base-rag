import json
from typing import Dict, List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from config.lm_config import lm_config
from config.milvus_config import milvus_config
from processor.query_processor.base import BaseNode, T
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_SYSTEM_PROMPT, ITEM_NAME_EXTRACT_TEMPLATE
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names
from utils.task_utils import add_done_task


class NodeItemNameConfirm(BaseNode):
    """
        节点功能：确认用户问题中的核心商品名称。
        """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        必要参数：session_id、original_query
        更新参数：history、rewritten_query、item_names、answer

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 步骤1：校验参数
        session_id, original_query = self._step_1_validate_param(state)
        logger.info(f"步骤1：参数校验通过")

        # 步骤2：获取历史记录
        # _step_2_get_recent_messages
        history = get_recent_messages(session_id)
        logger.info(f"步骤2：获取到 {len(history)} 条历史消息")
        # 更新状态
        state["history"] = history

        # 步骤3：用户初始消息保存
        # _step_3_save_chat_message
        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")

        # 步骤4：提取信息
        extract_res = self._step_4_extract_info(original_query, history)
        item_names = extract_res.get("item_names", [])
        rewritten_query = extract_res.get("rewritten_query", original_query)
        # 更新状态
        state["rewritten_query"] = rewritten_query
        state["item_names"] = item_names

        # 5. & 6. 如果有提取到商品名，进行搜索和对齐
        align_result = {}
        if len(item_names) > 0:
            query_results = self._step_5_vectorize_and_query(item_names)
            align_result = self._step_6_align_item_names(query_results)
        else:
            logger.info("Node: 未提取到商品名，跳过向量检索")

        # 7. 检查确认状态
        state = self._step_7_check_confirmation(state, align_result, history)

        # 8. 写入最终历史
        self._step_8_write_history(state, session_id, rewritten_query, message_id)

        add_done_task(state.get("session_id"), self.name, state.get("is_stream"))

        return state

    def _step_1_validate_param(self, state):

        session_id = state.get("session_id")
        if not session_id:
            raise ValueError("session_id不能为空")

        original_query = state.get("original_query")
        if not original_query:
            raise ValueError("original_query不能为空")

        return session_id, original_query

    def _step_4_extract_info(self, original_query, history) -> Dict:
        """
        利用LLM从当前问题以及历史会话中提取出主要询问的商品名称item_names（可多个，JSON列表形式）
        若商品名不够明确则返回空列表，同时根据上下文重新改写问题，保证问题独立完整
        :param query: 字符串 - 用户当前原始查询问题（如："这个多少钱？"）
        :param history: 列表[字典] - 近期会话历史，每条消息含role/text等字段，
                        格式：[{"role": "user/assistant", "text": "消息内容", "_id": "消息ID"}, ...]
        :return: 字典 - 提取结果，固定包含2个字段，格式：
                 {
                     "item_names": ["商品名1", "商品名2", ...],  # 提取的商品名列表，无则空列表
                     "rewritten_query": "改写后的完整问题"       # 包含商品名的独立问题，无则返回原始query
                 }
        """

        try:
            # 1. 初始化大模型
            chat_model = ChatOpenAI(
                model = lm_config.item_model,
                base_url = lm_config.base_url,
                api_key = lm_config.api_key,
                temperature = lm_config.llm_temperature,
                model_kwargs={
                    "response_format": {"type": "json_object"}
                }
            )

            # 2. 构建历史文本
            history_text = ""

            for msg in history:
                role = msg.get("role")
                content = msg.get("text")
                history_text += f"{role}: {content}\n"

            # 3.处理和动态构建用户提示
            user_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
                history_text = history_text,
                query = original_query
            )

            # 4. 调用大模型获取响应
            messages = [
                SystemMessage(content = ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content = user_prompt)
            ]

            # 5.发送请求回去结果
            response = chat_model.invoke(messages)
            content = response.content

            # 6.数据清洗
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            # 7.数据解析
            result = json.loads(content)

            # 8.健壮性处理
            if "item_names" not in result:
                logger.warning(f"大模型返回结果中未包含item_names字段，原始返回: {result}")
                result["item_names"] = []

            if "rewritten_query" not in result:
                logger.warning(f"大模型返回结果中未包含rewritten_query字段")
                result["rewritten_query"] = original_query

            result["item_names"] = [
                name
                .replace(" ", "")
                .replace("\n", "")
                .replace("\t", "")
                .replace("\r", "")
                for name in result["item_names"]
            ]

            return result

        except Exception as e:
            # 捕获所有异常（如LLM调用失败、JSON解析失败等），记录错误日志
            logger.error(f"大模型调用异常：{e}")
            # 异常时返回默认结果：空商品名列表+原始查询
            return {"item_names": [], "rewritten_query": original_query}

    def _step_5_vectorize_and_query(self, item_names) -> List[Dict]:
        """
           把分析出的item_names逐个向量化（BGEM3模型），并在Milvus向量数据库(kb_item_names)中执行混合搜索，获取匹配评分
           :param item_names: 列表[字符串] - 步骤4中 提取的商品名列表（如["苹果15", "华为P60"]）
           :return: 列表[字典] - 格式：
                [
                    {
                        "extracted_name": "提取的原始商品名",  # 如"苹果15"
                        "matches": [                          # 该商品名的TopN匹配结果，无则空列表
                            {
                                "item_name": "数据库中的商品名",  # Milvus中存储的标准化商品名
                                "score": 0.98                  # 混合搜索的相似度评分（0-1，越高越相似）
                            },
                            ...
                        ]
                    },
                    ...
                ]
        """
        # 1.将商品名向量化（BGEM3模型）
        embeddings = generate_embeddings(item_names)

        # 2.获取Milvus向量数据库
        milvus_client = get_milvus_client()

        results = []
        # 3.校验是否成功获取Milvus客户端
        if not milvus_client:
            logger.error("获取Milvus客户端失败")
            return results

        # 4.获取milvus中集合的名字
        collection_name = milvus_config.item_name_collection

        # 遍历item_names中每个商品名称
        for i in range(len(item_names)):
            dense_vector = embeddings.get("dense")[i]
            sparse_vector = embeddings.get("sparse")[i]

            # 组织混合向量检索的参数
            reqs = create_hybrid_search_requests(
                dense_vector=dense_vector,
                sparse_vector=sparse_vector
            )

            search_res = hybrid_search(
                client=milvus_client,
                collection_name=collection_name,
                reqs=reqs,
                ranker_weights=(0.8, 0.2),
                norm_score=True,
                output_fields=["item_name"]
            )

            logger.info(f"Milvus hybrid_search 原始结果 for '{item_names[i]}': {search_res}")

            # 定义匹配结果，组装查找到的item_name和score
            mathces = []
            if search_res and len(search_res) > 0:
                for hit in search_res[0]:
                    item_name = hit.get("entity").get("item_name")
                    if item_name and item_name not in ("空字符串", "", None):
                        mathces.append({
                            "item_name": item_name,
                            "score": hit.get("distance")
                        })

            # 组装结果
            results.append({
                "extracted_name": item_names[i],
                "matches": mathces
            })

        return results

    def _step_6_align_item_names(self, query_results) -> dict:
        """
        6 根据Milvus搜索评分，逐个对齐step4提取的item_names，生成「确认商品名」和「候选商品名」
        对齐规则（优先级a>b>c>d）：
                a  如果只有一个匹配结果评分高于0.85 → 直接确认该商品名
                b  如果多条匹配结果评分超过0.85 → 优先取与原始提取名相同的，无则取分数最高的
                c  如果无0.85分以上结果 → 取分数≥0.6的最高前5个作为候选
                d  如果无0.6分及以上结果 → 不返回任何商品名（确认+候选均为空）
        :param query_results: 列表[字典] - step5的返回结果，每个商品名的搜索匹配数据（格式同step5返回值）
        :return: 字典 - 商品名对齐结果，包含确认列表和候选列表，格式：
                 {
                     "confirmed_item_names": ["确认商品名1", "确认商品名2"],  # 去重后的确认商品名，无则空列表
                     "options": ["候选商品名1", "候选商品名2", ...]          # 去重后的候选商品名，无则空列表
                 }
        """
        # 1.初始化商品名列表
        # 确认的
        confirmed_item_names: List[str] = []
        # 候选的
        options: List[str] = []

        for res in query_results:
            # 提取上一步组装的信息
            extracted_name = res.get("extracted_name")
            matches = res.get("matches")
            # 如果没有匹配的结果，则跳过对其步骤
            if not matches:
                continue

            logger.info(f"商品名 '{extracted_name}' 的匹配得分: {[(m['item_name'], round(m['score'],4)) for m in matches]}")

            # a 筛选高置信度得分的结果 >0.75
            high = [m for m in matches if m.get("score") > 0.75]
            # 筛选中置信度匹配结果：评分≥0.5（仅高置信度为空时生效）
            mid = [m for m in matches if m.get("score", 0) >= 0.5]

            if len(high) > 0:
                for m in high:
                    confirmed_item_names.append(m.get("item_name"))
                continue

            # # b 多条超过0.85分的结果，优先取与原始提取名相同的，无则取分数最高的
            # if len(high) > 0:
            #     picked = None
            #     if extracted_name:
            #         # 优先取与原始提取名相同的
            #         for m in high:
            #             if m.get("item_name") == extracted_name:
            #                 picked = m
            #                 break
            #     # 无与原始提取名相同的，取分数最高的
            #     if not picked:
            #         picked = high[0]
            #
            #     confirmed_item_names.append(picked.get("item_name"))
            #     continue

            # 规则c: 无0.85分以上结果，取≥0.6分的最高前5个作为候选
            # 注：高置信度列表high为空时才会走到此处（规则a/b均不满足）
            if len(mid) > 0:
                for m in mid[:3]:
                    options.append(m.get("item_name"))

            # 规则d: 无0.6分及以上结果 → 不做任何操作，确认+候选列表均为空

        # 返回最终对齐结果：确认列表和候选列表均做去重处理（list(set())）
        return {
            "confirmed_item_names": list(set(confirmed_item_names)),  # 去重，避免重复确认
            "options": list(set(options))  # 去重，避免重复候选
        }

    def _step_7_check_confirmation(self, state, align_result, history):
        """
        7 检查step6对齐后的商品名状态，分3种分支更新state，并同步更新历史消息的商品名关联
        :param state: 字典 - 原始会话状态，包含session_id/original_query等核心字段
        :param align_result: 字典 - step6的对齐结果
        :param history: 列表[字典] - 近期会话历史
        :return: 字典 - 更新后的会话状态，包含item_names/answer
        """

        # 从对齐结果中提取确认商品名列表，无则空列表
        confirmed = align_result.get("confirmed_item_names", [])
        # 从对齐结果中提取候选商品名列表，无则空列表
        options = align_result.get("options", [])

        # 分支A：有确认的商品名（高置信度，无需用户确认）
        if confirmed:
            # 获取历史记录的id列表
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):
                    msg_id = msg.get("_id")
                    ids_to_update.append(str(msg_id))

            # 根据id列表做批量更新
            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed)

            # 更新会话状态
            state["item_names"] = confirmed
            state["answer"] = ""

            return state

        # 分支B：无确认商品名，但有候选商品名（中置信度，需用户明确）
        if options:
            options_str = ",".join(options[:3])
            state["answer"] = f"请确认以下商品名是否正确：{options_str}"
            state["item_names"] = []

            return state

        # 分支C：无确认商品名，且无候选商品名（无匹配结果，需用户重新提供）
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        state["item_names"] = []
        return state

    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        """
         8 把本次处理的核心信息（用户问题、助手答案、商品名、改写查询）写入MongoDB的会话历史
         包含2个核心操作：1. 写入助手答案（若有）；2. 更新用户原始问题的关联信息
         :param state: 字典 - step6更新后的会话状态，包含answer/item_names等字段
         :param session_id: 字符串 - 会话唯一标识
         :param rewritten_query: 字符串 - step3改写后的完整问题
         :param message_id: 字符串 - 本次用户问题的消息唯一ID
         :return:
         """
        # 若会话状态中有助手答案（分支B/C），写入助手消息到历史
        if state.get("answer"):
            save_chat_message(
                session_id=session_id,  # 会话ID，关联所属会话
                role="assistant",  # 消息角色：助手
                text=state["answer"],  # 消息内容：向用户确认的提示语/无结果提示语
                rewritten_query="",  # 助手消息无需改写查询，设为空
                item_names=state.get("item_names", [])  # 关联的商品名列表（分支B/C均为空）
            )

        # 强制更新本次用户原始问题的关联信息（核心：补充改写查询、商品名）
        save_chat_message(
            session_id=session_id,  # 会话ID，关联所属会话
            role="user",  # 消息角色：用户
            text=state["original_query"],  # 消息内容：用户原始查询
            rewritten_query=rewritten_query,  # 补充step3改写后的完整问题
            item_names=state.get("item_names", []),  # 补充关联的商品名列表
            message_id=message_id  # 消息ID，指定更新已存在的用户消息（而非新增）
        )

        # 返回最终会话状态，供下游节点使用
        return state



if __name__ == "__main__":

    init_state = {
        "session_id": "123456",
        "original_query": "怎么使用万用表？"
    }

    node_item_name_confirm = NodeItemNameConfirm()
    result = node_item_name_confirm.process(init_state)
    json_state = json.dumps(result, ensure_ascii=False, indent=4, default=str)

    print(json_state)