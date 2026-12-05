import json
from typing import Dict, List, Tuple
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr
from httpx2 import query
from config.lm_config import lm_config
from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import (
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT,
    ITEM_NAME_EXTRACT_TEMPLATE,
)
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.json_format_utils import format_json
from utils.milvus_utils import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)
from utils.mongo_history_utils import (
    get_recent_messages,
    save_chat_message,
    update_message_item_names,
)
from langchain_openai import ChatOpenAI


class NodeItemNameConfirm(NodeBase):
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
        logger.info(f"【{self.name}】节点逻辑")
        # 步骤2：获取历史记录
        history = get_recent_messages(session_id)
        logger.info(f"步骤2：获取到 {len(history)} 条历史消息")
        # 更新状态
        state["history"] = history
        # 步骤3：用户初始消息保存
        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")
        # 步骤4：提取信息
        extract_res = self._step_4_extract_info(original_query, history)
        item_names: List[str] = extract_res.get("item_names") or []
        rewritten_query = extract_res.get("rewritten_query", original_query)
        #
        # 步骤5：更新状态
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
        return state

    def _step_1_validate_param(self, state: QueryGraphState) -> Tuple[str, str]:
        """
        步骤1：校验参数
        """
        if not state.get("session_id"):
            raise ValueError("session_id is required")
        if not state.get("original_query"):
            raise ValueError("original_query is required")
        session_id = state["session_id"]
        original_query = state["original_query"]
        return session_id, original_query

    def _step_4_extract_info(self, query, history) -> Dict:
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
            # 1. 获取llm客户端
            chat_model = ChatOpenAI(
                model=lm_config.item_model,
                api_key=SecretStr(lm_config.api_key),
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
                # 开启JSON标准输出模式，强制模型返回可解析的json_object
                model_kwargs={"response_format": {"type": "json_object"}},
            )
            # 2. 构造历史对话文本，拼接为"角色: 内容"的格式，供LLM做上下文理解
            history_text = ""
            for msg in history:
                role = msg.get(
                    "role",
                )
                content = msg.get("text")
                history_text += f"{role}: {content}\n"

            # 3. 处理和动态拼接提示词
            # 为了把大括号当作 “普通字符” 保留下来，用双大括号 {{ 表示普通的左大括号 {，双大括号 }} 表示普通的右大括号 }。
            user_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
                history_text=history_text, query=query
            )
            # 4. 构造LLM调用的消息列表，包含系统角色（定义助手身份）和用户角色（传入提示词）
            messages = [
                SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]

            # 5. 调用LLM客户端，发起请求获取结果
            response = chat_model.invoke(messages)
            content: str = response.content  # type: ignore

            # 6. 数据清洗：处理LLM可能返回的代码块格式（如```json ... ```），去除包裹符
            if isinstance(content, str) and content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            # 7. 数据解析：将JSON字符串转为字典
            result = json.loads(content)
            # 8. 健壮性处理：确保字段存在
            # 确保返回结果包含item_names字段，无则设为空列表
            if "item_names" not in result:
                result["item_names"] = []
            # 确保返回结果包含rewritten_query字段，无则复用原始查询
            if "rewritten_query" not in result:
                result["rewritten_query"] = query
                # 9. 给item_names 去除空格
            result["item_names"] = [
                name.replace(" ", "")
                .replace("\n", "")
                .replace("\t", "")
                .replace("\r", "")
                for name in result["item_names"]
            ]

            # 10、返回解析后的提取结果
            return result
        except Exception as e:

            # 捕获所有异常（如LLM调用失败、JSON解析失败等），记录错误日志
            logger.error(f"大模型调用异常：{e}")
            # 异常时返回默认结果：空商品名列表+原始查询
            return {"item_names": [], "rewritten_query": query}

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
        # 1、初始化最终返回结果列表，存储每个商品名的向量化查询结果
        results = []
        # 2、获取Milvus向量数据库的客户端连接对象
        client = get_milvus_client()
        # 3、校验Milvus客户端连接是否成功，失败则记录错误日志并返回空结果
        if not client:
            logger.error("Milvus客户端连接失败，无法执行向量检索")
            return results
            # 4、从环境变量中获取Milvus中存储商品名称向量的集合名（表名）
        collection_name = milvus_config.item_name_collection
        # 5、检索前先归一化商品名再向量化（去空格），提升与库中标准名（如 BrotherHAK180）的相似度
        #    extracted_name 仍保留原始写法，供后续对齐与展示使用
        search_names = [
            self._normalize_item_name(name) or name for name in item_names
        ]
        logger.info(f"步骤5：检索用归一化商品名：{search_names}（原始：{item_names}）")
        # embeddings格式：{"dense": [向量1, 向量2,...], "sparse": [向量1, 向量2,...]}
        embeddings = generate_embeddings(search_names)
        # 6、遍历每个商品名称，逐个执行向量搜索（保证结果与原始商品名一一对应）
        for i in range(len(item_names)):
            try:
                # 从批量生成的向量结果中，取出当前商品名对应的稠密向量（高维连续值，如[0.12, 0.35,...]）
                dense_vector = embeddings.get("dense")[i]  # type: ignore
                # 从批量生成的向量结果中，取出当前商品名对应的稀疏向量（键值对，如{100:0.747, 205:0.664}）
                sparse_vector = embeddings.get("sparse")[i]  # type: ignore
                # 构造Milvus混合搜索请求对象，传入稠/稀疏向量，指定返回Top5匹配结果
                # reqs返回格式：[稠密向量搜索请求, 稀疏向量搜索请求]
                reqs = create_hybrid_search_requests(
                    dense_vector, sparse_vector, limit=5
                )
                # 执行BGEM3混合向量搜索，获取数据库中的匹配结果和评分
                # 默认配置：稠/稀疏向量权重各0.8/0.2，开启评分归一化（将距离值转为0-1相似度评分）
                search_res = hybrid_search(
                    client=client,  # Milvus客户端连接实例
                    collection_name=collection_name,  # 目标向量集合名（存储商品向量的表）
                    reqs=reqs,  # 混合搜索请求对象列表
                    ranker_weights=(0.8, 0.2),  # 稠/稀疏向量评分权重配比（和为1最佳）
                    limit=5,  # 最终返回Top5匹配结果
                    norm_score=True,  # 开启评分归一化，统一评分量级为0-1
                    output_fields=[
                        "item_name"
                    ],  # 指定返回Milvus中存储的商品名字段（业务字段）
                )

                # 初始化当前商品名的匹配结果列表，存储匹配到的商品名+对应相似度评分
                matches = []
                # 校验搜索结果是否有效（非空且包含数据，适配Milvus批量搜索格式）
                if search_res and len(search_res) > 0:
                    # 遍历当前商品名的Top5匹配结果（search_res[0]为该商品的独立搜索结果集）
                    for hit in search_res[0]:
                        # 提取匹配结果中的商品名和评分，做防KeyError处理（设置默认空字典）
                        # hit格式：{"id": 数据库ID, "distance": 相似度评分, "entity": {"item_name": "标准化商品名"}}
                        matches.append(
                            {
                                "item_name": hit.get("entity", {}).get(
                                    "item_name"
                                ),  # 数据库标准化商品名
                                "score": hit.get("distance"),  # 0-1相似度评分
                            }
                        )

                # 将当前商品名的原始名称+匹配结果，封装后加入最终结果列表
                results.append(
                    {
                        "extracted_name": item_names[i],  # step4提取的原始商品名称
                        "matches": matches,  # 该商品名的Top5匹配结果（含评分）
                    }
                )
            except Exception as e:
                logger.error(f"向量搜索异常：{e}")
                continue
        # 8、返回最终的向量搜索结果列表
        return results

    @staticmethod
    def _normalize_item_name(name: str) -> str:
        """去掉空白并转小写，用于忽略空格/大小写差异的宽松匹配。"""
        return "".join((name or "").split()).lower()

    @staticmethod
    def _fuzzy_item_name_ratio(left: str, right: str) -> float:
        """归一化后的字符串相似度（0~1），用于容忍多打/少打少量字符。"""
        from difflib import SequenceMatcher

        a = NodeItemNameConfirm._normalize_item_name(left)
        b = NodeItemNameConfirm._normalize_item_name(right)
        if not a or not b:
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

    def _step_6_align_item_names(self, query_results) -> dict:
        """
        6 根据Milvus搜索评分，逐个对齐step4提取的item_names，生成「确认商品名」和「候选商品名」
        对齐规则（优先级 0 > 1 > a > c > d）：
                0  归一化后与库中商品名一致（忽略空格/大小写）→ 直接确认库中标准名
                1  归一化模糊相似度≥0.88（如 HAK180111 ≈ HAK180）→ 确认最相似的库中名
                a  评分>0.85 → 直接确认
                c  无高分时，取分数≥0.6的前3个作为候选
                d  无0.6分及以上结果 → 确认+候选均为空
        :param query_results: 列表[字典] - step5的返回结果，每个商品名的搜索匹配数据（格式同step5返回值）
        :return: 字典 - 商品名对齐结果，包含确认列表和候选列表，格式：
                 {
                     "confirmed_item_names": ["确认商品名1", "确认商品名2"],  # 去重后的确认商品名，无则空列表
                     "options": ["候选商品名1", "候选商品名2", ...]          # 去重后的候选商品名，无则空列表
                 }
        """
        # 1、初始化确认商品名列表（符合高置信度规则的商品名）
        confirmed_item_names: List[str] = []
        # 2、初始化候选商品名列表（低置信度，需用户确认的商品名）
        options: List[str] = []

        logger.info(f"步骤6：获得待处理的数据源：{query_results}")

        for res in query_results:
            # 提取原始的数据，商品名和匹配结果
            extracted_name = (res.get("extracted_name") or "").strip()  # type: ignore
            # 获取匹配的商品名，无就获取空列表
            matches = (res.get("matches") or []) or []
            if not matches:
                continue

            # 规则0：归一化精确匹配（Brother HAK180 ≈ BrotherHAK180）→ 直接确认
            norm_extracted = self._normalize_item_name(extracted_name)
            if norm_extracted:
                normalized_hit = next(
                    (
                        m
                        for m in matches
                        if self._normalize_item_name(m.get("item_name") or "")
                        == norm_extracted
                    ),
                    None,
                )
                if normalized_hit:
                    db_name = normalized_hit.get("item_name")
                    logger.info(
                        f"步骤6：归一化命中，提取名「{extracted_name}」→ 确认「{db_name}」"
                    )
                    confirmed_item_names.append(db_name)
                    continue

            # 规则1：模糊匹配（Brother HAK180111 ≈ BrotherHAK180）→ 确认最相似项
            fuzzy_ranked = sorted(
                (
                    (
                        self._fuzzy_item_name_ratio(
                            extracted_name, m.get("item_name") or ""
                        ),
                        m,
                    )
                    for m in matches
                ),
                key=lambda x: x[0],
                reverse=True,
            )
            if fuzzy_ranked and fuzzy_ranked[0][0] >= 0.88:
                best_ratio, best_match = fuzzy_ranked[0]
                db_name = best_match.get("item_name")
                logger.info(
                    f"步骤6：模糊命中(ratio={best_ratio:.3f})，"
                    f"提取名「{extracted_name}」→ 确认「{db_name}」"
                )
                confirmed_item_names.append(db_name)
                continue

            # 筛选高置信度匹配结果：评分>0.85
            high = [m for m in matches if m.get("score", 0) > 0.85]
            # 筛选中置信度匹配结果：评分≥0.6（仅高置信度为空时生效）
            mid = [m for m in matches if m.get("score", 0) >= 0.6]
            # a：所有评分高于0.85的都可以直接确认
            if high:
                for m in high:
                    confirmed_item_names.append(m.get("item_name"))
                continue
            # c：取中置信度结果的前3个，加入候选列表
            if mid:
                for m in mid[:3]:
                    options.append(m.get("item_name"))
        # 规则d: 无0.6分及以上结果 → 不做任何操作，确认+候选列表均为空
        # 返回最终对齐结果：确认列表和候选列表均做去重处理（list(set())）
        return {
            "confirmed_item_names": list(
                set(confirmed_item_names)
            ),  # 去重，避免重复确认
            "options": list(set(options)),  # 去重，避免重复候选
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
        confirmed = align_result.get("confirmed_item_names") or []
        # 从对齐结果中提取候选商品名列表，无则空列表
        options = align_result.get("options") or []
        # 分支A：有确认的商品名（高置信度，无需用户确认）
        if confirmed:
            # 收集历史消息中未关联商品名的消息ID（需批量更新关联）
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):  # 仅更新item_names为空的历史消息
                    mid = msg.get("_id")  # 提取消息唯一ID
                    if mid:
                        ids_to_update.append(str(mid))  # 转为字符串，避免ID格式问题
            # 若存在需更新的消息ID，批量更新历史消息的商品名关联
            if ids_to_update:
                # 批量更新历史消息的商品名关联
                update_message_item_names(ids_to_update, confirmed)

            # 更新会话状态：设置确认商品名、改写后的查询
            state["item_names"] = confirmed
            state["answer"] = ""
            # 返回更新后的状态
            return state

        # 分支B：无确认商品名，但有候选商品名（中置信度，需用户明确）
        if options:
            # 候选商品名拼接为字符串，格式："商品1、商品2、商品3"
            options_str = "、".join(options)
            # 构造向用户确认的提示语
            answer = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            state["item_names"] = []
            state["answer"] = answer
            # 返回更新后的状态
            return state

        state["item_names"] = []
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        # 返回更新后的状态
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
                session_id=session_id,
                role="assistant",
                text=state["answer"],
                rewritten_query=rewritten_query,
                item_names=state.get("item_names", []),
            )

            # 强制更新本次用户原始问题的关联信息（核心：补充改写查询、商品名）
            save_chat_message(
                session_id=session_id,
                role="user",
                text=state["original_query"],
                rewritten_query=rewritten_query,
                item_names=state.get("item_names", []),
                message_id=message_id,
            )
        return state
if __name__ == "__main__":

    # 初始化图状态
    init_state = {
        "original_query": "怎么开启纯净模式",
        "session_id": "test_session_002",
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm()
    # 执行节点的单元测试
    result = node_item_name_confirm(init_state)
    # 将返回的图状态进行json序列化
    result_json = format_json(result)
    # 打印结果
    print(result_json)
