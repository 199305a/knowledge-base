# # from dataclasses import dataclass, field


# # @dataclass
# # class User:
# #     # 1. 必需字段：没有默认值，创建实例时必须提供
# #     username: str

# #     # 2. 简单默认值：适用于不可变类型 (str, int, float等)
# #     age: int = 18

# #     # 3. 动态默认值：适用于可变类型 (list, dict等)，防止实例间共享状态
# #     tags: list = field(default_factory=list)


# # print("--- 测试 1: 只提供必需字段 ---")
# # user1 = User("Alice")
# # print(f"user1: {user1}")
# # print("\n--- 测试 2: 提供所有字段 ---")
# # user2 = User("Bob", 25, ["developer", "pythonist"])
# # print(f"user2: {user2}")
# # print("\n--- 测试 3: 验证可变默认值的独立性 ---")
# # # 这是使用 field(default_factory=list) 的关键原因
# # user3 = User("Charlie")
# # user4 = User("David")
# # # 修改 user3 的 tags 列表
# # user3.tags.append("new_tag")
# # print(f"user3.tags: {user3.tags}")
# # print(f"user4.tags: {user4.tags}")


# # from processor.import_processor.nodes.exceptions import MilvusError, ValidationError


# # try:
# #     raise ValidationError("数据类型不匹配")
# # except Exception as e:
# #     raise MilvusError(node_name="import_milvus", cause=e, message="向量写入失败")
# import logging
# from typing import Dict


# from processor.import_processor.nodes.base import BaseNode, setup_logger
# from processor.import_processor.nodes.exceptions import ImportProcessError
# # --- 定义测试节点 (继承 BaseNode) ---
# class NodeTest(BaseNode):
#     name = "test_node"  # 覆盖基类的 name

#     def process(self, state: Dict) -> Dict:
#         """
#         实现具体的 process 逻辑。
#         这里我们简单地修改状态，添加一个键值对，并记录一个步骤日志。
#         """
#         # 模拟业务逻辑：修改状态
#         state["processed_by"] = self.name

#         # 使用基类提供的 log_step 方法
#         self.log_step("数据清洗", "移除空值完成")

#         return state
# if __name__ == "__main__":

#     setup_logger()

#     node = NodeTest()

#     initial_state = {"data": "test", "status": "raw"}
#     print("初始状态:", initial_state)
#     print("\n开始执行节点...\n")

#     result = node(initial_state)
#     print("\n最终状态:", result)
# import json
# import logging
# from processor.import_processor.base import setup_logging
# from processor.import_processor.nodes.node_md_img import NodeMDImg
# from processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD

# if __name__ == "__main__":

#     setup_logging()
#     md_path = r"/Users/kele/Desktop/用所选项目新建的文件夹 2/尚硅谷08：RAG项目/4.资料/03-设备手册汇总/doc/华为平板 C7 用户指南-(DBY-W09,HarmonyOS 2_01,ZH-CN).pdf"

#     init_state = {
#     "pdf_path": md_path,
#     "file_dir": "/Users/kele/Desktop/output/"  # 按需填目录，不要求就空字符串
#     }

#     # 执行核心处理流程
#     node_pdf_to_md = NodePDFToMD()
#     result = node_pdf_to_md(init_state)

#     logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))


# MD图片处理节点


# import json
# import logging

import re

from dotenv.main import logger

# from langchain_openai import ChatOpenAI
# from config.lm_config import lm_config
# from config.minio_config import minio_config
# from utils.minio_utils import get_minio_client

# from processor.import_processor.base import setup_logging
# from processor.import_processor.nodes.node_md_img import NodeMDImg


if __name__ == "__main__":

    # setup_logging()
    # md_path = r"/Users/kele/Desktop/用所选项目新建的文件夹 2/尚硅谷08：RAG项目/4.资料/03-设备手册汇总/doc/华为平板 C7 用户指南-(DBY-W09,HarmonyOS 2_01,ZH-CN).md"
    # with open(md_path, "r", encoding="utf-8") as f:
    #     md_content = f.read()

    # init_state = {"md_path": md_path, "md_content": md_content}

    # # 执行核心处理流程
    # node_md_img = NodeMDImg()
    # result = node_md_img(init_state)

    # logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))

    # chat_model = ChatOpenAI(
    #     model=lm_config.vl_model,
    #     api_key=lm_config.api_key,
    #     base_url=lm_config.base_url,
    #     temperature=lm_config.llm_temperature,
    # )
    # messages = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {
    #                 "type": "text",
    #                 "text": "hello",
    #             },
    #         ],
    #     }
    # ]
    # response = chat_model.invoke(messages)
    # print(response.content.strip().replace("\n", ""))
    # 获取MinIO客户端
    # minio_client = get_minio_client()

    # # # 构造上传目录，去除文件名中的空格
    # minio_img_dir = minio_config.img_dir
    # upload_dir = f"{minio_img_dir}/{"123.txt"}".replace(" ", "")

    # stripped_line = "````123~~~abc```````"

    # # 方法2: 保持原有的 match 方式，但更清晰
    # code_block_marker_match = re.match(r'^(`{3,}|~{3,}).*?(`{3,}|~{3,}).*?(`{3,}|~{3,})$', stripped_line)
    # if code_block_marker_match:
    #     marker1 = code_block_marker_match.group(1)
    #     marker2 = code_block_marker_match.group(2)
    #     marker3 = code_block_marker_match.group(3)
    #     print("\n原有方法结果:")
    #     print(f"标记1: {marker1}")
    #     print(f"标记2: {marker2}")
    #     print(f"标记3: {marker3}")
    from utils.embedding_utils import get_bge_m3_ef

    model = get_bge_m3_ef()
    texts = ["测试", "test"]
    embeddings = model.encode_documents(texts)

    # 稠密向量获取
    dense_obj = embeddings["dense"]
    dense_list = [emb.tolist() for emb in dense_obj]
    logger.info(dense_list)
    # 稀疏向量获取：解析为字典格式（适配序列化/存储）
    sparse_obj = embeddings["sparse"]
    processed_sparse = []
    for i in range(len(texts)):
           # 提取第i个文本的稀疏向量索引
        sparse_indices = sparse_obj.indices[sparse_obj.indptr[i]:sparse_obj.indptr[i+1]].tolist()
        # 提取第i个文本的稀疏向量数据
        sparse_data = sparse_obj.data[sparse_obj.indptr[i]:sparse_obj.indptr[i+1]].tolist()
        # 将稀疏向量索引和数据打包为字典
        sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
        # 将字典添加到处理后的稀疏向量列表中
        processed_sparse.append(sparse_dict)
    logger.info(processed_sparse)
     
