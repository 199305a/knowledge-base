import json


from processor.import_processor.base import setup_logging
from processor.import_processor.state import ImportGraphState
from processor.import_processor.nodes.node_entry import NodeEntry
from processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.node_md_img import NodeMDImg
from processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.node_item_name_recognition import (
    NodeItemNameRecognition,
)
from processor.import_processor.nodes.node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.node_import_milvus import NodeImportMilvus

from langgraph.constants import END
from langgraph.graph import START, StateGraph


class KBImportWorkflow:
    """
    KB 导入工作流：文档处理与向量存储
    """

    def __init__(self, config=None):
        self._compiled_graph = None

    @property
    def graph(self):
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    @staticmethod
    def route_after_entry(state: ImportGraphState) -> str:
        """
        入口节点后的条件路由函数
        :param state: 当前状态
        :return: 下一个节点名称
        """
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_md_img"
        else:
            return END

    def build_graph(self):
        """
        创建图结构
        :return: 编译后的图
        """
        graph = StateGraph(ImportGraphState)
        graph.add_node("node_entry", NodeEntry())
        graph.add_node("node_pdf_to_md", NodePDFToMD())
        graph.add_node("node_md_img", NodeMDImg())
        graph.add_node("node_document_split", NodeDocumentSplit())
        graph.add_node("node_item_name_recognition", NodeItemNameRecognition())
        graph.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("node_import_milvus", NodeImportMilvus())

        graph.add_edge(START, "node_entry")

        # 4. 注册条件边
        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,
            {
                # key：路由函数的返回值，value:节点的名字
                "node_md_img": "node_md_img",
                "node_pdf_to_md": "node_pdf_to_md",
                END: END,
            },
        )
        # 5. 注册顺序边
        graph.add_edge("node_pdf_to_md", "node_md_img")
        graph.add_edge("node_md_img", "node_document_split")
        graph.add_edge("node_document_split", "node_item_name_recognition")
        graph.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)
        return graph.compile()

    def run(self, state: ImportGraphState, stream: bool = False):
        """
        统一执行入口，支持切换invoke/stream
        :param state: 初始状态
        :param stream: 是否流式输出
        :return: 执行结果
        """
        if stream:
            return self.graph.stream(state )
        return self.graph.invoke(state)


if __name__ == "__main__":

    # 启用日志
    setup_logging()
    # 定义初始状态
    init_state = {
        "import_file_path": r"/Users/kele/Desktop/用所选项目新建的文件夹 2/尚硅谷08：RAG项目/4.资料/03-设备手册汇总/doc/联想鲸鱼系列用户手册.pdf"
    }
    workflow = KBImportWorkflow()

    # 方式1：实例化后使用（推荐方式，可复用）
    for event in workflow.run(init_state, stream=True):
        print(f"state: {event}")

    # 方式2：非流式执行
    final_state = workflow.run(init_state, stream=False)
    print(json.dumps(final_state, ensure_ascii=False, indent=4))

    # 打印编译后的图结构
    workflow.graph.get_graph().print_ascii()
