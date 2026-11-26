from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.base import setup_logging
from processor.import_processor.nodes.node_entry import NodeEntry
from processor.import_processor.nodes.node_pdf_to_md import NodePdfToMd
from processor.import_processor.nodes.node_md_img import NodeMdImg
from processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.node_bge_embedding import NodeBgeEmbedding
from processor.import_processor.nodes.node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState


class KBImportWorkflow:

    def __init__(self):
        """
        初始化工作流对象
        """
        self._compiled_graph = None

    @property
    def graph(self):
        """
        延迟加载（懒加载）：只在第一次使用工作流对象的时候编译图
        :return:
        """
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph


    def build_graph(self):

        # 1.初始化图（工作流）
        graph = StateGraph(ImportGraphState)

        # 2.在图中注册节点
        # 2.1创建节点
        node_entry = NodeEntry()
        node_pdf_to_md = NodePdfToMd()
        node_md_img = NodeMdImg()
        node_document_split = NodeDocumentSplit()
        node_item_name_recognition = NodeItemNameRecognition()
        node_bge_embedding = NodeBgeEmbedding()
        node_import_milvus = NodeImportMilvus()

        # 2.2注册节点
        graph.add_node("node_entry", node_entry) # 入口节点：任务分发
        graph.add_node("node_pdf_to_md", node_pdf_to_md) # 将pdf文件转换为md文件
        graph.add_node("node_md_img", node_md_img) # 解析文档中图片的含义，并将其嵌入文档中
        graph.add_node("node_document_split", node_document_split) # 对文档进行分割
        graph.add_node("node_item_name_recognition", node_item_name_recognition) # 识别文档中的项目名称
        graph.add_node("node_bge_embedding", node_bge_embedding) # 将嵌入文档转换为BGE向量
        graph.add_node("node_import_milvus", node_import_milvus) #

        # 3.设置入口节点
        graph.set_entry_point("node_entry")

        # 4.注册条件边
        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,

        {
                "node_pdf_to_md": "node_pdf_to_md",
                "node_md_img": "node_md_img",
                END: END
            }
        )

        # 5.注册顺序边
        graph.add_edge("node_pdf_to_md", "node_md_img")
        graph.add_edge("node_md_img", "node_document_split")
        graph.add_edge("node_document_split", "node_item_name_recognition")
        graph.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)

        # 6.编译工作流
        return graph.compile()

    @staticmethod
    def route_after_entry(state: ImportGraphState) -> str:
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_md_img"
        else:
            return END

    def run(self, state: ImportGraphState, stream: bool = False):

        if stream:
            # return self.graph.stream(state, stream_mode="values")
            return self.graph.stream(state)
        else:
            return self.graph.invoke(state)

if __name__ == "__main__":
    from processor.import_processor.state import ImportGraphState

    # 激活日志记录
    setup_logging()

    init_state = {"import_file_path": "test.pdf"}
    workflow = KBImportWorkflow()

    final_state = workflow.run(init_state)

    print(final_state)

    # 打印编译后的图结构
    workflow.graph.get_graph().print_ascii()
