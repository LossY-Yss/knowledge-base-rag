import json
import logging
from pathlib import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, ValidationError
from processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):

    """
    入口节点：任务分发
    """

    def process(self, state: ImportGraphState):

        # 1.从state中获取文件的绝对路径
        import_file_path = state.get("import_file_path")
        if not import_file_path:
            raise StateFieldError(field_name="import_file_path", message="文件路径不能为空", expected_type=str)

        # 2.将import_file_path转换为Path对象
        import_file_path_obj = Path(import_file_path)

        if not import_file_path_obj.exists():
            raise FileProcessingError(message=f"{import_file_path_obj.name}文件不存在")

        # 3.判断文件后缀
        if import_file_path_obj.suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif import_file_path_obj.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError(message=f"{import_file_path_obj.name}文件后缀不支持")
        state["file_title"] = import_file_path_obj.stem

        return state




# 单元测试
if __name__ == "__main__":

    setup_logging()

    # 初始化状态
    init_state = {
        "import_file_path": r"C:\Users\Supreme\Desktop\面试\简历1.pdf"
    }

    # 创建节点对象
    node_entry = NodeEntry()
    result = node_entry(init_state)

    json_state = json.dumps(result, ensure_ascii=False, indent=4)

    print(json_state)
    logging.getLogger().info(json_state)
