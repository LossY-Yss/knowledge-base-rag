import logging
from typing import Dict

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.state import ImportGraphState


class TestNode(BaseNode):

    name = "node_test"

    def process(self, state: Dict) -> Dict:
        # self.logger.info(f"{self.name} 开始运行")
        self.log_step("process", "开始运行")
        return {"abc": 123}

if __name__ == "__main__":

    # 激活日志
    setup_logging(logging.INFO)

    test_node = TestNode()

    #使用对象()的方式相当于调用了 对象的__call__()
    test_node({"abc": 123})

