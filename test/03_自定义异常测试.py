from processor.import_processor.exceptions import ValidationError

print("开始测试异常")

try:
    raise ValidationError(message="这是一个自定义异常")
except Exception as e:
    raise ValidationError(
        message="这是一个自定义异常",
        node_name="测试节点",
        cause=e
    )
