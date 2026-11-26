import json
import logging

from minio import Minio

from config.minio_config import minio_config
from processor.import_processor.base import setup_logging

try:
    setup_logging()
    # 1.创建客户端连接对象
    minio_client = Minio(
        access_key=minio_config.access_key,
        secret_key=minio_config.secret_key,
        endpoint=minio_config.endpoint,
        # 关闭安全连接
        secure=False,
    )

    # 2.检查存储桶是否存在
    found = minio_client.bucket_exists(minio_config.bucket_name)

    if not found:
        minio_client.make_bucket(minio_config.bucket_name)

    # 3.定义访问权限
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"AWS": "*"},
                "Action": "s3:GetObject",
                "Resource": f"arn:aws:s3:::{minio_config.bucket_name}/*",
            },
        ],
    }

    minio_client.set_bucket_policy(minio_config.bucket_name, json.dumps(policy))

except Exception as e:
    logging.getLogger().error(f"MinIO 连接失败: {e}")


def get_minio_client():
    return minio_client

if __name__ == "__main__":
    minio_client = get_minio_client()
