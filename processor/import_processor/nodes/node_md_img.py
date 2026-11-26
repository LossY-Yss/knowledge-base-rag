import base64
import io
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple, List, Deque, Dict

from PIL import Image

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
import json

from minio import Minio
from minio.deleteobjects import DeleteObject

from config.minio_config import minio_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import FileProcessingError, StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.minio_utils import get_minio_client


class NodeMdImg(BaseNode):
    """
    节点: 图片处理 (node_md_img)
    处理 Markdown 中的图片资源 (Image)。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_md_img"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        MD文件图片处理核心节点
        核心流程：
        1. 获取MD内容、文件路径、图片文件夹路径
        2. 扫描图片文件夹，筛选MD中实际引用的支持格式图片
        3. 调用多模态大模型为图片生成内容摘要
        4. 将图片上传至MinIO，替换MD中本地图片路径为MinIO访问URL，并填充图片摘要
        5. 备份原MD文件，保存处理后的新MD文件并更新状态

        必要参数：task_id、md_path、md_content
        更新参数：md_path、md_content

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 步骤1：初始化数据，获取MD核心信息
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)

        # 无图片文件夹，直接跳过图片处理逻辑
        if not images_dir.exists():
            self.logger.info(f"图片文件夹不存在，跳过图片处理：{images_dir.absolute()}")
            return state

        # 步骤2：扫描并筛选MD中引用的图片
        target_images = self._step_2_scan_images(md_content, images_dir)
        if not target_images:
            self.logger.info("未检测到MD中引用的支持格式图片，跳过后续处理")
            return state

        # 步骤3：调用多模态大模型生成图片摘要
        summaries = self._step_3_generate_summaries(md_path_obj.stem, target_images)

        # # 步骤4：上传图片至MinIO，替换MD图片路径并填充摘要
        new_md_content = self._step_4_upload_and_replace(md_path_obj.stem, target_images, summaries, md_content)


        # # 步骤5：备份并保存新MD文件
        new_md_file_name = self._step_5_backup_new_md_file(state['md_path'], new_md_content)

        # 步骤6：更新state状态值
        state["md_content"] = new_md_content
        state["md_path"] = new_md_file_name

        return state

    def _step_1_get_content(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        """
        从全局状态中提取并初始化MD处理所需核心数据
        :param state: 流程全局状态对象
        :return: 三元组(MD文件内容, MD文件路径, 图片文件夹路径)
        :raise FileNotFoundError: 当状态中无有效MD文件路径时抛出
        """
        # 1.参数非空校验
        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(
                message="md_path",
                node_name="md文件路径不能为空",
                expected_type=str
            )

        # 2.路径转换
        md_path_obj = Path(md_path)

        # 3.检查文件的有效性
        if not md_path_obj.exists():
            raise FileProcessingError(message=f"md文件路径不存在：{md_path_obj.name}不存在")

        # 4.获取md_content
        md_content = md_path_obj.read_text(encoding="utf-8")

        # 5.获取图片文件夹路径
        img_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, img_dir

    def _step_2_scan_images(self, md_content: str, images_dir: Path) -> List[Tuple[str, str, Tuple[str, str]]]:

        """
                扫描图片文件夹，过滤出「支持格式+MD中实际引用」的图片，组装处理元数据
                :param md_content: MD文件完整内容
                :param img_dir: 图片文件夹路径对象
                :return: 待处理图片列表，每个元素为(图片文件名, 图片完整路径, 图片上下文)元组
                """

        target_images = []
        # 对图片文件夹进行遍历
        for image_file in os.listdir(images_dir):

            # 1.过滤无效后缀
            file_ext = os.path.splitext(image_file)[1].lower()

            # 与合法后缀进行比较
            if file_ext not in self.config.image_extensions:
                 self.logger.info(f"图片文件扩展名不在支持列表中，跳过处理：{image_file}")
                 continue

            # 2.组装图片完整路径并转成字符串
            img_path = str(images_dir / image_file)

            # 3.查找图片在md文档中引用的上下文
            context = self._find_image_in_md(md_content, image_file)

            if not context:
                self.logger.info(f"未检测到图片引用：{image_file}")
                continue

            # 4.将查询到的图片上下文添加到待处理列表列表中
            target_images.append((image_file, img_path, context))

        return target_images



    def _find_image_in_md(self, md_content: str, image_file: str, context_len: int = 100) -> Tuple[str, str]:
        # 1.定义正则表达式
        # re.escape()函数用于转义特殊字符，确保在正则表达式中正确匹配
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")
        match = pattern.search(md_content)
        if not match:
            # 未匹配到图片引用，返回None
            return None

        # 2.截取图片上下文
        start, end = match.span()
        pre_text = md_content[max(0, start - context_len):start]
        post_text = md_content[end:min(len(md_content), end + context_len)]

        # 3.返回图片上下文元组
        return pre_text, post_text

    def _step_3_generate_summaries(self, doc_stem: str, target_images: List[Tuple[str, str, Tuple[str, str]]]) -> Dict[str, str]:
        """
        步骤3：并发为待处理图片生成内容摘要（使用ThreadPoolExecutor并发调用多模态大模型）
        相比原来的串行调用，多张图片场景下可大幅缩短总耗时
        :param doc_stem: 文档文件名（不含后缀），作为大模型prompt上下文
        :param target_images: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :return: 图片摘要字典，键：图片文件名，值：图片内容摘要
        """

        summaries = {}

        chat_model = ChatOpenAI(
            model=self.config.vl_model,
            api_key=self.config.openai_api_key,
            base_url=self.config.openai_api_base,
            temperature=self.config.llm_default_temperature,
            timeout=90,
            max_retries=2,
        )

        max_workers = min(len(target_images), 3)
        self.logger.info(f"开始并发生成图片摘要，共{len(target_images)}张图片，线程数={max_workers}")

        def _task(img_file, image_path, context):
            summary = self._summarize_image(
                image_path, root_folder=doc_stem,
                image_content=context, chat_model=chat_model
            )
            return img_file, summary

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_task, img_file, image_path, context): img_file
                for img_file, image_path, context in target_images
            }
            for future in as_completed(futures):
                try:
                    img_file, summary = future.result(timeout=180)
                    summaries[img_file] = summary
                except Exception as e:
                    failed_file = futures[future]
                    self.logger.error(f"图片 {failed_file} 摘要生成失败: {e}")
                    summaries[failed_file] = doc_stem

        self.logger.info(f"图片摘要并发生成完成，共处理{len(summaries)}张图片")
        return summaries


    def _apply_api_rate_limit(self, request_times: Deque[float], max_requests: int, window_seconds: int = 60) -> None:
        """
        通用滑动窗口API速率限制器（抽离为公共工具）
        核心逻辑：维护请求时间戳双端队列，窗口内请求数超上限则自动等待，防止触发第三方API限流
        :param request_times: 存储请求时间戳的双端队列，需外部初始化（全局/单例），跨调用复用
        :param max_requests: 速率限制窗口内的最大允许请求次数
        :param window_seconds: 速率限制滑动窗口时长，默认60秒（1分钟）
        :return: None，超出限制时会阻塞等待
        """
        # 1.记录当前时间
        current_time = time.time()

        # 2.清理滑动窗口的过期请求
        while request_times and current_time - request_times[0] >= window_seconds:
            request_times.popleft()

        # 3.窗口内请求数达到上线，请求阻塞
        if len(request_times) >= max_requests:
            # 计算需要等待的时长 = 窗口的总时长 - 窗口内第一个请求的时间
            sleep_duration = window_seconds - (current_time - request_times[0])
            if sleep_duration > 0:
                logging.getLogger().info(f"当前窗口内请求数已达到上限，等待{sleep_duration}秒后重试")
                # 等待
                time.sleep(sleep_duration)

                # 等完了
                current_time = time.time()
                while request_times and current_time - request_times[0] >= window_seconds:
                    request_times.popleft()

        # 4.记录当前请求时间，新请求入队
        request_times.append(current_time)
        logging.getLogger().info(f"{self.name}请求成功，当前窗口内请求数：{len(request_times)}")

    def _summarize_image(self, image_path: str, root_folder: str,
                         image_content: Tuple[str, str],
                         chat_model: ChatOpenAI | None = None) -> str:
        """
        调用多模态大模型生成图片内容摘要（适配LangChain工具类，复用项目统一LLM客户端）
        生成的摘要用于Markdown图片标题，严格控制50字以内中文描述
        :param image_path: 图片本地完整路径
        :param root_folder: 文档所属文件夹/主名，为大模型提供上下文
        :param image_content: 图片在MD中的上下文元组，格式(上文文本, 下文文本)
        :param chat_model: 外部传入的ChatOpenAI实例（避免重复创建）
        :return: 图片内容摘要（异常时返回默认值root_folder）
        """

        try:
            image_base64, mime_type = self._compress_image_to_base64(image_path)
            self.logger.info(
                f"图片{os.path.basename(image_path)}压缩后base64大小≈{len(image_base64) // 1024}KB，"
                f"MIME={mime_type}"
            )

            model = chat_model or ChatOpenAI(
                model=self.config.vl_model,
                api_key=self.config.openai_api_key,
                base_url=self.config.openai_api_base,
                temperature=self.config.llm_default_temperature,
                timeout=90,
                max_retries=2,
            )

            messages = [
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": f"""这是"{root_folder}"中的一个图片，图片的上文部分为"{image_content[0]}"，下文部分为"{image_content[1]}，请用中文简要总结这张图片的内容，用于 Markdown 图片标题。"""
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_base64}"
                            }
                        }
                    ]
                )
            ]

            response = model.invoke(messages)
            return response.content.strip().replace("\n", "")
        except Exception as e:
            self.logger.error(f"{image_path}调用大模型生成图片摘要失败：{e}")
            return root_folder

    def _compress_image_to_base64(self, image_path: str, max_width: int = 1024,
                                  jpeg_quality: int = 75) -> Tuple[str, str]:
        """
        将本地图片压缩后转为base64字符串，减少多模态LLM传输和处理耗时
        - 宽度超过 max_width 时等比缩放
        - 转成 JPEG（体积最小），quality=75 在清晰度和体积间取平衡
        - 若压缩后仍超过 500KB，继续降低 quality 至 50
        :param image_path: 本地图片路径
        :param max_width: 最大宽度像素
        :param jpeg_quality: JPEG 压缩质量 (1-95)
        :return: (base64字符串, MIME类型)
        """
        mime_type = "image/jpeg"

        with Image.open(image_path) as img:
            if img.mode in ("RGBA", "P", "LA"):
                img = img.convert("RGB")

            w, h = img.size
            if w > max_width:
                ratio = max_width / w
                img = img.resize((max_width, int(h * ratio)), Image.LANCZOS)

            quality = jpeg_quality
            while True:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality, optimize=True)
                size_kb = buf.tell() // 1024
                if size_kb <= 500 or quality <= 30:
                    break
                quality -= 10

            image_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return image_base64, mime_type

    def _step_4_upload_and_replace(self, doc_stem: str, target_images: List[Tuple[str, str, Tuple[str, str]]],
                                   summaries: Dict[str, str], md_content: str) -> str:
        """
        步骤4：清理MinIO旧目录 → 批量上传新图片 → 合并摘要和URL → 替换MD内容并存为新文档
        :param doc_stem: 文档文件名（不含后缀），作为MinIO上传子目录名（按文档隔离）
        :param target_images: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :param summaries: 图片摘要字典，键：图片文件名，值：内容摘要
        :param md_content: 原始MD文件内容
        :return: 图片引用替换后的新MD内容
        """

        # 1.获取MinIO客户端
        minio_client = get_minio_client()

        # 2.获取图片上传路径
        minio_dir = minio_config.img_dir
        upload_dir = f"{minio_dir}/{doc_stem}".replace(" ", "")

        # 3.清理旧目录
        self._clean_minio_dir(minio_client, upload_dir)

        # 4.批量上传
        urls = self._upload_images_batch(minio_client, upload_dir, target_images)

        # 5.合并图片摘要和URL，过滤上传失败的图片
        image_info = self._merge_summary_and_url(summaries, urls)

        # 6.替换MD内容中的本地图片引用为MinIO远程引用
        md_content = self._process_md_file(md_content, image_info)

        return md_content

    def _clean_minio_dir(self, minio_client: Minio, update_dir: str) -> None:

        try:
            # 1.获取要删除的文件列表
            object_to_delete = minio_client.list_objects(minio_config.bucket_name, update_dir)

            delete_list = [DeleteObject(obj.object_name) for obj in object_to_delete]
            errors = minio_client.remove_objects(
                minio_config.bucket_name,
                delete_list
            )

            # 2.打印错误信息
            for error in errors:
                self.logger.error(f"图片处理错误：{error}")
        except Exception as e:
            self.logger.error(f"清理MinIO旧目录失败：{e}")

    def _upload_images_batch(self, minio_client: Minio, upload_dir: str,
                             target_images: List[Tuple[str, str, Tuple[str, str]]]) -> Dict[str, str]:
        """
        批量上传待处理图片至MinIO，返回图片文件名与访问URL的映射关系
        :param minio_client: 初始化完成的MinIO客户端对象
        :param upload_dir: MinIO上传根目录
        :param target_images: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :return: 图片URL字典，键：图片文件名，值：MinIO访问URL
        """
        urls = {}
        # 元组解包
        for img_file, img_path, _ in target_images:
            # 构造MinIO对象名称
            object_name =  f"{upload_dir}/{img_file}"
            self.logger.info(f"构造MinIO对象名称完成：{object_name}")
            # 上传单张图片并获取URL
            """
            := 是 Python 3.8+ 引入的海象运算符（Walrus Operator），
            核心作用是 **「表达式内赋值 + 结果判断」一体化 **：
            在执行判断、循环等逻辑的同一个表达式中，完成变量赋值和赋值结果的使用 / 判断，
            替代传统「先赋值、后判断」的两行代码，让逻辑更简洁。
            # 传统两行写法
            img_url = upload_to_minio(minio_client, img_path, object_name)
            if img_url is not None:  # 或 if img_url:
                urls[img_file] = img_url
            """
            if img_url := self._upload_to_minio(minio_client, img_path, object_name):
                urls[img_file] = img_url

        self.logger.info(f"图片批量上传完成，成功上传{len(urls)}/{len(target_images)}张图片")
        return urls

    def _upload_to_minio(self, minio_client: Minio, local_path: str, object_name: str) -> str | None:
        """
        将单张本地图片上传至MinIO对象存储，并返回公网可访问URL
        :param minio_client: 初始化完成的MinIO客户端对象
        :param local_path: 图片本地完整路径
        :param object_name: MinIO中要存储的对象名称
        :return: 图片MinIO访问URL（上传失败返回None）
        """
        try:
            self.logger.info(f"开始上传图片至MinIO：本地路径={local_path}，MinIO对象名={object_name}")
            # 上传本地文件至MinIO（fput_object：文件流上传，适合大文件）
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,  # MinIO存储桶名（从配置读取）
                object_name=object_name,  # MinIO对象名称
                file_path=local_path,  # 本地文件路径

                # 关键规则：多后缀文件仅拆分最后一个，如test.tar.gz拆分为("test.tar", ".gz")。
                content_type=f"image/{os.path.splitext(local_path)[1][1:]}"
            )

            # 处理路径特殊字符，避免URL解析错误
            object_name = object_name.replace("\\", "%5C")

            # 根据配置选择HTTP/HTTPS协议
            protocol = "http"

            # 构造MinIO基础访问URL
            base_url = f"{protocol}://{minio_config.endpoint}/{minio_config.bucket_name}"

            # 拼接完整图片访问URL
            img_url = f"{base_url}/{object_name}"
            self.logger.info(f"图片上传成功，访问URL：{img_url}")

            return img_url
        except Exception as e:
            self.logger.error(f"图片上传MinIO失败：{local_path}，错误信息：{str(e)}")
            return None

    def _merge_summary_and_url(self, summaries: Dict[str, str], urls: Dict[str, str])-> Dict[str, Tuple[str, str]]:
        """
        合并图片摘要字典和URL字典，过滤掉上传失败无URL的图片
        :param summaries: 图片摘要字典，键：图片文件名，值：内容摘要
        :param urls: 图片URL字典，键：图片文件名，值：MinIO访问URL
        :return: 合并后的图片信息字典，键：图片文件名，值：(摘要, URL)元组
        """
        image_info = {}
        for img_file, summary in summaries.items():
            if url := urls.get(img_file):
                image_info[img_file] = (summary, url)
        return image_info

    def _process_md_file(self, md_content: str, image_info: Dict[str, Tuple[str, str]]) -> str:
        """
        核心功能：替换MD内容中的本地图片引用为MinIO远程引用
        替换规则：![原描述](本地路径) → ![图片摘要](MinIO访问URL)
        :param md_content: 原始MD文件内容
        :param image_info: 合并后的图片信息字典，键：图片文件名，值：(摘要, URL)
        :return: 替换后的新MD内容
        """

        # 遍历 image_info 字典的每一项：key=图片文件名，value=(摘要, 新URL)
        for image_file, (summary, new_url) in image_info.items():

            # 正则匹配MD图片标签，忽略大小写
            # 正则规则：![任意描述](任意路径+图片文件名+任意后缀)
            # re.escape: 转义图片文件名中的特殊字符，避免正则语法错误
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

            # 替换匹配内容：使用新摘要作为图片描述，新URL作为图片路径
            # pattern.sub(替换规则, 待替换文本)
            # md_content = ..., 替换后原地更新
            md_content = pattern.sub(lambda m: f"![{summary}]({new_url})", md_content)
            self.logger.info(f"完成MD图片引用替换：{image_file} → {new_url}")

        self.logger.info(f"MD文件图片引用替换完成，共替换{len(image_info)}处图片引用")

        return md_content

    def _step_5_backup_new_md_file(self, origin_md_path: str, md_content: str) -> str:
        """
        步骤5：将处理后的MD内容保存为新文件（原文件不变，避免数据丢失）
        新文件命名规则：原文件名 + _new.md（如test.md → test_new.md）
        :param origin_md_path: 原始MD文件完整路径
        :param md_content: 处理后的新MD内容
        :return: 新MD文件的完整路径
        """
        # 构造新文件路径：替换原后缀为 _new.md
        new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"

        # 写入新MD内容（覆盖写入，若文件已存在则更新）
        with open(new_md_file_name, "w", encoding="utf-8") as f:
            f.write(md_content)

        self.logger.info(f"处理后MD文件已保存，新文件路径：{new_md_file_name}")

        return new_md_file_name


if __name__ == "__main__":
    setup_logging()

    md_path = r"D:\chrome下载内容\output\hak180产品安全手册\hak180产品安全手册.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    init_state = {
        "md_path": md_path,
        "md_content": md_content
    }

    # 执行核心处理流程
    node_md_img = NodeMdImg()
    result = node_md_img(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))