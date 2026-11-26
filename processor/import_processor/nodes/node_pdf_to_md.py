import json
import logging
import shutil
import time
import zipfile

from pathlib import Path

import requests

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, ConfigurationError, \
    PdfConversionError
from processor.import_processor.state import ImportGraphState


class NodePdfToMd(BaseNode):

    """
    将pdf文件转换为md文件
    """
    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):

        # 1.参数校验并返回path结果
        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)

        # 2.将pdf上传到MinerU并轮询结果最后得到解压文件路径
        zip_url = self._step_2_upload_and_poll(pdf_path_obj)
        self.logger.info(f"MinerU返回的ZIP包URL：{zip_url}")

        # 3.下载ZIP包并解压并且得到md的绝对路径
        md_path = self._step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)

        # 4.将md文件的内容读取出来
        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        # 5.返回结果
        state["md_content"] = md_content
        state["md_path"] = str(md_path)
        return state

    def _step_1_validate_paths(self, state: ImportGraphState):
        """
        步骤1：校验PDF文件路径和输出目录
        核心职责：参数非空校验 | 路径转换 | PDF文件有效性检验 | 输出目录自动创建
        返回：合法的PDF文件path对象，输出目录path对象
        异常：ValueError（参数缺失），FileNotFoundException（文件无效）
        :param state:
        :return:
        """
        # 1.参数的非空检验
        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise StateFieldError(field_name="pdf_path", message="PDF文件路径不能为空", expected_type=str)

        file_dir = state.get("file_dir")
        if not file_dir:
            raise StateFieldError(field_name="file_dir", message="输出目录不能为空", expected_type=str)

        # 2.路径转换
        pdf_path_obj = Path(pdf_path)
        file_dir_obj = Path(file_dir)

        # 3.pdf是否存在
        if not pdf_path_obj.exists():
            raise FileProcessingError(f"PDF文件不存在：{pdf_path_obj.name}")

        # 4.输出目录不存在则创建
        if not file_dir_obj.exists():
            file_dir_obj.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"创建输出目录：{file_dir_obj}")

        return pdf_path_obj, file_dir_obj

    def _step_2_upload_and_poll(self, pdf_path_obj: Path):
        """
        步骤2：上传PDF至MinerU并轮询解析任务状态
        核心流程：配置校验 → 获取上传链接 → 文件上传 → 任务轮询（直至完成/失败/超时）
        参数：pdf_path_obj-已校验的PDF Path对象
        返回：解析结果ZIP包下载链接full_zip_url
        异常：ValueError(配置缺失)、RuntimeError(请求/上传失败)、TimeoutError(任务超时)
        """
        # 1、参数校验
        if not self.config.mineru_base_url or not self.config.mineru_api_token:
            raise ConfigurationError("MinerU配置缺失：请在 .env 文件中正确配置 MINERU_API_TOKEN 和 MINERU_BASE_URL 参数")
        self.logger.info(f"【配置校验】MinerU配置校验成功，开始处理文件：{pdf_path_obj.name}")

        # 2.调用远程接口，实现文件上传
        # 2.1组织上传需要的数据
        token = self.config.mineru_api_token
        url = f"{self.config.mineru_base_url}/file-urls/batch"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        data = {
            "files": [
                {"name": pdf_path_obj.name, "data_id": "abcd"}
            ],
            "model_version": "vlm"
        }

        # 2.2发送请求
        response = requests.post(url, headers=header, json=data, timeout=30)

        # 2.3获取响应结果
        if response.status_code != 200:
            raise PdfConversionError('获取上传链接失败. 响应状态:{} ,响应结果:{}'.format(response.status_code, response))

        result = response.json()
        if result["code"] != 0:
            raise PdfConversionError('获取上传链接失败. 返回数据:{}'.format(result["msg"]))

        # 2.4获取上传链接
        batch_id = result["data"]["batch_id"]
        urls = result["data"]["file_urls"]

        # 3.上传文件
        with open(pdf_path_obj, "rb") as f:
            res_upload = requests.put(urls[0], data=f, timeout=120)
            if res_upload.status_code != 200:
                raise PdfConversionError(f'{urls[0]}文件上传失败. ')
            self.logger.info(f"文件上传成功! ")

        # 4.获取解析结果
        poll_url = f"{self.config.mineru_base_url}/extract-results/batch/{batch_id}"

        # 轮询获取
        start_time = time.time() # 记录当前时间
        timeout_seconds = 600
        poll_interval = 1
        self.log_step(step_name="轮询开始", message=f"超时时间：{timeout_seconds}秒，轮询间隔：{poll_interval}秒, 任务ID：{batch_id}")

        while True:
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout_seconds:
                raise TimeoutError(f"任务{batch_id}超时，已轮询{elapsed_time:.2f}秒")

            # 获取任务结果
            try:
                poll_res = requests.get(poll_url, headers=header, timeout=5)
            except Exception as e:
                self.logger.warning(f"网络请求异常，{poll_interval}s后重试，任务ID：{batch_id}")
                self.logger.warning(f"异常信息：{str(e)}")
                time.sleep(poll_interval) # 等待轮询间隔
                continue

            if poll_res.status_code != 200:
                raise PdfConversionError(f'[任务轮询]失败，状态码：{poll_res.status_code}')

            poll_res_json = poll_res.json()
            if poll_res_json['code'] != 0:
                raise PdfConversionError(f'[任务轮询]失败，返回数据：{poll_res_json}')

            extract_results = poll_res_json['data']['extract_result']
            extract_result = extract_results[0]

            # 获取任务状态
            data_state = extract_result["state"]
            if data_state == "done":
                self.log_step(
                    step_name="任务轮询",
                    message=f"任务{batch_id}解析完成，状态：{data_state}"
                )

                full_zip_url = extract_result["full_zip_url"]
                self.log_step(
                    step_name="任务轮询",
                    message=f"任务{batch_id}解析完成，状态：{data_state}，解析结果ZIP包下载链接：{full_zip_url}"
                )

                return full_zip_url

            elif data_state == "failed":
                raise PdfConversionError(f"任务{batch_id}解析失败，错误信息：{extract_result['err_msg']}")

            else:
                self.log_step(
                    step_name="任务轮询",
                    message=f"任务{batch_id}解析中，已耗时{elapsed_time:.2f}秒，状态：{data_state}"
                )
                time.sleep(poll_interval)

    def _step_3_download_and_extract(self, zip_url: str, output_dir_obj: Path, pdf_stem: str):

        response = requests.get(zip_url, timeout=60)
        if response.status_code != 200:
            raise PdfConversionError(f'{zip_url}文件下载失败. 响应状态:{response.status_code} ,响应结果:{response.text}')

        # 定义本地保存的路径
        zip_save_path = output_dir_obj / f"{pdf_stem}.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)

        self.logger.info(f"文件下载成功! {zip_save_path}")

        # 2.解压文件包
        extract_target_dir = output_dir_obj / f"{pdf_stem}"

        # 删除已有目录
        if extract_target_dir.exists():
            shutil.rmtree(extract_target_dir)

        # 创建新目录
        extract_target_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_save_path, 'r') as zip_file_obj:
            zip_file_obj.extractall(extract_target_dir)

        self.log_step(step_name="文件解压", message=f"文件解压成功! {extract_target_dir}")

        target_md_file = extract_target_dir / "full.md"
        new_md_path = target_md_file.with_name(f"{pdf_stem}.md")
        target_md_file.rename(new_md_path)

        return str(new_md_path.absolute())

if __name__ == "__main__":
    # 激活日志
    setup_logging(logging.INFO)

    init_state={
        "pdf_path": r"D:\chrome下载内容\04-设备手册汇总\doc\hak180产品安全手册.pdf",
        "file_dir": r"D:\chrome下载内容\output"
    }
    node_pdf_to_md = NodePdfToMd()

    result = node_pdf_to_md(init_state)

    json_state = json.dumps(result, ensure_ascii=False, indent=4)
    logging.getLogger().info(json_state)