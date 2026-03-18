"""
Qwen3.5 模型下载脚本
使用 ModelScope 下载模型
"""
from modelscope import snapshot_download
import os

# 配置
MODEL_ID = "Qwen/Qwen3.5-0.8B"
CACHE_DIR = "./models"
REVISION = "master"

def download_model():
    print(f"正在下载模型: {MODEL_ID}")
    print(f"保存目录: {os.path.abspath(CACHE_DIR)}")

    try:
        model_dir = snapshot_download(
            MODEL_ID,
            cache_dir=CACHE_DIR,
            revision=REVISION,
        )
        print(f"\n下载完成!")
        print(f"模型路径: {model_dir}")
        return model_dir
    except Exception as e:
        print(f"下载失败: {e}")
        raise

if __name__ == "__main__":
    download_model()