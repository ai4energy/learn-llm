"""
VLLM OpenAI API 服务启动脚本
"""
import subprocess
import sys

# 配置
MODEL_PATH = "./models/Qwen/Qwen3___5-0___8B"
HOST = "0.0.0.0"
PORT = 8000
DTYPE = "half"
GPU_MEMORY_UTILIZATION = 0.8
MAX_MODEL_LEN = 2048

# 允许跨域
CORS_ALLOW_ORIGINS = "*"


def main():
    cmd = [
        "vllm",
        "serve",
        MODEL_PATH,
        "--dtype", DTYPE,
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--host", HOST,
        "--port", str(PORT),
    ]

    print(f"启动命令: {' '.join(cmd)}")
    print(f"API 地址: http://localhost:{PORT}")
    print(f"文档地址: http://localhost:{PORT}/docs")
    print("\n按 Ctrl+C 停止服务\n")

    subprocess.run(cmd)


if __name__ == "__main__":
    main()