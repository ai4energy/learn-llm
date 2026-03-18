"""
调用 vllm API 的客户端脚本
使用 OpenAI SDK (vllm 提供 OpenAI 兼容 API)
"""
from openai import OpenAI

# 配置 - WSL 环境需要用 IP
BASE_URL = "http://192.168.0.15:8000/v1"
API_KEY = "dummy"  # vllm 不需要真实 key

# 模型名称 (从 /v1/models 获取)
MODEL_NAME = "./models/Qwen/Qwen3___5-0___8B"

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)


def chat(prompt: str, model: str = None) -> str:
    """发送对话请求"""
    if model is None:
        model = MODEL_NAME
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def main():
    print("=" * 50)
    print("VLLM API 客户端测试")
    print(f"API 地址: {BASE_URL}")
    print("=" * 50)

    # 测试 1: 简单对话
    print("\n[测试 1] 简单对话")
    result = chat("你好，请用一句话介绍自己")
    print(f"回复: {result}")

    # 测试 2: 多轮对话
    print("\n[测试 2] 多轮对话")
    messages = [
        {"role": "user", "content": "什么是大语言模型？"},
    ]
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,
    )
    assistant_msg = response.choices[0].message.content
    print(f"用户: 什么是大语言模型？")
    print(f"助手: {assistant_msg}")

    # 继续对话
    messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": "它和传统模型有什么区别？"})

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )
    print(f"用户: 它和传统模型有什么区别？")
    print(f"助手: {response.choices[0].message.content}")

    print("\n" + "=" * 50)
    print("测试完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()