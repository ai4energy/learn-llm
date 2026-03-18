"""
Anthropic API 兼容适配器
将 OpenAI 格式转换为 Anthropic 格式
"""
from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

# VLLM API 配置
VLLM_BASE_URL = "http://192.168.0.15:8000/v1"
VLLM_MODEL = "./models/Qwen/Qwen3___5-0___8B"
VLLM_API_KEY = "dummy"


@app.route("/v1/messages", methods=["POST"])
def create_message():
    """Anthropic Messages API 兼容端点"""
    data = request.json

    # 提取 Anthropic 格式参数
    model = data.get("model", VLLM_MODEL)
    messages = data.get("messages", [])
    system = data.get("system", "")
    max_tokens = data.get("max_tokens", 4096)
    temperature = data.get("temperature", 1.0)
    stream = data.get("stream", False)

    # 转换为 OpenAI 格式
    openai_messages = []
    if system:
        openai_messages.append({"role": "system", "content": system})

    for msg in messages:
        role = msg.get("role", "user")
        if role == "assistant":
            role = "assistant"
        elif role == "human":
            role = "user"
        openai_messages.append({
            "role": role,
            "content": msg.get("content", "")
        })

    # 调用 VLLM
    try:
        response = requests.post(
            f"{VLLM_BASE_URL}/chat/completions",
            json={
                "model": model,
                "messages": openai_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream,
            },
            headers={"Authorization": f"Bearer {VLLM_API_KEY}"},
            timeout=120
        )
        response.raise_for_status()
        result = response.json()

        if stream:
            # 流式响应
            return app.response_class(
                response=stream_response(result),
                status=200,
                mimetype="text/event-stream"
            )

        # 转换为 Anthropic 格式
        assistant_msg = result["choices"][0]["message"]
        return jsonify({
            "id": f"msg_{result.get('id', 'local')}",
            "type": "message",
            "role": "assistant",
            "content": assistant_msg["content"],
            "model": model,
            "stop_reason": result["choices"][0].get("finish_reason", "end_turn"),
            "usage": {
                "input_tokens": result.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": result.get("usage", {}).get("completion_tokens", 0)
            }
        })

    except requests.exceptions.RequestException as e:
        return jsonify({"error": {"type": "api_error", "message": str(e)}}), 500


def stream_response(openai_result):
    """将 OpenAI 流式响应转换为 Anthropic 格式"""
    for choice in openai_result.get("choices", []):
        delta = choice.get("delta", {})
        content = delta.get("content", "")
        if content:
            chunk = {
                "type": "content_block_delta",
                "delta": {
                    "type": "text_delta",
                    "text": content
                }
            }
            yield f"data: {jsonify(chunk).data.decode()}\n\n"

    # 发送结束信号
    yield "data: {\"type\":\"message_stop\"}\n\n"


@app.route("/v1/models", methods=["GET"])
def list_models():
    """获取模型列表 - 兼容 Anthropic"""
    try:
        response = requests.get(f"{VLLM_BASE_URL}/models")
        result = response.json()

        anthropic_models = []
        for model in result.get("data", []):
            anthropic_models.append({
                "id": model["id"],
                "type": "model",
                "display_name": model["id"].split("/")[-1] if "/" in model["id"] else model["id"],
                "created": model.get("created", 0),
            })

        return jsonify({"models": anthropic_models})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    print("=" * 50)
    print("Anthropic API 兼容服务")
    print(f"地址: http://192.168.0.15:8001")
    print("=" * 50)
    app.run(host="0.0.0.0", port=8001, debug=False)