from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
import json

# 自动下载模型时，指定使用modelscope
os.environ['VLLM_USE_MODELSCOPE'] = 'True'

# 配置 - modelscope 下载后路径有转换
MODEL_PATH = "./models/Qwen/Qwen3___5-0___8B"
MAX_MODEL_LEN = 2048  # 小模型不需要太大
MAX_TOKENS = 512


def get_completion(prompts, model, tokenizer=None, temperature=0.6, top_p=0.95, top_k=20, min_p=0, max_tokens=512):
    stop_token_ids = [151645, 151643]
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids
    )
    llm = LLM(
        model=model,
        tokenizer=tokenizer,
        max_model_len=MAX_MODEL_LEN,
        trust_remote_code=True,
        dtype="half",
        gpu_memory_utilization=0.8,  # 降低显存占用
    )
    outputs = llm.generate(prompts, sampling_params)
    return outputs


if __name__ == "__main__":
    model = MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)

    prompt = "给我一个关于大模型的简短介绍。"
    messages = [{"role": "user", "content": prompt}]

    # Qwen3.5 小模型不支持 enable_thinking 参数
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    outputs = get_completion(text, model, tokenizer=None, temperature=0.6, top_p=0.95, top_k=20, min_p=0)

    for output in outputs:
        generated_text = output.outputs[0].text
        print(f"Response: {generated_text}")