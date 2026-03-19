"""
TCM LLM Reasoning with GLM API (智谱AI)

使用智谱AI的大语言模型进行中医推理。
支持多线程并发调用，提高处理速度。

使用 OpenAI 兼容方式: pip install openai

API文档: https://open.bigmodel.cn/dev/api
模型列表:
  - glm-5: 最新模型（推荐）
  - glm-4: 通用模型
  - glm-4-flash: 快速模型
  - glm-4-plus: 增强模型
  - glm-4-air: 经济模型

使用示例:
  python tcm_main_api_glm.py \
    --retriever_output /path/to/retrieval_result.pth \
    --api_key your_zhipuai_api_key \
    --model glm-5 \
    --concurrent 30
"""
import os
import json
import time
import threading
from tqdm import tqdm
from datetime import datetime
from openai import OpenAI
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# ------------------ 读取 retriever 输出并清洗 ------------------
def load_retriever_output(path):
    import torch
    data = torch.load(path)
    samples = []

    for sample_id, v in data.items():

        # 清洗 scored_triples：保留 score，并保留三位小数
        clean_triples = []
        for triple in v.get("scored_triples", []):
            if len(triple) >= 4:
                h, r, t, score = triple[:4]
                score = round(float(score), 3)  # → 保留三位小数
                clean_triples.append((h, r, t, score))

        samples.append({
            "id": sample_id,
            "triples": clean_triples,              # 用新的字段，不再叫 scored_triples
            "q_entity": v.get("q_entity", []),
            "a_entity": v.get("a_entity", []),
            "question": v.get("question", ""),
        })
    return samples


# ------------------ 格式化三元组为文本 ------------------
def triples_to_text(triples):
    lines = []
    for h, r, t, s in triples:   # 直接按四元组解包
        lines.append(f"{h}-{r}->{t} (score={s})")
    return "\n".join(lines)

# ------------------ 构造 LLM prompt ------------------
def build_prompt(question, triples):
    triples_text = triples_to_text(triples)
    prompt = f"""
你是一名中医知识图谱推理助手。
下面是从知识图谱中检索到的相关信息（结构化三元组）：

{triples_text}

请基于以上知识推理回答下面的问题：

问题：{question}

请给出你的中医推理解释，并最终给出明确答案，最终推荐的中药统一格式为"ans:[中药1,中药2,……]"。注意：每个问题推荐的中药不超过 20 种。
"""
#     prompt = f"""
#     你是一名中医知识图谱推理助手。

# 下面是从知识图谱中检索到的相关三元组（格式：症状-关系->中药 (score=数值)）：
# {triples_text}

# 请执行逐步推理（慢思考），严谨分析但不要省略推理步骤：

# 【推理步骤】
# 1. 根据三元组推断当前症状可能涉及的证候（如火热、湿毒、气滞、瘀血等）。
# 2. 对每个证候：
#    - 说明该证候为何出现（结合症状逻辑）。
#    - 从提供的三元组中挑选相关中药，并按照 score 从高到低排序。
#    - 给出“核心药”（强相关，高 score）与“辅助药”（中等 score）。
# 3. 汇总所有证候的候选中药，进行再次筛选：
#    - 保留与最多证候重复出现的药；
#    - 优先保留 score ≥ 0.1 的药；
#    - 去除重复药材；
#    - 限制最终药材数量 ≤ 20。

# 【最终输出格式要求（非常重要）】
# - 推理过程请正常输出。
# - 最终答案必须单独一行输出，格式为：

# ans:[药材1, 药材2, 药材3, ...]

# 严格保持此格式，不得添加多余说明、符号或换行。

# 现在开始推理并作答。
#     """
    return prompt


# ------------------ 线程安全组件 ------------------
class ThreadSafeFileWriter:
    """线程安全的文件写入器"""
    def __init__(self, file_path):
        self.file_path = file_path
        self.lock = threading.Lock()

    def write(self, content):
        """线程安全的写入操作"""
        with self.lock:
            with open(self.file_path, 'a', encoding='utf-8') as f:
                f.write(content)


class ThreadSafeStatistics:
    """线程安全的统计追踪"""
    def __init__(self):
        self.lock = threading.Lock()
        self.success_count = 0
        self.error_count = 0
        self.total_tokens = 0

    def increment_success(self, token_count=0):
        with self.lock:
            self.success_count += 1
            self.total_tokens += token_count

    def increment_error(self):
        with self.lock:
            self.error_count += 1

    def get_stats(self):
        with self.lock:
            return {
                'success': self.success_count,
                'error': self.error_count,
                'tokens': self.total_tokens
            }

# ------------------ 调用 LLM API ------------------
def call_llm_api(client, model, messages, max_retries=3):
    """调用智谱AI GLM API，支持重试"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.6,
                max_tokens=2048
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"  ⚠️ API 调用失败，{wait_time}秒后重试... (错误: {e})")
                time.sleep(wait_time)
            else:
                raise e

# ------------------ 工作线程函数 ------------------
def process_sample_worker(sample, client, model, file_writer, log_writer, stats):
    """处理单个样本的线程工作函数"""
    sample_id = sample["id"]
    question = sample["question"]
    triples = sample["triples"]

    # 构建 prompt
    prompt = build_prompt(question, triples)
    messages = [
        {"role": "system", "content": "你是一名中医知识图谱推理助手。"},
        {"role": "user", "content": prompt}
    ]

    start_time = time.time()
    try:
        # API 调用
        pred = call_llm_api(client, model, messages)
        elapsed_time = time.time() - start_time

        # 计算 tokens
        prompt_tokens = len(prompt) // 2
        completion_tokens = len(pred) // 2

        # 更新统计
        stats.increment_success(prompt_tokens + completion_tokens)

        # 写入日志
        log_entry = f"""
{'='*80}
Sample ID: {sample_id}
Status: SUCCESS
Timestamp: {datetime.now().isoformat()}
Elapsed Time: {elapsed_time:.2f}s
Tokens (approx): prompt={prompt_tokens}, completion={completion_tokens}

{'-'*80}
【Prompt】
{prompt}

{'-'*80}
【Response】
{pred}
"""
        log_writer.write(log_entry)

        # 返回结果
        result = {
            "id": sample_id,
            "question": question,
            "triples": triples,
            "prediction": pred
        }

        return result, True

    except Exception as e:
        elapsed_time = time.time() - start_time
        stats.increment_error()

        # 写入错误日志
        log_entry = f"""
{'='*80}
Sample ID: {sample_id}
Status: ERROR: {e}
Timestamp: {datetime.now().isoformat()}
Elapsed Time: {elapsed_time:.2f}s

{'-'*80}
【Prompt】
{prompt}
"""
        log_writer.write(log_entry)

        # 返回错误结果
        result = {
            "id": sample_id,
            "question": question,
            "triples": triples,
            "prediction": f"推理失败: {str(e)}"
        }

        return result, False


# ------------------ 主函数 ------------------
def main():
    parser = argparse.ArgumentParser(description="TCM LLM Reasoning with GLM API")
    parser.add_argument("--retriever_output", type=str, default="/mnt/local/wxy/herb_rec+kg/SubgraphRAG-main/retrieve/tcm_retriever_Mar17-09:26:20/retrieval_result_tcm_50trples.pth",
                        help="Path to retriever output (.pth file)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for predictions (default: auto-generated)")
    parser.add_argument("--api_key", type=str, default="ed40c8eb9e204bbaab46efa550c01209.eIMVPFZ7GGIUSaIR",
                        help="ZhipuAI/GLM API key")
    parser.add_argument("--model", type=str, default="glm-5",
                        choices=["glm-5", "glm-4", "glm-4-flash", "glm-4-plus", "glm-4-air"],
                        help="Model name (default: glm-5)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for processing")
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="Directory for saving LLM interaction logs")
    parser.add_argument("--concurrent", type=int, default=1,
                        help="Number of concurrent threads (default: 10)")

    args = parser.parse_args()

    # 创建日志目录
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 初始化智谱AI客户端（使用OpenAI兼容方式）
    client = OpenAI(
        api_key=args.api_key,
        base_url="https://open.bigmodel.cn/api/paas/v4"
    )

    print(f"✓ 智谱AI客户端初始化完成")
    print(f"  Model: {args.model}")
    print(f"  API: https://open.bigmodel.cn/api/paas/v4")

    # 加载检索结果
    print(f"\n[1] 加载检索结果: {args.retriever_output}")
    samples = load_retriever_output(args.retriever_output)
    print(f"  样本数: {len(samples)}")

    # 初始化线程安全组件
    if args.output:
        output_path = args.output
    else:
        os.makedirs("./results", exist_ok=True)
        output_path = f"./results/predictions_glm_{timestamp}.jsonl"

    log_path = os.path.join(args.log_dir, f"llm_interactions_glm_{timestamp}.txt")

    # 创建空文件
    with open(output_path, 'w', encoding='utf-8') as f:
        pass
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"TCM LLM Reasoning Log (GLM API) - Started at {datetime.now().isoformat()}\n")
        f.write(f"Model: {args.model}\n")
        # f.write(f"API Base: {args.api_base}\n")
        f.write(f"Concurrent threads: {args.concurrent}\n\n")

    file_writer = ThreadSafeFileWriter(output_path)
    log_writer = ThreadSafeFileWriter(log_path)
    stats = ThreadSafeStatistics()

    # 处理每个样本（使用线程池）
    total_samples = len(samples)
    print(f"\n[2] 开始 LLM 推理 (并发处理: {args.concurrent} 线程)...")
    print(f"{'='*80}")

    with ThreadPoolExecutor(max_workers=args.concurrent, thread_name_prefix="tcm_worker") as executor:
        # 提交所有任务
        future_to_sample = {
            executor.submit(
                process_sample_worker,
                sample,
                client,
                args.model,
                file_writer,
                log_writer,
                stats
            ): sample for sample in samples
        }

        # 处理完成的任务
        with tqdm(total=total_samples, desc="Processing") as pbar:
            for future in as_completed(future_to_sample):
                try:
                    result, success = future.result()
                    # 写入结果文件
                    file_writer.write(json.dumps(result, ensure_ascii=False) + "\n")

                    # 更新进度
                    current_stats = stats.get_stats()
                    pbar.update(1)
                    pbar.set_postfix({
                        'Success': current_stats['success'],
                        'Errors': current_stats['error'],
                        'Tokens': f"{current_stats['tokens']:,}"
                    })

                except Exception as e:
                    print(f"\n❌ Task failed: {e}")
                    import traceback
                    traceback.print_exc()

    # 打印最终统计
    final_stats = stats.get_stats()
    print(f"\n{'='*80}")
    print(f"✓ 推理完成！")
    print(f"  总样本数: {total_samples}")
    print(f"  成功: {final_stats['success']}")
    print(f"  失败: {final_stats['error']}")
    print(f"  总 Tokens (估算): {final_stats['tokens']:,}")
    print(f"\n输出文件:")
    print(f"  预测结果: {output_path}")
    print(f"  LLM 交互日志: {log_path}")
    print(f"{'='*80}\n")



if __name__ == "__main__":
    main()
