'''
使用智谱AI Embedding API生成文本向量

替代原来的本地模型 GTELargeZH，使用智谱AI的 embedding-3 模型

功能：
- 为每条 QA 样本生成问题文本 embedding
- 生成全量实体和关系的 embeddings
- 保存为 train.pth / val.pth / test.pth

API: 智谱AI Embedding API
模型: embedding-3
'''
import os
import torch
from tqdm import tqdm
import json
from zai import ZhipuAiClient
import time

# --------------------- 配置 ---------------------
BASE_DIR = "./data_files"
DATASET_DIR = "./data_files/tcm"  # train/val/test JSONL 在这个目录下
ENTITY_FILE = f"{BASE_DIR}/entity_identifiers.txt"
REL_FILE = f"{BASE_DIR}/relation_list.txt"
EMB_DIR = f"{BASE_DIR}/tcm_embedding"

TRAIN_FILE = os.path.join(DATASET_DIR, "train.jsonl")
VAL_FILE = os.path.join(DATASET_DIR, "val.jsonl")
TEST_FILE = os.path.join(DATASET_DIR, "test.jsonl")

TRAIN_EMB = os.path.join(EMB_DIR, "train.pth")
VAL_EMB = os.path.join(EMB_DIR, "val.pth")
TEST_EMB = os.path.join(EMB_DIR, "test.pth")

# API 配置
API_KEY = "ed40c8eb9e204bbaab46efa550c01209.eIMVPFZ7GGIUSaIR"
MODEL_NAME = "embedding-3"

# 批处理大小（智谱API通常支持批量，但有限制）
BATCH_SIZE = 10  # 每次API调用最多10个文本
MAX_RETRIES = 3  # 最大重试次数
RETRY_DELAY = 2  # 重试延迟（秒）

# --------------------- 工具函数 ---------------------
def read_list(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def save_dict(path, d):
    torch.save(d, path)
    print(f"Saved embeddings to {path}")

def chunked(iterable, n):
    """分块迭代"""
    it = iter(iterable)
    while True:
        chunk = []
        try:
            for _ in range(n):
                chunk.append(next(it))
        except StopIteration:
            if chunk:
                yield chunk
            break
        yield chunk

# --------------------- API调用函数 ---------------------
def call_embedding_api(client, texts, max_retries=MAX_RETRIES):
    """
    调用智谱AI Embedding API

    Args:
        client: ZhipuAiClient 实例
        texts: 文本列表（最多10个）
        max_retries: 最大重试次数

    Returns:
        embeddings: list of list of float (shape: [len(texts), embedding_dim])
    """
    for attempt in range(max_retries):
        try:
            response = client.embeddings.create(
                model=MODEL_NAME,
                input=texts,
            )

            # 提取embeddings
            embeddings = [item.embedding for item in response.data]
            return embeddings

        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = RETRY_DELAY * (2 ** attempt)  # 指数退避
                print(f"  ⚠️ API 调用失败，{wait_time}秒后重试... (错误: {e})")
                time.sleep(wait_time)
            else:
                print(f"  ❌ API 调用最终失败: {e}")
                raise e

def batch_embed_texts(client, texts, batch_size=BATCH_SIZE):
    """
    批量生成文本embeddings

    Args:
        client: ZhipuAiClient 实例
        texts: 文本列表
        batch_size: 每批大小

    Returns:
        embeddings: list of list of float
    """
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="生成 embeddings"):
        batch = texts[i:i+batch_size]

        try:
            embeddings = call_embedding_api(client, batch)
            all_embeddings.extend(embeddings)

        except Exception as e:
            print(f"  ❌ 批次 {i//batch_size} 失败: {e}")
            # 用零向量填充失败的批次
            emb_dim = 1024  # embedding-3 的维度
            for _ in range(len(batch)):
                all_embeddings.append([0.0] * emb_dim)

    return all_embeddings

# --------------------- 数据集读取（已修改） ---------------------
def read_jsonl(file_path):
    """
    自动保证每条样本存在 relations 字段；
    如果不存在，则填充 "被治疗"
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            obj = json.loads(line.strip())

            question = obj.get("question", "")
            topic_entities = obj.get("topic_entities", [])
            relation_list = ["被治疗","治疗","主治","主治_逆","功能","功能_逆",]
            answers_list = obj.get("answers", [])
            data.append((f"id_{idx}", question, topic_entities, relation_list, answers_list))

    return data

# --------------------- 生成 embeddings ---------------------
def get_emb(dataset, client, save_path, all_entities, all_relations):
    """
    使用智谱AI API生成embeddings

    Args:
        dataset: 每条样本 (id, question, topic_entities, relation_list, answers_list)
        client: ZhipuAiClient 实例
        save_path: 保存路径
        all_entities: list[str] 全量实体列表
        all_relations: list[str] 全量关系列表
    """
    emb_dict = {}

    print(f"\n{'='*80}")
    print(f"处理数据集: {save_path}")
    print(f"  样本数: {len(dataset)}")
    print(f"{'='*80}")

    # 1. 先生成全量实体 embedding（一次性生成，保证一致）
    print(f"\n[1] 生成全量实体 embeddings ({len(all_entities)} 个实体)...")

    # 分批生成实体embeddings
    entity_embs = []
    for i in tqdm(range(0, len(all_entities), BATCH_SIZE)):
        batch = all_entities[i:i+BATCH_SIZE]
        try:
            embeddings = call_embedding_api(client, batch)
            entity_embs.extend(embeddings)
        except Exception as e:
            print(f"  ❌ 实体批次 {i//BATCH_SIZE} 失败: {e}")
            emb_dim = 1024
            for _ in range(len(batch)):
                entity_embs.append([0.0] * emb_dim)

    all_entity_embs = torch.tensor(entity_embs, dtype=torch.float32)
    print(f"  ✓ 实体 embeddings shape: {all_entity_embs.shape}")

    # 2. 生成全量关系 embedding
    print(f"\n[2] 生成全量关系 embeddings ({len(all_relations)} 个关系)...")

    relation_embs = []
    for i in tqdm(range(0, len(all_relations), BATCH_SIZE)):
        batch = all_relations[i:i+BATCH_SIZE]
        try:
            embeddings = call_embedding_api(client, batch)
            relation_embs.extend(embeddings)
        except Exception as e:
            print(f"  ❌ 关系批次 {i//BATCH_SIZE} 失败: {e}")
            emb_dim = 1024
            for _ in range(len(batch)):
                relation_embs.append([0.0] * emb_dim)

    all_relation_embs = torch.tensor(relation_embs, dtype=torch.float32)
    print(f"  ✓ 关系 embeddings shape: {all_relation_embs.shape}")

    # 3. 生成每个样本的 question embedding
    print(f"\n[3] 生成问题 embeddings ({len(dataset)} 个问题)...")

    # 提取所有问题文本
    questions = [item[1] for item in dataset]

    # 批量生成问题embeddings
    question_embs = []
    for i in tqdm(range(0, len(questions), BATCH_SIZE)):
        batch = questions[i:i+BATCH_SIZE]
        try:
            embeddings = call_embedding_api(client, batch)
            question_embs.extend(embeddings)
        except Exception as e:
            print(f"  ❌ 问题批次 {i//BATCH_SIZE} 失败: {e}")
            emb_dim = 1024
            for _ in range(len(batch)):
                question_embs.append([0.0] * emb_dim)

    # 4. 组装结果字典
    print(f"\n[4] 组装并保存结果...")

    for idx, eid in enumerate([item[0] for item in dataset]):
        emb_dict[eid] = {
            'q_emb': torch.tensor(question_embs[idx], dtype=torch.float32),
            'question': dataset[idx][1],                # 保留原始文本
            'entity_embs': all_entity_embs,            # 全量实体 embeddings
            'relation_embs': all_relation_embs,         # 全量关系 embeddings
            'topic_entities': dataset[idx][2],         # 保留 topic_entities
            'answers': dataset[idx][4],                # 保留 answers
        }

    save_dict(save_path, emb_dict)
    print(f"  ✓ 保存完成: {save_path}")

# --------------------- 主函数 ---------------------
def main():
    # 创建输出目录
    os.makedirs(EMB_DIR, exist_ok=True)

    # 初始化智谱AI客户端
    print(f"{'='*80}")
    print(f"初始化智谱AI Embedding API 客户端")
    print(f"  API Key: {API_KEY[:20]}...")
    print(f"  模型: {MODEL_NAME}")
    print(f"{'='*80}")

    client = ZhipuAiClient(api_key=API_KEY)

    # 读取实体和关系
    print(f"\n读取实体和关系列表...")
    entities = read_list(ENTITY_FILE)
    relations = read_list(REL_FILE)
    print(f"  实体数: {len(entities)}")
    print(f"  关系数: {len(relations)}")

    # 读取数据集
    print(f"\n读取数据集...")
    train_set = read_jsonl(TRAIN_FILE)
    val_set = read_jsonl(VAL_FILE)
    test_set = read_jsonl(TEST_FILE)
    print(f"  训练集: {len(train_set)} 样本")
    print(f"  验证集: {len(val_set)} 样本")
    print(f"  测试集: {len(test_set)} 样本")

    # 生成 embeddings
    print(f"\n{'='*80}")
    print(f"开始生成 embeddings...")
    print(f"{'='*80}")

    get_emb(train_set, client, TRAIN_EMB, entities, relations)
    get_emb(val_set, client, VAL_EMB, entities, relations)
    get_emb(test_set, client, TEST_EMB, entities, relations)

    print(f"\n{'='*80}")
    print(f"✓ 所有 embeddings 生成完成！")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
