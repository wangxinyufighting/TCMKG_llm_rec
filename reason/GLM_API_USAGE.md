# GLM API 使用指南 (zai-sdk 版本)

## 📋 概述

`tcm_main_api_glm.py` 使用智谱AI (ZhipuAI) 的 GLM 模型进行中医推理，支持多线程并发调用。

**使用 SDK**: `zai-sdk` (官方SDK)

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install zai-sdk tqdm
```

### 2. 获取 API Key

1. 访问 [智谱AI开放平台](https://open.bigmodel.cn/)
2. 注册/登录账号
3. 进入 API Keys 页面
4. 创建新的 API key

### 3. 运行推理

#### 基本使用（使用 GLM-5）

```bash
cd /Users/ganning/Documents/project_python/中医/herb_rec+kg/SubgraphRAGv2/reason

python tcm_main_api_glm.py \
  --retriever_output /path/to/retrieval_result.pth \
  --api_key your_zhipuai_api_key
```

#### 使用不同的模型

```bash
# GLM-5 (最新，推荐)
python tcm_main_api_glm.py \
  --api_key your_api_key \
  --model glm-5

# GLM-4 (通用)
python tcm_main_api_glm.py \
  --api_key your_api_key \
  --model glm-4

# GLM-4-Flash (快速)
python tcm_main_api_glm.py \
  --api_key your_api_key \
  --model glm-4-flash
```

---

## 📊 模型对比

| 模型 | 特点 | 推荐场景 |
|------|------|----------|
| **glm-5** | 最新、最强 | **推荐使用** |
| **glm-4** | 通用模型 | 平衡选择 |
| **glm-4-flash** | 最快 | 快速推理 |
| **glm-4-plus** | 最强 | 追求质量 |

---

## 💰 成本估算

| 模型 | 价格 (每百万tokens) |
|------|---------------------|
| glm-5 | ¥5 |
| glm-4 | ¥1 |
| glm-4-flash | ¥0.1 |

**1000样本成本** (使用glm-4-flash): 约 ¥0.25 💸

---

## 📝 参数说明

| 参数 | 必需 | 默认值 |
|------|------|--------|
| `--retriever_output` | ✅ | - |
| `--api_key` | ✅ | - |
| `--model` | ❌ | `glm-5` |
| `--concurrent` | ❌ | `30` |

---

## ⚡ 性能建议

- **推荐并发**: 30
- **最大并发**: 50
- **保守并发**: 10

---

**祝使用愉快！** 🎉
