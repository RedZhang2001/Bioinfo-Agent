# Genome RAG Agent

基于多路召回（Dense + BM25 + RRF）的 GO/KEGG 功能注释检索系统，支持中文查询、Cross-encoder 重排、KEGG 真实数据导入，以及完整的评估框架。

## 快速开始

### 1. 配置环境

```bash
cp .env.template .env
# 编辑 .env 填入 BAILIAN_API_KEY 和 ENDPOINT
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 构建知识库

首次使用需要构建知识库：

```bash
# 构建初始 GO/KEGG 条目（调用 LLM 生成描述）
python cli.py build

# 导入 KEGG 真实通路数据（需先运行 fetch_kegg.py 拉取数据）
python cli.py build --kegg --incremental
```

使用模拟数据快速测试流程：

```bash
python cli.py build --mock
```

### 4. 检索查询

```bash
# 检索并生成报告
python cli.py query "calcium signaling pathway"

# 调试模式（只看检索结果，不调用 LLM）
python cli.py query --debug "axon guidance"

# 中文查询
python cli.py query "钙离子信号通路"

# 带 Cross-encoder 重排
python cli.py query --rerank "calcium signaling"

# 交互式模式
python cli.py interactive
```

## 项目结构

```
├── cli.py                 # 命令行入口
├── fetch_kegg.py          # KEGG 数据抓取脚本
├── requirements.txt
├── .env.template
├── rag/
│   ├── build_kb.py        # 知识库构建（LLM 生成描述）
│   ├── build_kegg.py      # KEGG 数据导入（支持增量更新）
│   ├── retriever.py       # 多路召回（Dense + BM25 + RRF + Cross-encoder）
│   ├── query.py           # 查询引擎（翻译层 + 检索 + LLM 报告生成）
│   └── config.py          # 配置加载
├── eval/
│   ├── test_queries.json  # 50 条测试集，6 类场景
│   ├── metrics.py         # 评估指标（Recall/MRR/NDCG）
│   └── run_eval.py        # 消融实验对比
└── data/                  # 数据目录（KEGG JSON、ChromaDB）
```

## 技术架构

```
用户输入（中文/英文）
    │
    ▼
翻译层（LLM 中文→英文）
    │
    ├── 稠密检索（百炼 Embedding API + ChromaDB）
    ├── 稀疏检索（BM25）
    │
    ▼
RRF 融合
    │
    ├── Cross-encoder 重排（可选，--rerank）
    │
    ▼
LLM 报告生成
```

## 技术特性

| 特性 | 说明 |
|------|------|
| 多路召回 | Dense + BM25 + RRF 融合，覆盖语义匹配和精确匹配 |
| 中文查询 | LLM 翻译层，支持中文自然语言输入 |
| Cross-encoder | 基于 MiniLM-L-6 的精排模型，提供正负分区分 |
| 真实数据 | 接入 KEGG REST API，支持 300+ 条通路数据 |
| 增量更新 | 支持新增数据逐步入库，无需全量重建 |
| 兜底设计 | 空结果处理、Cross-encoder 降级、输入截断 |
| 评估框架 | 50 条测试集，6 类场景，Recall/MRR/NDCG 指标 |

## 评估

```bash
# 对比 RRF 与 Cross-encoder 的检索效果
python -m eval.run_eval

# 使用 mock embedding 快速测试
python -m eval.run_eval --mock-embedding
```

## 数据来源

- **KEGG**: 通过 KEGG REST API 拉取 Sus scrofa 通路数据，包含官方 DESCRIPTION、GENE 列表
- **GO**: 初始条目由 LLM 生成专业描述，后续可接入 QuickGO API 替换为官方数据

## 依赖

- chromadb — 向量存储
- rank-bm25 — 稀疏检索
- transformers — Cross-encoder 模型
- python-dotenv — 环境配置
- requests — API 调用（百炼、KEGG）
