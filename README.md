# Genome RAG Agent

基于多路召回（Dense + Sparse + RRF）的猪基因组功能注释检索系统。

## 项目背景

本项目将基因组数据分析流程中 GO/KEGG 通路分析环节升级为 RAG（检索增强生成）系统，支持多路召回，由 LLM 整理输出可读报告。后续将扩展为完整的基因组数据分析 Agent。

## 快速开始

### 1. 配置环境

复制 .env.template 为 .env 并填写百炼 API Key：

```
cp .env.template .env
# 编辑 .env 填入 BAILIAN_API_KEY
```

### 2. 安装依赖

```
pip install -r requirements.txt
```

### 3. 构建知识库

构建正式知识库（调用 LLM 生成 40 条猪 GO/KEGG 条目描述）：

```
python cli.py build
```

或使用模拟数据快速测试流程：

```
python cli.py build --mock
```

### 4. 检索查询

```
# 检索并生成报告
python cli.py query "axon guidance"

# 调试模式（只看检索结果，不调用 LLM）
python cli.py query --debug "calcium signaling"

# 附带基因列表
python cli.py query --genes "ENSSSCG00000012345,ENSSSCG00000067890" "insulin secretion"

# 交互式模式
python cli.py interactive
```

## 项目结构

```
genome_agent/
+-- cli.py                 # 命令行入口
+-- .env.template          # 环境变量模板
+-- requirements.txt       # Python 依赖
+-- README.md
+-- rag/
|   +-- __init__.py
|   +-- config.py          # 配置加载
|   +-- build_kb.py        # 构建知识库（40条猪GO/KEGG条目）
|   +-- retriever.py       # 多路召回（Dense + BM25 + RRF）
|   +-- query.py           # 查询引擎（检索 + LLM 整理输出）
+-- annovar/               # 原始 ANNOVAR 相关脚本（参考）
+-- 位点寻找/               # 原始 MIC 特征选择脚本（参考）
```

## 技术特性

- 多路召回：稠密检索（百炼 Embedding API）+ 稀疏检索（BM25）+ RRF 融合
- 知识库：40 条猪 GO/KEGG 条目，LLM 自动生成专业描述
- 报告生成：检索结果由 LLM 整理输出，附来源标识
- 渐进式设计：当前为独立 RAG 模块，后续嵌入完整 Agent 流程

## 后续规划

1. 集成真实 GO/KEGG 数据库（AmiGO / KEGG API）
2. 接入完整基因组数据分析 Agent 流程
3. 支持 Web 界面
4. 添加 Cross-encoder 重排序
