---
type: "hub-note"
tags: [hub, knowledge-base]
status: "done"
---
# 知识层 (10_Knowledge_Base)

数学基础、学习范式和常用模型机制按主题归档。下列入口可直接查阅通用推导，具体模型和任务中的用法见[应用领域](../20_Areas%20(应用领域)/_Areas_Hub.md)。

## 常用入口

- [仓库首页](../README.md)
- [监督与学习范式](2_ML_Concepts%20%28%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E6%A6%82%E5%BF%B5%29/supervised_learning_concepts%28%E7%9B%91%E7%9D%A3%E5%AD%A6%E4%B9%A0%E6%A6%82%E5%BF%B5%29.md)
- [强化学习](2_ML_Concepts%20(机器学习概念)/reinforcement_learning(强化学习).md) · 以四步搜索为例，比较回报、价值与优势，再推导策略梯度、GAE 和 PPO 的截断目标。
- [语言模型的交叉熵损失](3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md) · 从类别概率推导序列负对数似然，计算 logits 的梯度，比较按词元和按样本平均的差别。
- [Transformer 机制](4_DL_Models_And_Mechanisms%20%28%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%9C%BA%E5%88%B6%29/Transformer/transformer_notes.md)
- [研究算子库](5_Research_Operators%20%28%E7%A0%94%E7%A9%B6%E7%AE%97%E5%AD%90%E5%BA%93%29/_Research_Operators_Hub.md)

---

## ⚡ 动态索引 (Dynamic Indexes)

利用 Dataview 插件，这里会自动追踪你的学习进度。

### 📝 待办知识点

列出整理状态为 `todo` 或 `in-progress` 的笔记。

```dataview
LIST
FROM "10_Knowledge_Base (知识库)"
WHERE (contains(["todo", "in-progress"], status)) AND file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.name ASC
```

### ✨ 最近更新 (Recently Modified)
你最近在 `10_Knowledge_Base` 目录中编辑过的 10 篇笔记。

```dataview
TABLE WITHOUT ID
	file.link AS "笔记名称",
	file.mtime AS "修改日期"
FROM "10_Knowledge_Base (知识库)"
WHERE file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.mtime DESC
LIMIT 10
```
---
## 🗺️ 知识原子全景图 (All Knowledge Atoms Overview)

下面是 `10_Knowledge_Base` 文件夹下所有知识原子的完整列表，以及它们的元数据。

```dataview
TABLE
    type AS "类型",
    tags AS "标签",
    status AS "状态"
FROM "10_Knowledge_Base (知识库)"
WHERE file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.folder ASC, file.name ASC
```
