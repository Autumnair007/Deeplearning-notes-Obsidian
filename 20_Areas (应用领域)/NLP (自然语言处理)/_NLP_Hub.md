---
type: "hub-note"
tags: [hub, nlp, areas]
status: "done"
---

# 自然语言处理领域 (NLP)

语言模型、检索增强生成和智能体的基础笔记按主题组织。模型推理与训练各有独立入口，智能体专题还收录论文译文、精读和源码分析。

## 常用入口

- [应用领域总览](../_Areas_Hub.md)
- [大语言模型基础与推理](1_NLP_Theory%20(理论)/LLM(大语言模型)/1_LLM_Foundations_and_Inference.md) · 对话模板与分词、因果注意力、KV Cache、采样和停止条件。
- [大语言模型训练与对齐](1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md) · 预训练与指令微调、偏好学习、可验证奖励及 PPO、GRPO 的训练流程。
- [智能体研究（Agents）](2_Agents%20(智能体)/_Agents_Hub.md)
- [检索增强生成（RAG）](1_NLP_Theory%20(理论)/Retrieval_Augmented_Generation(检索增强生成)/RAG综述.md)
- [注意力机制](../../10_Knowledge_Base%20%28%E7%9F%A5%E8%AF%86%E5%BA%93%29/3_DL_Core_Concepts%20%28%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83%E6%A6%82%E5%BF%B5%29/attention_mechanism%28%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6%29.md)
- [Transformer](../../10_Knowledge_Base%20%28%E7%9F%A5%E8%AF%86%E5%BA%93%29/4_DL_Models_And_Mechanisms%20%28%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%9C%BA%E5%88%B6%29/Transformer/transformer_notes.md)
- [Word2Vec](../../10_Knowledge_Base%20%28%E7%9F%A5%E8%AF%86%E5%BA%93%29/4_DL_Models_And_Mechanisms%20%28%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%9C%BA%E5%88%B6%29/Word2Vec%28%E8%AF%8D%E5%90%91%E9%87%8F%29/word2vec_notes.md)

---

## 从模型生成到多轮交互

[[1_LLM_Agent_Overview#1.1 从自然语言指令到可执行的请求|买杯子的例子]]展示了一次工具调用怎样改变下一步选择。想看同样的过程如何用于搜索，可以读[[2_LLM_Agent_Foundations#2. 多跳问答中的查询消歧与答案提交|四步百科问答]]。这两段都不需要强化学习基础。

**理解模型怎样学会查询。** 有示范时，从[语言模型交叉熵](../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)和训练篇的标签移位入手，核对哪些词元由模型预测。只有最终得分时，可对照[强化学习](../../10_Knowledge_Base%20(知识库)/2_ML_Concepts%20(机器学习概念)/reinforcement_learning(强化学习).md)的四步演算与训练篇的逐词元更新。前者把一次外部动作记为一步，后者把生成一个词元记为一步。

## ⚡ 动态索引 (Dynamic Indexes)

利用 Dataview 插件，这里会自动追踪你在此领域的探索进度。

### 📝 待办领域知识 (To-do NLP Topics)

列出整理状态为 `todo` 或 `in-progress` 的 NLP 笔记。

```dataview
LIST
FROM "20_Areas (应用领域)/NLP (自然语言处理)"
WHERE (contains(["todo", "in-progress"], status)) AND file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.name ASC
```

### ✨ 最近更新 (Recently Modified)

你最近在 `20_Areas (应用领域)/NLP (自然语言处理)` 目录中编辑过的 10 篇笔记。

```dataview
TABLE WITHOUT ID
	file.link AS "笔记名称",
	file.mtime AS "修改日期"
FROM "20_Areas (应用领域)/NLP (自然语言处理)"
WHERE file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.mtime DESC
LIMIT 10
```

## 🗺️ 自然语言处理全景图 (All NLP Notes Overview)

下面是 `20_Areas (应用领域)/NLP (自然语言处理)` 文件夹下所有笔记的完整列表，以及它们的元数据。

```dataview
TABLE
    type AS "类型",
    tags AS "标签",
    status AS "状态"
FROM "20_Areas (应用领域)/NLP (自然语言处理)"
WHERE file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.folder ASC, file.name ASC
```
