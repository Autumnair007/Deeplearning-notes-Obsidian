---
type: hub-note
tags: [hub, nlp, agent]
status: todo
---

# 智能体研究（Agents）

[应用领域](../../_Areas_Hub.md) · [自然语言处理](../_NLP_Hub.md) · [研究算子库](../../../10_Knowledge_Base%20(知识库)/5_Research_Operators%20(研究算子库)/_Research_Operators_Hub.md)

## 基础专题

从一次决策出发，沿着「谁决定 → 怎样执行 → 怎样改进和验证」读懂智能体。

1. [Agent 概览](Foundations%20(基础专题)/1_LLM_Agent_Overview.md) · 用购物任务区分工作流与自主智能体，对照几种架构看感知、记忆和决策怎样配合。
2. [Agent 基础原理](Foundations%20(基础专题)/2_LLM_Agent_Foundations.md) · 跟随一次百科问答，分清模型看见什么、谁执行动作、何时停止，以及交互经验怎样用于训练。
3. [工具学习与规划搜索](Foundations%20(基础专题)/3_LLM_Agent_Tool_Learning_and_Search.md) · 看模型怎样调用工具、在截图上选中目标，以及有多条路径时怎样搜索和验算。
4. [记忆、反思与评估](Foundations%20(基础专题)/4_LLM_Agent_Memory_Reflection_and_Evaluation.md) · 看重试时哪些经验能用、谁能发现错误，以及怎样衡量任务成功率、稳定性和成本。

## 深入阅读 ReAct

基础篇的百科问答出自 ReAct 论文。对照 [ReAct 精读](ReAct/ReAct_paper_notes.md) 的图 1 和第 2 节，看看模型第一次查到的程序名和第二次查到的候选标题，怎样共同决定了第三次查询。第 4 节把同样的思路用在了房间里找东西等多步任务上。

- 核对概念与实验数据可查 [中文译文](ReAct/ReAct_Translation.md)，末尾有原论文在线附录的页码。
- 从论文走到实现可读 [源码笔记](ReAct/ReAct_code_notes.md)，重点看谁生成动作、谁返回观察，以及何时结束一次任务。
- 对照 [RAG 综述](../1_NLP_Theory%20(理论)/Retrieval_Augmented_Generation(检索增强生成)/RAG综述.md) 时，留意由谁决定检索什么、何时再次检索。

## 归档方式

围绕一个问题对照多篇论文的基础专题放在 `Foundations (基础专题)/`，在上方保留阅读入口。

以**主要研究问题** 确定唯一位置。主要研究语言模型如何规划、使用工具、根据反馈行动的论文放在这里，每个方法一个目录，译文、精读和源码笔记放在一起。视觉或检索论文如果主要解决原领域的问题，就留在对应领域。实质讨论智能体的精读加 `agent` 标签，本页会一并收录。

等同一问题积累出多篇可对照的论文，再按稳定主题分层，例如规划、记忆或多智能体协作。涉及多个主题时用标签和双链交叉引用。下面的索引会递归读取子目录，新增论文只需维护精读的元数据。上方静态入口保留给适合起步或对读的论文。

## 论文索引

```dataview
TABLE WITHOUT ID file.link AS "精读", venue AS "发表", tags AS "主题", status AS "整理进度"
FROM "20_Areas (应用领域)/NLP (自然语言处理)/2_Agents (智能体)" OR #agent
WHERE type = "paper-note" AND file.path != this.file.path
SORT file.name ASC
```

## 本目录全部笔记

按目录列出基础专题和论文笔记，也收录未设置元数据的译文和源码笔记。

```dataview
LIST
FROM "20_Areas (应用领域)/NLP (自然语言处理)/2_Agents (智能体)"
WHERE file.path != this.file.path AND !contains(["hub-note", "map-of-content"], default(type, ""))
SORT file.folder ASC, file.name ASC
```
