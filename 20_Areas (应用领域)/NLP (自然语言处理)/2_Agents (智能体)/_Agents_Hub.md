---
type: hub-note
tags: [hub, nlp, agent]
status: done
---

# 智能体研究（Agents）

[应用领域](../../_Areas_Hub.md) · [自然语言处理](../_NLP_Hub.md) · [研究算子库](../../../10_Knowledge_Base%20(知识库)/5_Research_Operators%20(研究算子库)/_Research_Operators_Hub.md)

## 基础专题

三篇笔记沿用同一道百科问答，从一次搜索失败讲到智能体怎样学会行动、如何利用反馈。

1. [从语言模型到 Agent，谁决定下一步？](Foundations%20(基础专题)/LLM_Agent_Foundations.md) 跟完一次问答，分清模型选择的动作、环境返回的观察和训练用的奖励。
2. [工具学习与搜索](Foundations%20(基础专题)/LLM_Agent_Tool_Learning_and_Search.md) 追踪一次工具调用如何变成训练样本，再看搜索程序如何回退、筛选与验算。
3. [记忆、反思与评估](Foundations%20(基础专题)/LLM_Agent_Memory_Reflection_and_Evaluation.md) 看重试时保留了哪些信息，以及怎样检查网页任务是否完成。

## 从 ReAct 开始

**模型怎么知道下一步该做什么？** 先看 [ReAct 精读](ReAct/ReAct_paper_notes.md) 的图 1 和第 2 节。顺着 Apple Remote 的例子，找出第一次搜索失败后，哪条观察改变了下一次查询。再看第 4 节，同一个机制如何帮助智能体在房间里找东西、完成多步任务。

- 核对概念与实验数据可查 [中文译文](ReAct/ReAct_Translation.md)，末尾有原论文在线附录的页码。
- 从论文走到实现可读 [源码笔记](ReAct/ReAct_code_notes.md)，重点看谁生成动作、谁返回观察，以及何时结束一轮交互。
- 对照 [RAG 综述](../1_NLP_Theory%20(理论)/Retrieval_Augmented_Generation(检索增强生成)/RAG综述.md) 时，留意由谁决定检索什么、何时再次检索。

## 归档方式

围绕一个问题对照多篇论文的基础专题放在 `Foundations (基础专题)/`，在上方保留阅读入口。

以**主要研究问题**确定唯一位置。主要研究语言模型如何规划、使用工具、根据反馈行动的论文放在这里，每个方法一个目录，译文、精读和源码笔记放在一起。视觉或检索论文如果主要解决原领域的问题，就留在对应领域。实质讨论智能体的精读加 `agent` 标签，本页会一并收录。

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
