---
type: hub-note
tags: [hub, nlp, agent]
status: todo
---

# 智能体研究（Agents）

[应用领域](../../_Areas_Hub.md) · [自然语言处理](../_NLP_Hub.md) · [研究算子库](../../../10_Knowledge_Base%20(知识库)/5_Research_Operators%20(研究算子库)/_Research_Operators_Hub.md)

## 基础专题

**初读只看一个例子就够了。** [[1_LLM_Agent_Overview#1.1 从自然语言指令到可执行的请求|购物助手查价格]]里，一只杯子标着“24 元起”。为什么预算有 30 元，助手还要继续找？读到它换商品的原因，就可以先停在这里。

想看同样的过程怎样用在搜索上，可以直接看[[2_LLM_Agent_Foundations#2. 多跳问答中的查询消歧与答案提交|一张表里的四步问答]]。下面几篇按需要查阅，训练部分可以留到想弄清模型怎样学会这些操作时再读。

1. [Agent 概览](Foundations%20(基础专题)/1_LLM_Agent_Overview.md) · 用购物任务区分固定工作流与自主决策，说明检索、记忆与环境反馈的作用。
2. [Agent 基础原理](Foundations%20(基础专题)/2_LLM_Agent_Foundations.md) · 跟踪 ReAct 的四步百科问答，分析页面状态、生成停止、回合终止与超时重试，再对照 Search-R1 和 WebShop 的训练方法。
3. [工具学习与规划搜索](Foundations%20(基础专题)/3_LLM_Agent_Tool_Learning_and_Search.md) · 从影片查询的参数校验和网页点击，延伸到工具选择、任务分解、搜索与验算。
4. [记忆、反思与评估](Foundations%20(基础专题)/4_LLM_Agent_Memory_Reflection_and_Evaluation.md) · 对照上下文与长期记忆，分析反思如何影响重试，区分任务成功率、重复运行的可靠性与调用成本。

## 用同一条搜索记录对照三个专题

在 ReAct 示例中，第 2 次搜索 `Search[Front Row]` 返回一组候选标题，第 3 次搜索才打开软件条目。两次操作之间，模型生成的查询和工具返回的标题都进入了历史，但训练程序对它们的处理不同。

| 查阅位置 | 对照这条记录时要区分的量 |
|---|---|
| [LLM 基础与推理](../1_NLP_Theory%20(理论)/LLM(大语言模型)/1_LLM_Foundations_and_Inference.md) 第 5 节 | 生成停止的原因与动作是否完整。用尽生成预算时，查询可能还缺右括号。 |
| [LLM 训练与对齐](../1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md) 第 2 节 | 注意力可见的位置与计算损失的目标位置。工具返回的标题可供下一轮读取，也可以排除在监督目标之外。 |
| [强化学习](../../../10_Knowledge_Base%20(知识库)/2_ML_Concepts%20(机器学习概念)/reinforcement_learning(强化学习).md) 第 4.2 节 | 当前奖励与后续回报。第 2 步没有直接得分，后两步的反馈仍会影响它的优势估计。 |

## 深入阅读 ReAct

[ReAct 精读](ReAct/ReAct_paper_notes.md)的图 1 和第 2 节展示了两条线索的联系。第一次搜索给出媒体中心程序的名字，第二次返回同名候选，二者共同帮助模型选中软件条目。第 4 节把推理与行动交替进行的方法用于室内物品操作和网页购物。

- 核对概念与实验数据可查 [中文译文](ReAct/ReAct_Translation.md)，末尾有原论文在线附录的页码。
- 从论文走到实现可读 [源码笔记](ReAct/ReAct_code_notes.md)，重点看谁生成动作、谁返回观察，以及何时结束一次任务。
- 对照 [RAG 综述](../1_NLP_Theory%20(理论)/Retrieval_Augmented_Generation(检索增强生成)/RAG综述.md) 时，留意由谁决定检索什么、何时再次检索。

## 归档方式

围绕一个问题对照多篇论文的基础专题放在 `Foundations (基础专题)/`，在上方保留阅读入口。

论文按主要研究问题归档。讨论语言模型如何规划、调用工具或根据反馈行动的论文归入这里，每个方法一个目录，译文、精读和源码笔记放在一起。以视觉或检索为主要问题的论文保留在原领域。若精读也实质讨论了智能体，可加 `agent` 标签，供下方索引跨目录收录。

同一问题下有多篇论文可供比较时，再按规划、记忆或多智能体协作等主题分层。跨主题的关联用标签和双向链接维护。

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
