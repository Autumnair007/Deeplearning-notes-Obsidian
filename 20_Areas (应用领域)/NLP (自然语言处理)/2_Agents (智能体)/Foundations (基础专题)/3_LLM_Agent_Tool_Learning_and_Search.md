---
type: overview-note
tags: [nlp, agent, language-model, retrieval, fine-tuning, prompt-engineering]
status: todo
aliases: [Agent 工具学习与搜索]
---
# 语言模型怎样学会用工具，又怎样在多条路径中选择

阅读顺序（第 3/4 篇） · [① Agent 概览](1_LLM_Agent_Overview.md) → [② Agent 基础原理](2_LLM_Agent_Foundations.md) → ③ 工具学习与规划搜索 → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!abstract] 快速回顾
> “在美国区找一部片名含 Batman 的电影，排除剧集。”模型要知道有哪些动作可用，能把“排除剧集”写成正确的参数，还要在第一次尝试失败后决定换哪条路。**接口** 决定怎样表达动作，**训练** 改变模型倾向于选的动作，**搜索** 让程序在解题时比较多种选择。

[ReAct 图 1](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png) 的 Apple Remote 查询过程见[基础原理](2_LLM_Agent_Foundations.md)和 [ReAct 精读](../ReAct/ReAct_paper_notes.md)，下面用影片查询比较几种表达动作的方式。

## 1. 动作怎样从文字变成一次操作

**动作空间** 是当前环境允许智能体做的事。一个只能查影片的系统，即使写出“把它加入片单”，也未必有对应的操作。API（应用程序编程接口）规定程序能请求哪些服务、需要提供什么参数。模型提出动作，执行器解析并实际操作，再把结果作为观察交还给模型。

| 交互方式 | 模型可能写出什么（教学示意） | 接口需要解决什么问题 |
|---|---|---|
| 文本命令，如 ReAct 的领域专用语言（DSL） | `Search[Batman]` | 用约定的关键词和括号识别操作及参数。只收一个标题的命令无法直接指定影片类型 |
| 结构化函数调用（Function Calling） | `search_by_title` 加 `{"title":"batman","country":"us","show_type":"movie"}` | 用 JSON Schema 描述字段、类型和允许值。字段合法仍可能选错地区 |
| 可执行代码，如 CodeAct | `[m for m in results if m["type"] == "movie"]` | 解释器可以复用上次的结果，执行循环和筛选，并返回报错信息 |
| 带视觉标记的网页动作，如 VisualWebArena | `click [31]` | 将“图中那个链接”对应到当前页面的编号和位置 |

前三行主要改变动作的写法。第四行改变了模型**怎样找到动作的对象** ，点击仍可写成文本命令或函数调用。

### 函数调用和代码各自解决什么问题

模型有时会编造一个名称合理、实际不存在的函数。[Gorilla](https://arxiv.org/abs/2305.15334) 结合微调和接口文档检索来减少这类幻觉，原论文用 APIBench 评测。后续的 [Berkeley Function Calling Leaderboard（BFCL）](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) 还考查给出的函数都不适用时，模型能否避免误调用。[模型上下文协议（MCP）](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) 则约定客户端怎样列出工具（`tools/list`）和请求调用（`tools/call`），由模型和控制程序决定何时用哪个。

[CodeAct](https://arxiv.org/abs/2402.01030) 让模型写可执行的 Python。例如，要为多部电影整理海报，可以用变量保存查询结果，循环遍历影片，只在海报地址存在时才下载并生成缩略图。这样工具之间能直接传递数据，一次模型回复就能发起多次调用。若返回 `KeyError`，模型可以检查字段名再修改代码。[OpenHands](https://arxiv.org/abs/2407.16741) 论文中的 CodeActAgent 可以使用沙箱中的命令行和 IPython 等执行环境。

### 视觉接地和 Set-of-Mark

用户给一张寿司拼盘的照片，要求进入对应帖子的评论区。只读网页文字能看到多处“评论”。文档对象模型（DOM）保留网页元素的层级，无障碍树（AXTree）提炼出链接、按钮等角色和名称。若图片缺少准确描述，仍难靠这些文字确认哪张缩略图与参考图相同。

**视觉接地** 指把任务描述或参考图对应到画面中的具体对象。[Set-of-Mark（SoM）](https://arxiv.org/abs/2310.11441) 给图中候选对象加上可引用的标记。下图从右上角的参考图开始看，试着在中间的带框截图里区分寿司缩略图和它的评论链接。

![VisualWebArena 给网页元素编号，智能体对照寿司参考图选择评论链接 31](../../../../99_Assets%20(资源文件)/images/VisualWebArena_Figure2.png)

*图源为 Koh 等，[VisualWebArena](https://arxiv.org/abs/2401.13649)，[ACL 2024 图 2，第 884 页](https://aclanthology.org/2024.acl-long.50/)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅从论文页面截取原图。左侧是原网页，中间的彩框和文字列表共用编号，右侧是模型收到的任务和输出。*

1. [观察处理器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1121-L1135) 在当前截图上框出可交互元素，生成编号列表，另存编号到元素位置的映射。
2. [提示构造器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322) 把任务、网址、元素文字、上一步动作连同[截图和参考图](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L371-L398)交给多模态模型。中间最下面一帖的图片编号是 29，旁边的 `183 comments` 才是 31。图中输出 `click [31]`。
3. [浏览器执行程序](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/actions.py#L1300-L1306) 按编号[查出元素中心](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1204-L1215)并点击。点完还要用新网址或帖子标识核实是否进入了目标评论区。滚动或刷新后，31 可能已经指向别处，应根据新观察重新定位。

### 工具怎样把结果交还给模型

[SWE-agent](https://arxiv.org/abs/2405.15793) 把模型与计算机之间的命令、观察和反馈设计称为 **智能体与计算机的交互接口（Agent-Computer Interface，ACI）** 。假设目标是修复文件第 700 行，直接截取文件前 100 行会把关键内容丢掉。论文的文件查看器一次最多显示 100 行，同时给出行号，允许用 `goto` 跳到目标位置。若编辑引入检查器能识别的语法错误，程序会撤销修改，返回错误和修改前后的片段。即使模型权重相同，解题表现也会随可见的证据和纠错反馈而改变。

## 2. 模型怎样学会选择和调用工具

### 何时值得调用

如果已有可信记录表明 Batman 在美国区属于电影，举一个例子就够了。如果记录只覆盖英国区，美国区的情况仍需查询。怎样让模型学会区分这两类情境？

[Toolformer](https://arxiv.org/abs/2302.04761) 从一个可以自动检验的信号入手。先用少量示例提示模型在现有文本中提出候选调用，执行后比较三种情况下预测原文后续词元（token）的损失。

| 输入变化 | 教学示意中的加权损失 |
|---|---:|
| 不插入调用 | 3.0 |
| 只插入调用，隐藏返回值 | 2.6 |
| 插入调用及返回值 | 1.4 |

损失越小，原文后续越容易预测。用两种对照中更好的 2.6 作基准，返回值带来的改善是 $2.6-1.4=1.2$。若示意阈值设为 1，这条调用会被保留。若最后一行变为 2.2，改善仅为 0.4，就被过滤。作者用筛选后的增强文本微调模型，这种自监督信号衡量返回值对续写的帮助，不能直接判断一笔查询费花得是否值得。

### 怎样从上万个接口中找出合适的几个

[ToolLLM](https://arxiv.org/abs/2307.16789) 将这个问题拆给两个模型。作者从 RapidAPI 收集了 16,464 个接口，用 ChatGPT 根据接口文档编写指令、标注相关接口，并在真实调用反馈下生成解题示范。数据集叫 **ToolBench** ，论文第 2.3 节报告保留了 126,486 对指令与解题路径。

| 模型 | 从什么示范中学习 | 收到影片问题后做什么 |
|---|---|---|
| API 检索器 | [训练时](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/retrieval/train.py#L66-L100)把问题和相关文档配对，以同一批中其他文档作对照 | 分别把问题、文档编码为向量，按[余弦相似度](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/retriever.py#L30-L56)排序，[检查本地文档](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L138-L155)后选出少量候选。题目指定接口时可跳过检索 |
| ToolLLaMA 调用模型 | 监督微调，让模型根据此前的交互预测示范者的下一条回复 | 阅读入选文档和历史，填写函数名与参数，看到返回值再决定是否作答 |

[ToolLLM v2 图 3](https://arxiv.org/pdf/2307.16789v2#page=4) 中，`Search By Title` 要求提供片名和地区，可选参数 `show_type` 默认为 `all`。下面沿用图中的片名和字段，简化函数名与返回值，演示从提问到答复的一次交互。

```text
用户      在美国区找一部片名含 Batman 的电影，排除剧集。
模型      Action: search_by_title
          Action Input: {"title":"batman","country":"us","show_type":"movie"}
执行器    按函数名找到服务，发送参数，取回结果。
观察      [{"title":"Batman","type":"movie"}]
模型      美国区查询返回的电影中有《Batman》。
```

[调用模型](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/tool_llama_model.py#L87-L124) 只提出请求，[执行器](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L330-L358) 才负责实际发送。若候选中只有按演员搜索的接口，应检查检索器。若正确文档就在眼前，模型却漏掉 `show_type`，服务按默认值混入剧集，问题出在调用参数。

同一段交互还可以变成两条训练样本。第一条给问题和工具说明，教模型写调用。第二条再给调用和观察，教它据此作答。把观察提前塞进第一条，模型就能在决定查什么之前先读到结果。

> [!note]- 源码里的“单轮”监督与版本差异
> [Tree.py](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Tree/Tree.py#L137-L169) 沿路径回溯，在 `Action Input` 节点去掉末尾工具回复，保留助手消息。[预处理](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L17-L108)整理函数名与参数，[单轮模板](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/tool_conversation.py#L276-L287)和[训练脚本](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/train/train.py#L110-L166)让每条有效样本只对最后的助手回复计算[交叉熵](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)。此前观察保留在可读输入中，标签被忽略。分词长度核对失败时，脚本还可能忽略整条样本。
>
> 论文第 3.2 节微调的是 LLaMA-2 7B。[README](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L150) 列出了不同版本的权重，其中的[训练命令](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L209-L215)仍指向较早的 `huggyllama/llama-7b`。

### 为什么同一个调用隔天可能失败

在线 API 可能过期、改动或遇到网络和鉴权故障。同一个模型重跑 ToolBench 时，分数变化可能来自外部服务。[StableToolBench](https://arxiv.org/abs/2403.07714) 用虚拟 API 服务器缓解这种漂移，对已有请求复用缓存，在无法获得真实结果时还可依据文档和可用的调用示例模拟响应。这有利于重复比较，但模拟返回值不能证明真实服务此刻可用。

## 3. 第一次选错后，怎样换一条路

### DFSDT 先走一条，必要时退回

安排“先找影片，再取海报”这样的子目标属于**规划** 。要比较落实计划的不同方法，可以把每个可继续决策的历史看成一个节点，把不同的下一步当作分支。ToolLLM 的 DFSDT（基于深度优先搜索的决策树）优先沿当前分支继续，走不通再回到较早的节点。下面假设用户追加了找海报的要求，用 $h$ 表示分岔时已有的交互历史。

```text
h 已知片名和地区，还缺海报（教学示意）
├─ A 按片名查详情 → 没有海报，模型选择放弃这条路径
└─ B 按片名查图片 → 取得海报地址，模型提交答复
```

如果程序只在 A 的末尾接着查图片，模型看到的是包含失败尝试的整段记录。树搜索则可以重新取出 $h$，另附已试动作的提示，再从这里生成 B。从头重试还得重新查出片名。

[公开示例](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L280-L294) 的 `DFS_woFilter_w2` 在[每个节点最多试两个分支](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L464-L478)，跳过先批量生成再排序的步骤。程序[复制本地状态并执行动作](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L255-L275)，将结果[写回分支记录](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L286-L319)。假如 A 之后模型用 `Finish` 提交 `give_up_and_restart`，[执行器返回状态码 4](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L318-L329)。在这条简化路径里，程序[从放弃处回退两层](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L120-L146)，若 $h$ 还有尝试额度，就[列出已试过的调用](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L148-L181)并尝试 B。若较晚才放弃或额度已耗尽，能换路的位置也会变化。

**回退只恢复程序保存的记录和本地状态** 。已经付出的查询费、已经提交的订单不会随之撤销。有副作用的动作可先在模拟环境里比较，选定后再向真实服务提交。

### 提交、导出和判分是三个判断

| 环节 | 实际检查了什么 |
|---|---|
| 执行器收到 `Finish` | `return_type` 为 `give_answer` 且有 `final_answer` 字段，就可设置 `success=1`、返回状态码 3。即使答成了剧集，也可能通过这道检查 |
| [DFS.to_json](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L65-L92) 导出记录 | 若有未剪枝的提交路径，优先选它。否则若有主动放弃的路径，可随机选一条，也写入 `valid_data=True`。[预处理入口](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L41-L49)只按 `valid_data` 初筛。阅读记录时还要查 `finish_type` 才能区分 `give_answer` 与 `give_up` |
| ToolEval 判定通过 | ChatGPT 结合指令与轨迹按规则评判。论文附录 A.5 允许不可解任务主动放弃。即便任务可解，充分尝试所有接口仍未获得有用信息时，放弃也可能判为通过 |

因此，论文说“保留通过的路径”，不能从导出脚本推算发布数据中放弃样本的比例。论文表 3 用同一个 ChatGPT 在单工具、同类多工具和同集合多工具三类指令上比较，三类平均通过率为单次 ReAct 35.3%、ReAct@N 44.5%、DFSDT 63.8%。ReAct@N 反复从头尝试到总成本与 DFSDT 相近，只要一次成功就算通过。这个对照支持在这组任务中保留分支，但无法分离复用历史与提示已试动作各自的贡献。

## 4. 不查外部资料，也能搜索多条推理路径

### 24 点如何逐层挑选算式

[Tree of Thoughts（ToT，思维树）](https://arxiv.org/abs/2305.10601) 让一个“想法”对应一段可以单独评价的推理。在 24 点里，一步就是取出两个数做四则运算，把结果放回。原题的每个数必须恰好用一次。下面根据论文图 2 和第 4.1 节重排两条路径，`left` 表示剩下的数。

```text
4 9 10 13
├─ A  4 + 9 = 13   (left: 10 13 13)
└─ B  13 - 9 = 4   (left: 4 4 10)
      └─ 10 - 4 = 6   (left: 4 6)
         └─ 4 * 6 = 24   (left: 24)
```

沿 B 走，先算出一个新的 4，再用 10 减去原来的 4，最后得到 $(13-9)\times(10-4)=24$。只看 `4 4 10` 足以继续运算，但要写回完整算式，还得知道两个 4 分别从哪里来。

[作者配置](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L46-L54) 采用限制宽度的广度优先搜索。[每轮](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L49-L88)让当前路径各前进一步，将所有候选放在同一层比较，整层最多留下 $b$ 条。模型按[提示](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/prompts/game24.py#L52-L64)列出多种运算，[程序按行拆开](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L34-L37)，再请模型[判断剩余数字能否凑出 24](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/prompts/game24.py#L66-L105)。

首次遇到一个估值提示时，示例配置采样三次。[代码](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L92)给 `sure`、`likely`、`impossible` 分别赋 20、1、0.001 分并求和。论文第 4.1 节把中间档称为 `maybe`，实现里用的是 `likely`。假设模型对 A 误判一次，观察宽度如何影响结果。

| 候选 | 三次判断（教学示意） | 总分 |
|---|---|---:|
| A，剩 `10 13 13` | `sure`、`impossible`、`impossible` | $20+0.001+0.001=20.002$ |
| B，剩 `4 4 10` | `likely`、`likely`、`likely` | $1+1+1=3$ |

当 $b=1$，只留下 A。穷举 A 余下两步的合法运算找不到解，有解的 B 却已被淘汰。若这层只有这两个候选，改成 $b=5$ 就能同时保留。**估值用来排序** ，分数高也可能走进死路。

[估值缓存](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L6-L26) 会复用相同提示的分数，同一轮完全相同的路径文本重复出现时后者得零分。`4+9` 和 `9+4` 文字不同，虽然剩余数字相同、可以复用估值，仍可能占两个名额。[Graph of Thoughts](https://arxiv.org/abs/2308.09687) 允许把多个想法汇入同一个后继节点。具体任务中哪些状态可以合并，仍要看后续计算需要保留什么信息。

### 生成了正确答案，能把它选出来吗

[公开任务](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L27-L36) 共四轮。前三轮做运算，剩下 24 时还要[让模型还原完整算式](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L65-L73)。[模型给答案估值](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L83)仍用于排序，真正计分时才由 [test_output](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L44-L55) 取末行等号左侧，检查原数和各自出现次数，再用符号计算库 SymPy 检查结果是否为 24。只交 `4 * 6 = 24` 会因数字不符而失败。反过来，即使中间算错，只要末行写对也能过关。

论文第 4.1 节、表 2 用 GPT-4 在 100 道较难的题上比较。先看同样采样 100 次的三种读法，再与逐步筛选作比较。

| 方法 | 怎样统计成功 | 成功率 |
|---|---|---:|
| 思维链（CoT） | 每次独立写完步骤和答案，按单条输出取平均 | 4.0% |
| CoT 自一致性（CoT-SC，$k=100$） | 100 份答案按多数投票选出一份，再看对错 | 9.0% |
| CoT（best of 100） | 外部验算器逐份检查，只要有一份通过就算解出（oracle 口径） | 49% |
| ToT，$b=1$ | 每层比较多个候选，保留一条，最终通过验算 | 45% |
| ToT，$b=5$ | 每层最多保留五条，最终至少一条通过验算 | 74% |

**9% 与 49% 的差距在于怎样选答案** 。即使 100 份里有一份正确，错误算式重复得更多，投票仍可能选错。49% 衡量这批候选里有解的题目比例，依赖外部验算才能识别这些解。[运行入口](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/run.py#L24-L39)也区分候选平均得分和至少一个通过的题目比例。某题留五条、仅一条正确，前者记 $1/5$，后者记 1。

这些数字还受采样和预算影响。附录 B.3 表 7 按当时价格估算，CoT 采样 100 次每题约 0.47 美元，宽度 5 的 ToT 约 0.74 美元。[仓库说明](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L81-L84)指出，宽度 5 的公开日志来自论文之后另一次运行，得分为 **69%** ，论文报告的是 74%。

### 显式树搜索和推理模型

DFSDT 与 ToT 由外部程序保存、比较和选择路径。[OpenAI o1](https://openai.com/index/learning-to-reason-with-llms/) 和 [DeepSeek-R1](https://arxiv.org/abs/2501.12948) 的研究还展示了通过训练让模型在一次回答中花更多时间检查结果、尝试其他思路的做法。仅凭这种行为，无法推断模型内部运行了某种固定的树搜索算法。

## 原文与实现

- 动作与接口见第 1 节的原论文和协议。VisualWebArena 的[官方实现](https://github.com/web-arena-x/visualwebarena)可对照图 2 跟踪编号如何变成一次点击。
- Qin 等，[ToolLLM（ICLR 2024 Spotlight）](https://yujia-qin.github.io/) 的图号、表 3 和附录判分规则按 [arXiv v2](https://arxiv.org/pdf/2307.16789v2) 标注，训练样本和分支处理参见 [OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench/tree/d56fdd89faf8c91fa135090b212bb9057ee5cfc2)。
- Yao 等，[Tree of Thoughts（NeurIPS 2023）](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html) 的表 2、表 7 分别给出成功率和费用，估值规则与验算逻辑见 [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm/tree/8050e67d0e3a0fddc424d7fa5801538722a4c4cc)。
