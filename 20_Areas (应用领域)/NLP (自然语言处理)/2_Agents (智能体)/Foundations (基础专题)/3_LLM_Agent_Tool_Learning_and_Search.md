---
type: overview-note
tags: [nlp, agent, language-model, multimodal, retrieval, fine-tuning, prompt-engineering]
status: todo
aliases: [工具学习与规划搜索, Agent 工具学习与搜索]
---
# 语言模型怎样学会用工具，又怎样在多条路径中选择？

阅读顺序（第 3/4 篇） · [① Agent 概览](1_LLM_Agent_Overview.md) → [② Agent 基础原理](2_LLM_Agent_Foundations.md) → ③ 工具学习与规划搜索 → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!abstract] 快速回顾
> “在美国区找一部片名含 Batman 的电影，排除剧集。”要稳定完成这类任务，智能体既要知道当前有哪些动作可用、把“排除剧集”准确落成可执行的参数，又要在首次尝试受阻后决定换哪条路继续探索。从系统视角看，**接口** 决定动作如何表达与校验，**训练** 改变模型选择和调用工具的策略 $\pi_\theta$，**搜索与验算** 则让系统在推理期比较并筛选多条候选路径。

[ReAct 图 1](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png) 的 Apple Remote 百科查询已由[基础原理](2_LLM_Agent_Foundations.md)与 [ReAct 精读](../ReAct/ReAct_paper_notes.md)拆解过：模型按自回归方式输出 `Search[Apple Remote]`，遇到停止序列后交由控制程序执行并取回观察（详见[基础原理第 4.1 节](2_LLM_Agent_Foundations.md)）。本篇把镜头推进到“动作”与“决策选择”内部，先用影片查询比较几种动作表达方式，再沿着“结构化约束 → 工具学习 → 失败回退 → 推理期搜索”逐步展开。

## 1. 动作怎样从文字变成一次操作？

在[基础原理](2_LLM_Agent_Foundations.md)的交互形式化中，每一步的模型输出都会被解析为环境可执行动作 $a_t$。**动作空间** （$\mathcal{A}$）限定了当前环境实际允许智能体执行的操作集合——即便模型在文本里写出“把它加入片单”，只要系统没有暴露对应能力，这句话就无法落为真实操作。API（应用程序编程接口）则明确规定了外部服务能接收哪些请求、每个参数的类型与约束。模型负责在上下文 $c_t$ 下提出动作，执行器负责解析、校验并真正调用外部服务，最后把结果封装为新的观察 $o_t$ 交还给模型。

不同系统表达动作的方式差异很大，下表用同一道影片查询任务对比四种常见形态：

| 交互方式 | 模型可能写出什么（教学示意） | 接口需要解决什么问题 |
|---|---|---|
| 文本命令，如 ReAct 的领域专用语言（DSL） | `Search[Batman]` | 用约定的关键词和括号切分操作名及参数；只收一个标题的命令难以直接表达“排除剧集”等复合过滤条件 |
| 结构化函数调用（Function Calling） | `search_by_title` 加 `{"title":"batman","country":"us","show_type":"movie"}` | 用 JSON Schema 描述字段名、类型和允许值；但字段语法合法并不保证地区或过滤条件选得对 |
| 可执行代码，如 CodeAct | `[m for m in results if m["type"] == "movie"]` | 解释器可复用前序结果、执行循环与条件筛选，并直接返回运行时报错信息 |
| 带视觉标记的网页动作，如 VisualWebArena | `click [31]` | 将“图中那个链接”这样的视觉指向，准确映射到当前页面的元素编号与坐标位置 |

前三行主要改变了动作的**表达与组合方式** ，第四行则着重解决模型**如何把多模态画面中的目标对象落实为可引用动作** ——一旦完成目标编号，点击本身仍可写成文本命令或结构化函数调用。

### 1.1 结构化输出、约束解码与上下文预算

在文本命令和早期函数调用实现中，系统往往只靠提示词叮嘱模型“严格按 JSON 格式输出”。但大语言模型底层按 token 逐个采样，单靠提示词很容易出现**格式漂移** ：模型可能在 JSON 前后补上解释性文字或 Markdown 代码块，漏写引号、多出尾随逗号、拼错字段名，或者填入 Schema 未定义的枚举值，导致下游解析器直接报错。

为了在解码阶段就堵住这类语法错误，现代系统普遍引入**结构化输出** （Structured Outputs）与**约束解码** （Constrained Decoding）。一种做法是把目标格式编译为自动机——正则表达式及部分简单的 JSON Schema 可用有限状态机（FSM）处理，涉及任意深度嵌套的上下文无关文法（CFG）则可用带栈的下推自动机（PDA）处理。在自回归生成的每一步，解码器都会根据当前自动机状态查出所有**能够合法续写** 的词表 token，并将其余非法 token 的 logits 掩码置为 $-\infty$（等价于把它们经 softmax 后的采样概率清零），再执行后续采样或贪心解码。学术工作如 [Geng 等（EMNLP 2023）](https://arxiv.org/abs/2305.13971)、[Willard 与 Louf（2023）](https://arxiv.org/abs/2307.09702) 及推理引擎优化 [XGrammar](https://arxiv.org/abs/2411.15100) 系统发展了这类语法约束解码方法，[OpenAI Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/) 也将其与针对性后训练结合，直接用于 API 层的严格 Schema 约束。

不过，约束解码解决的是**形式合法性** ，而不是**决策正确性** ——**语法合法不等于参数语义正确，也不等于调用时机正确** 。即使掩码强制模型输出了完全符合 JSON Schema 的 `{"title":"batman","country":"uk","show_type":"movie"}`，解码器也无法阻止模型把目标地区 `us` 错写成 `uk`，或者在当前工具集合里根本没有合适接口时强行捏造一次调用。此外，如果整段回复都被死板地锁死在紧凑 JSON 中，模型反而可能失去在填参之前先梳理条件的文本推理空间；因此工程上常允许模型先输出推理文本，再进入受约束的调用段，或通过专门的思考字段与调用字段分离两者。

还需留意工具接口带来的**上下文预算开销** 。每接入一个工具，它的名称、自然语言功能描述与参数 JSON Schema 通常都要拼进上下文 $c_t$。工具只有三五个时开销微乎其微；但当候选工具增至数十甚至上百个，仅工具说明就可能消耗数千至上万 token，挤占历史观察与推理所需的上下文与注意力预算，还会因相似工具描述过多而引发混淆。这也是后文第 2 节在面对上万个 API 时必须先做检索筛选的根本原因。

### 1.2 函数调用和代码各自解决什么问题？

即便有了清晰的接口定义，模型在开放场景下仍可能编造名称看似合理、实际并不存在的函数，或传错参数组合。[Gorilla](https://arxiv.org/abs/2305.15334) 结合监督微调与接口文档检索来抑制这类 API 幻觉，并在 APIBench 上评测调用准确性；后续的 [Berkeley Function Calling Leaderboard（BFCL）](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) 进一步覆盖多函数、并行调用与“无关函数拒调检测（Irrelevance Detection）”，专门考查当给定函数全都不适用时，模型能否克制调用冲动而非硬选一个凑数。

在工程集成层面，不同工具往往拥有各异的封装协议。**模型上下文协议** （[MCP](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)）统一了客户端与外部工具服务器之间的交互契约：客户端通过 `tools/list` 动态发现可用工具及其 Schema，通过 `tools/call` 发起调用并接收标准化结果。MCP 解决的是工具接入与解耦的“通信层”问题，而“此刻该不该调用、选哪一个工具”仍由语言模型与控制程序共同决定。

当任务涉及多步数据加工与流程控制时，单次 JSON 函数调用会显得笨重——每一步筛选、循环或条件分支都得把中间结果传回模型再发下一轮调用。[CodeAct](https://arxiv.org/abs/2402.01030) 选择直接让模型输出可执行的 Python 代码作为统一动作表示。例如，若要为多部电影批量整理海报，模型可以把查询结果保存在变量里，用循环遍历条目，只在海报地址存在时才下载并生成缩略图。如此一来，多个工具之间可以直接通过内存变量传递数据，一次模型回复就能驱动多步操作；如果运行抛出 `KeyError` 等异常，解释器返回的堆栈信息又成为直接的观察，便于模型检查字段名后修正代码。相对地，直接执行模型生成的代码会扩大安全攻击面，工程上必须配合容器或虚拟机等隔离沙箱来约束文件、网络与权限边界——[OpenHands](https://arxiv.org/abs/2407.16741) 中的 CodeActAgent 便是在受控沙箱内将命令行与 IPython 解释器统一为代码执行环境。

### 1.3 视觉接地和 Set-of-Mark

文本接口假设环境信息都能无损地写成文字，但网页与桌面界面里往往包含大量视觉线索。设想用户给出一张寿司拼盘照片，要求进入对应帖子的评论区。如果只读取网页文本，文档对象模型（DOM）保留了标签层级，无障碍树（AXTree）提炼出了链接与按钮的角色和名称，但页面上可能同时出现多处“评论”链接；只要图片缺少足够具体的替代文本，单凭纯文字仍很难分辨哪一张缩略图对应用户的参考图。

要在语言模型中引入图像信息，主流**多模态大语言模型** （MLLM / VLM，例如代表性的 [LLaVA（NeurIPS 2023）](https://arxiv.org/abs/2304.08485) 架构）通常采取“视觉编码器 + 投影器 + 语言模型”的拼接范式：图像先经视觉编码器切分为若干图块（patch）并提取视觉特征，再通过模态投影模块映射至语言模型的嵌入空间，形成一串**视觉 token** （visual tokens）。这些视觉 token 与提示词中的文本 token 拼接在同一个自回归上下文 $c_t$ 中，共同参与自注意力计算，使模型能同时理解图文语义。

然而，“看得懂图像”并不自动意味着“点得准位置”。多模态大语言模型的输出端依然是逐个预测离散文本 token 的自回归解码头。如果要求模型直接输出屏幕上的连续像素坐标或归一化坐标，空间定位就不得不经过多位数字的文本拼接；一旦屏幕分辨率变化、布局密集或数字出现微小漂移，点击坐标就可能偏离按钮或误触相邻链接。

为此，许多多模态智能体通过**视觉接地** （Visual Grounding）接口把连续空间定位转化为离散索引选择——既可把图像区域与页面结构化元素编号对齐，也可以在图像上直接叠加离散视觉标签。[Set-of-Mark（SoM）](https://arxiv.org/abs/2310.11441) 正是在候选对象上绘制带编号的醒目标记，让模型只需输出目标编号即可完成指向。下图展示了该机制在网页任务中的落地方式：请先看右上角的参考图，再在中间带框截图里区分寿司缩略图本身与它右侧的评论链接。

![VisualWebArena 给网页元素编号，智能体对照寿司参考图选择评论链接 31](../../../../99_Assets%20(资源文件)/images/VisualWebArena_Figure2.png)

*图源为 Koh 等，[VisualWebArena](https://arxiv.org/abs/2401.13649)，[ACL 2024 图 2，第 884 页](https://aclanthology.org/2024.acl-long.50/)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅从论文页面截取原图。左侧是原网页，中间的彩框和文字列表共用编号，右侧是模型收到的任务和输出。*

一次完整的视觉标记点击经过三个衔接紧密的环节：

1. **为候选元素编号并建立映射** ：[观察处理器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1121-L1135)在当前页面截图上框出可交互元素，生成编号与文本列表，并在程序内部保存“编号 → 页面元素坐标”的映射表。
2. **图文共入同一上下文并输出离散索引** ：[提示构造器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322)把任务描述、当前网址、编号文字列表、上一步动作连同[带框截图与参考图](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L371-L398)一并送入多模态模型。可以看到，最下方帖子的图片编号是 29，旁边的 `183 comments` 才是 31，模型由此输出 `click [31]`。
3. **查表执行并在新观察中重定位** ：[浏览器执行程序](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/actions.py#L1300-L1306)按编号[查出元素中心坐标](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1204-L1215)并触发点击。点击完成后，还需借助新网址或帖子标识核实是否确实进入了目标评论区；一旦页面发生滚动或刷新，编号 31 可能已对应别的控件，必须依据新一轮观察重新定位。

### 1.4 工具怎样把结果交还给模型：ACI 的底层逻辑

决定工具交互成败的，不只是动作怎么发出去，同样包括**环境反馈怎么送回来** 。[SWE-agent（NeurIPS 2024）](https://arxiv.org/abs/2405.15793) 把专门面向语言模型设计的命令集合、观察格式与反馈机制统称为**智能体与计算机的交互接口** （Agent-Computer Interface，ACI）。

ACI 背后的底层逻辑，源自人类操作者与大语言模型在信息处理机制上的根本差异：人类可以在终端里滚动浏览几千行代码、用交互式编辑器微调光标，而语言模型面对的是**有限的上下文窗口、有限的注意力带宽以及逐轮离散文本观察** 。如果直接把原生态命令行输出整段倒给模型，大量无关日志会迅速淹没关键信息；反过来，若在修复文件第 700 行时机械截断、只展示前 100 行，又会把目标代码彻底丢掉。

因此，好的 ACI 设计核心追求两点：**高信噪比** 与**可纠错性** 。在 SWE-agent 的文件查看器中，接口一次最多展示 100 行并附带明确行号，同时提供 `goto` 与搜索命令让模型按需跳转到目标区域，既节省上下文预算又保留精确定位能力；当编辑操作触发静态检查器可捕获的语法错误时，系统不会把坏文件直接留给后续步骤，而是自动撤销本次修改，并返回报错位置以及修改前后的代码片段，方便模型即时修正。由此可见，即使模型权重 $\theta$ 完全不变，只要把面向人类的工具包装成契合 LLM 注意力特性的高信噪比、可纠错接口，任务的实际解决率也能发生显著变化。

## 2. 模型怎样学会选择和调用工具？

设计好动作与反馈接口后，下一个问题自然落回模型本身：语言模型怎样判断“现在需不需要调用工具”？当外部接口多达上万个时，又怎样挑出正确的那一个并填对参数？

### 2.1 何时值得调用？

如果已有可靠信息表明 Batman 在美国区属于电影，模型直接作答即可，多调一次工具反而增加延迟和费用；但如果手头信息只覆盖英国区，美国区的情况仍须查证。怎样让模型通过训练学会区分这两类情境，而不是机械地逢题必查或拒不调用？

[Toolformer](https://arxiv.org/abs/2302.04761) 给出了一个完全依托语言模型自身目标函数的自监督思路：先用少量示例提示模型在无标注语料的不同位置提出候选工具调用，实际执行这些调用拿到返回值后，比较以下三种输入条件下模型预测原文后续 token 的加权交叉熵损失（下表数值为教学示意）：

| 输入变化 | 教学示意中的加权损失 |
|---|---:|
| 不插入调用 | 3.0 |
| 只插入调用，隐藏返回值 | 2.6 |
| 插入调用及返回值 | 1.4 |

损失越小，说明给定前文时，模型预测原文后续内容越容易。为了剔除“仅靠写下调用语法本身带来的偶然收益”，Toolformer 取前两种对照中的较小损失作基准 $L_i^- = \min(L_i^{\text{无调用}}, L_i^{\text{仅调用}})$，仅保留净改善 $L_i^- - L_i^+ \ge \tau_f$ 的调用；上例中净改善为 $2.6 - 1.4 = 1.2$。若设定筛选阈值为 1，这条调用就会被保留；如果第三行损失变成 2.2，净改善只有 0.4，这条调用就会被过滤掉。作者随后用筛出的工具增强语料微调模型，使其内化“何时插入工具调用有助于后续生成”的能力。当然，这种自监督信号衡量的仍是“返回值对文本续写有多大帮助”，无法直接权衡真实外部调用的计费成本或业务副作用。

### 2.2 怎样从上万个接口中找出合适的几个？

回到第 1 节提到的上下文预算瓶颈：如果工具库里只有三五个函数，可以全部塞进提示词；但面对成千上万个真实 API 时，把全部文档放进上下文既装不下、也会严重稀释注意力。[ToolLLM](https://arxiv.org/abs/2307.16789) 因此把问题拆解为**先检索、再调用** 两个协同阶段。作者从 RapidAPI 收集了 16,464 个真实接口，利用 ChatGPT 基于接口文档构造多样的用户指令、标注相关 API，并在真实 API 反馈下生成示范轨迹，形成 **ToolBench** 数据集（论文第 2.3 节报告保留了 126,486 对指令与解题路径）。

| 模型 | 从什么示范中学习 | 收到影片问题后做什么 |
|---|---|---|
| API 检索器 | [训练时](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/retrieval/train.py#L66-L100)把用户指令与相关接口文档配对，以同批次内其他文档作为负对照 | 分别把指令和文档编码为向量，按[余弦相似度](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/retriever.py#L30-L56)排序，[核对本地文档](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L138-L155)后选出少量候选（题目已指定接口时可跳过） |
| ToolLLaMA 调用模型 | 监督微调，给定入选文档与交互历史 $h_{t-1}$，预测示范者的下一步回复 | 阅读候选接口说明与已有上下文，填写函数名和参数，根据返回值决定继续调用或直接作答 |

在 [ToolLLM v2 图 3](https://arxiv.org/pdf/2307.16789v2#page=4) 的示例中，`Search By Title` 要求提供片名和地区，可选参数 `show_type` 默认为 `all`。下面沿用图中的片名和字段，简化函数名与返回结果，演示一次完整交互（教学示意）：

```text
用户      在美国区找一部片名含 Batman 的电影，排除剧集。
模型      Action: search_by_title
          Action Input: {"title":"batman","country":"us","show_type":"movie"}
执行器    按函数名找到服务，发送参数，取回结果。
观察      [{"title":"Batman","type":"movie"}]
模型      美国区查询返回的电影中有《Batman》。
```

这一过程同样严格区分“决策”与“执行”：[调用模型](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/tool_llama_model.py#L87-L124)只负责产出请求文本，[执行器](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L330-L358)才真正向外部服务发包并取回观察。这种两阶段拆分也方便定位错误来源：如果候选列表里只有按演员检索的接口，问题出在检索器召回；如果正确文档就在眼前，模型却漏填 `show_type` 导致结果按默认值混入剧集，问题就出在调用参数决策上。

按 ToolBench 的格式将上述示意改写为微调数据时，这段交互会按决策边界拆成两条监督样本：第一条给出问题和工具说明，监督模型写出 `Action` 与 `Action Input`；第二条则把调用和返回的观察也放进输入，监督模型调用 `Finish`，以 `return_type="give_answer"` 和 `final_answer` 提交最终答复。如果误把未来的观察提前塞进第一条输入，模型就会在“还没查之前就偷看结果”，学不到真实的调用决策。关于只在助手输出位置计算损失、屏蔽观察位置的通用原理与公式，可对照[基础原理第 5.1 节](2_LLM_Agent_Foundations.md)中的观察词元损失掩码（Observation Token Masking）。

> [!note]- 源码里的“单轮”监督与版本差异
> [Tree.py](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Tree/Tree.py#L137-L169) 沿路径回溯，在 `Action Input` 节点去掉末尾工具回复，保留助手消息。[预处理](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L17-L108)整理函数名与参数，[单轮模板](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/tool_conversation.py#L276-L287)和[训练脚本](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/train/train.py#L110-L166)让每条有效样本只对最后的助手回复计算[交叉熵](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)。此前观察保留在可读输入中，标签被忽略。分词长度核对失败时，脚本还可能忽略整条样本。
>
> 论文第 3.2 节微调的是 LLaMA-2 7B。[README](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L150) 列出了不同版本的权重，其中的[训练命令](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L209-L215)仍指向较早的 `huggyllama/llama-7b`。

### 2.3 为什么同一个调用隔天可能失败？

面向真实在线 API 的工具学习还面临一个评测难题：外部服务本身是不稳定的，接口可能下线、更改字段、触发限流或遇到网络与鉴权故障。因此，同一个模型隔段时间重跑 ToolBench，得分波动未必来自模型退化，而可能纯粹源自外部环境变化。[StableToolBench](https://arxiv.org/abs/2403.07714) 通过构建虚拟 API 服务器来缓解这种漂移——对历史上成功过的请求优先复用缓存，遇到无法实时获取响应的接口时，则依据接口文档和可用调用示例模拟返回值。这种做法显著提高了不同模型之间的可重复对比度，但也要清楚它的边界：模拟返回值只能测试模型是否按文档正确调用，无法证明真实线上服务此刻依然可用。

## 3. 第一次选错后，怎样换一条路？

单步调用总有走不通的时候——接口可能缺字段、查不到目标数据，或者初次思路本身就有误。如果把“先找影片，再取海报”这类子目标拆解与先后编排称为**规划** ，那么当第一条路受阻时，系统就需要某种搜索机制，在多条备选路径之间做出切换与比较。把每个可继续决策的交互历史看作树中的一个节点，把不同的下一步动作看作从该节点伸出的分支，交互过程就自然展开为一棵决策树。

### 3.1 DFSDT 先走一条，必要时退回

ToolLLM 提出的 **DFSDT** （基于深度优先搜索的决策树）采用“先沿一条路探到底，走不通再退回分岔点换路”的策略。假设用户在查完片名后追加了“找海报”的需求，用 $h$ 表示分岔点之前已经完成的交互历史：

```text
h 已知片名和地区，还缺海报（教学示意）
├─ A 按片名查详情 → 没有海报，模型选择放弃这条路径
└─ B 按片名查图片 → 取得海报地址，模型提交答复
```

如果程序只在失败尝试 A 的末尾继续追加新动作，模型每走一步都要背着此前的所有弯路与冗余观察；反之，如果彻底从头重来，又得把“查片名”这类已经成功的步骤重跑一遍。树搜索则允许程序直接切回干净的分岔历史 $h$，把已尝试的调用、参数和返回结果等作为提示附加上去，再从这里展开新分支 B。

以[公开示例](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L280-L294)中的 `DFS_woFilter_w2` 为例，它在[每个节点最多展开两个分支](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L464-L478)，省去了先批量生成再投票排序的环节。探索某个分支时，程序先[复制本地状态再执行动作](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L255-L275)，并把结果[写回当前分支记录](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L286-L319)。假如走完 A 后模型通过 `Finish` 提交 `give_up_and_restart`，[执行器返回状态码 4](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L318-L329)。在这条简化路径上，程序[从放弃节点按 DFS 递归层级回退两层](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L120-L146)；只要分岔节点 $h$ 还有剩余尝试额度，就会[列出此前已试过的调用](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L148-L181)，提示模型尝试不同的动作，例如分支 B。如果放弃发生得更晚或分支额度已经耗尽，实际能够退回并切换的位置也会相应改变。

这里有一个在真实系统里极易被忽略的边界：**回退只恢复程序保存的对话历史和本地状态，并不能撤销真实世界已经发生的副作用** 。已扣除的 API 费用、已发出的邮件或已提交的订单，都不会因为树搜索指针退回上一层而自动撤回。因此，对于带外部副作用的操作，通常需要先在只读查询或沙箱模拟环境里试探比较，确认方案后再向真实服务提交。

### 3.2 提交、导出和判分是三个判断

阅读工具搜索系统的实验报告或源码时，必须把“执行器收到提交”、“导出脚本筛出有效轨迹”和“评测器判定任务通过”三道检查分开看：

| 环节 | 实际检查了什么 |
|---|---|
| 执行器收到 `Finish` | 只要 `return_type` 为 `give_answer` 且带有 `final_answer` 字段，就可置 `success=1` 并返回状态码 3；即便最终答成了剧集，也能通过这一层格式检查 |
| [DFS.to_json](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L65-L92) 导出记录 | 若存在未剪枝的提交路径，优先导出它；否则若存在主动放弃的路径，可随机选一条，同样写入 `valid_data=True`。[预处理入口](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L41-L49)只按 `valid_data` 初筛，因此阅读数据时仍需核查 `finish_type` 才能区分 `give_answer` 与 `give_up` |
| ToolEval 判定通过 | 由 ChatGPT 结合指令与完整轨迹按规则评判。论文附录 A.5 允许不可解任务主动放弃；即便任务本身可解，在充分尝试所有候选接口仍未获得有效信息时，合理放弃也可能被判通过 |

正因如此，虽然论文表述为“保留通过的路径”，但单看导出脚本并不能推算公开数据集中放弃样本的实际占比。在性能对比上，论文表 3 使用同一个 ChatGPT 在单工具（I1）、同类多工具（I2）和同集合多工具（I3）三类指令上评测，三类平均通过率分别为单次 ReAct **35.3%** 、ReAct@N **44.5%** 、DFSDT **63.8%** 。其中 ReAct@N 反复从头重试直到总成本与 DFSDT 大致相当，只要有一次成功就算通过。这组对照说明在多步工具调用任务中保留搜索树分支明显优于盲目重头采样，但仍无法单独拆出“复用前序历史”与“显式提示已试失败动作”各自贡献了多少增益。

## 4. 不查外部资料，也能搜索多条推理路径

上一节的树搜索围绕外部工具调用展开，其实即便完全不调用外部接口，纯靠语言模型自身的内部推理，也可以把解题过程组织成一棵搜索树，通过投入更多推理期计算来换取更高的解题成功率。

### 4.1 24 点如何逐层挑选算式？

[Tree of Thoughts（ToT，思维树）](https://arxiv.org/abs/2305.10601) 把一段可以独立评估的中间推理定义为一个“想法”（thought）。在经典的 24 点游戏里，每一步就是从当前剩余数字中取出两个做四则运算，再把结果放回，要求原题给出的四个数恰好各用一次。下面依据论文图 2 与第 4.1 节重排两条候选路径，`left` 表示当前还剩的数字：

```text
4 9 10 13
├─ A  4 + 9 = 13   (left: 10 13 13)
└─ B  13 - 9 = 4   (left: 4 4 10)
      └─ 10 - 4 = 6   (left: 4 6)
         └─ 4 * 6 = 24   (left: 24)
```

沿路径 B 推进时，先由 $13 - 9$ 算出一个新的 4，再用 10 减去原本的 4 得到 6，最后凑出 $(13-9)\times(10-4)=24$。请注意状态表示里的一个细节：单看中间状态 `4 4 10` 已经足够继续往下做算术，但要在最后还原出完整算式，系统还必须沿着路径记住这两个 4 分别从何而来。

在[作者配置](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L46-L54)中，24 点采用限制宽度的广度优先搜索（本质上即束搜索，Beam Search）。[每轮搜索](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L49-L88)让当前保留的路径各推进一步，再将整层候选统一打分、最多留下前 $b$ 条。具体流程上，模型先按[提议提示](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/prompts/game24.py#L52-L64)列出可行运算，[程序按行切分](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L34-L37)为候选节点，再由模型依据[估值提示](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/prompts/game24.py#L66-L105)判断剩余数字凑出 24 的可能性。

首次遇到某个剩余数字状态时，示例配置会让模型独立估值三次。[实现代码](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L92)将 `sure`、`likely`、`impossible` 分别映射为 20、1、0.001 分并求和（论文第 4.1 节把中间档记作 `maybe`，源码中实际使用的是 `likely`）。由于 `sure` 的权重远高于 `likely`，一次乐观误判就可能左右排序结果。下面的教学示意展示了搜索宽度 $b$ 为何至关重要：

| 候选 | 三次判断（教学示意） | 总分 |
|---|---|---:|
| A，剩 `10 13 13` | `sure`、`impossible`、`impossible` | $20+0.001+0.001=20.002$ |
| B，剩 `4 4 10` | `likely`、`likely`、`likely` | $1+1+1=3$ |

当宽度 $b=1$ 时，系统只能留下分数更高的 A；然而穷举 `10 13 13` 余下两步的合法四则运算实际无法凑出 24，真正有解的 B 却已在这一层被提前淘汰。如果把宽度放宽到 $b=5$，A 与 B 就能同时保留到下一层。由此可见，**启发式估值的作用是排序而非证明** ，高分分支依然可能通向死胡同，适度的搜索宽度正是为了吸收估值噪声。

在工程细节上，[估值缓存](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L6-L26)会复用相同提示的打分，并在同一层遇到完全相同的路径文本时把重复项置零。不过 `4+9` 与 `9+4` 的表面文字不同，即便剩余数字完全一致、可以复用估值，仍可能在宽度 $b$ 中各占一个名额。[Graph of Thoughts（思维图）](https://arxiv.org/abs/2308.09687) 进一步放宽了树结构限制，允许把多条思路汇合到同一个后继节点；具体任务中哪些状态可以等价合并，则取决于后续推理是否还依赖路径细节。

### 4.2 生成了正确答案，能把它选出来吗？

回到 24 点的[公开任务流程](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L27-L36)，整道题共分四轮：前三轮逐次做二元运算，凑出 24 后，第四轮还要[让模型把分步运算还原为完整算式](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L65-L73)。搜索过程中，[模型对候选答案的估值](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L83)只负责排序，最终是否算解出，交由确定性验算函数 [test_output](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L44-L55) 裁定：它截取末行等号左侧的表达式，逐一核对是否恰好用到了原题的四个数字，再用符号计算库 SymPy 验算结果是否等于 24。因此，只交 `4 * 6 = 24` 会因缺少原数而判错；反过来，即使中间某步写错，只要末行完整算式合法且等于 24 也能通过。

论文第 4.1 节、表 2 用 GPT-4 在 100 道较难的 24 点题目上做了系统对比。先对照同样采样 100 次的三种统计口径，再看引入逐层搜索后的变化：

| 方法 | 怎样统计成功 | 成功率 |
|---|---|---:|
| 思维链（CoT） | 每次独立写完步骤和答案，按单条输出取平均 | 4.0% |
| CoT 自一致性（CoT-SC，$k=100$） | 100 份答案按多数投票选出一份，再看对错 | 9.0% |
| CoT（best of 100） | 外部验算器逐份检查，只要有一份通过就算解出（oracle 口径） | 49% |
| ToT，$b=1$ | 每层比较多个候选，保留一条，最终通过验算 | 45% |
| ToT，$b=5$ | 每层最多保留五条，最终至少一条通过验算 | 74% |

表中最值得停下来细看的，是 **9% 与 49% 之间的巨大鸿沟——两者的候选池规模完全一样，差距全在“怎样把正确答案选出来”** 。当单次生成成功率极低时，100 份样本里可能只有一两份写对，而某种常见错法却重复出现多次，于是多数投票（CoT-SC）照样把错误答案推上第一；49% 反映的则是候选池里“实际存在正确解”的题目比例，但要把这 49% 真正兑现出来，必须依赖外部验算器逐条筛查。同样，[运行入口](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/run.py#L24-L39)也区分了“候选平均得分”与“至少一个候选通过的题目比例”：某题保留五条候选、仅一条正确时，前者记 $1/5$，后者记 1。

此外，讨论搜索收益时必须同时看预算与复现口径。论文附录 B.3 表 7 按当时 API 价格估算，CoT 采样 100 次每题约 0.47 美元，宽度 5 的 ToT 每题约 0.74 美元。[仓库说明](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L81-L84)也特意注明，公开日志对应的是论文发表后的另一次运行，宽度 5 的得分为 **69%** ，略低于论文表 2 报告的 74%。

### 4.3 推理期计算扩展、评估器与推理模型

把上面看到的 CoT-SC、DFSDT 与 ToT 放进更大的视野，它们都属于**推理期计算扩展** （Test-Time Compute Scaling）：不再只靠增大训练参数量或预训练语料，而是在解题阶段动态投入更多算力，以换取更高的推理与决策质量（[Snell 等，ICLR 2025](https://arxiv.org/abs/2408.03314) 指出，在较小模型已有一定解题能力、推理需求相对预训练规模较低时，同等总计算预算下按题目难度分配推理期算力可能优于单纯扩大模型参数）。当前主流的推理期扩展路线大致可分为三类：

| 路线 | 核心做法 | 典型代表 | 优势与局限 |
|---|---|---|---|
| 并行采样与筛选 | 独立采样多条完整思路，再通过多数投票或打分模型选出最优解 | CoT-SC、Best-of-N | 结构简单、天然适合并行；但样本间不共享中间信息，遇到单次命中率极低的难题时效率受限 |
| 显式树 / 图搜索 | 由外部控制程序维护中间状态节点，结合估值、剪枝与回溯探索多条路径 | ToT、DFSDT、Graph of Thoughts、[LATS（ICML 2024）](https://arxiv.org/abs/2310.04406)（结合蒙特卡洛树搜索（MCTS）与环境反馈） | 能把算力集中到更有希望的中间分支，且便于与外部环境交互结合；代价是编排复杂，高度依赖中间估值准确度 |
| 内化长思维链的推理模型 | 通过基于可验证奖励的强化学习（RLVR，见[概览第 3 节](1_LLM_Agent_Overview.md)与[基础原理第 5 节](2_LLM_Agent_Foundations.md)）等后训练，让模型在单次回答内自主展开长推理，呈现分解、检验与自我回溯行为 | [OpenAI o1](https://openai.com/index/learning-to-reason-with-llms/)、[DeepSeek-R1](https://arxiv.org/abs/2501.12948) | 无需外部程序硬编码树结构，模型可根据题目难度动态伸缩思考长度；但单次思考可能耗费大量输出 token，且仍受限于模型自身的内部验算能力 |

值得注意的是，尽管推理模型在输出中经常写出“等等，这一步算错了，换一种方法”之类的自我检验与回溯文本，但仅凭这类外显行为，并不能推断模型内部运行了某种固定的显式树搜索算法。

无论采用并行采样还是显式树搜索，24 点的 9% 与 49% 对照已经点明了一个共同瓶颈：**能否把推理期算力转化为准确率，极大取决于候选筛选器（验证或打分机制）有多可靠** 。在 LLM 推理与 Agent 系统中，常见的筛选器分为三类：

| 筛选机制 | 评估粒度与来源 | 在搜索 / 重排中的角色与局限 |
|---|---|---|
| 结果奖励模型（Outcome Reward Model，ORM） | 仅对完整轨迹或最终答案输出一个标量分数 | 训练标注相对容易（只需终态对错），适合 Best-of-N 终态重排；但无法定位错误出在哪一步，也可能给“过程出错却碰巧蒙对结果”的样本打高分 |
| 过程奖励模型（Process Reward Model，PRM） | 对推理链的每一步中间状态给出细粒度评分（见 [Lightman 等，ICLR 2024](https://arxiv.org/abs/2305.20050) 对 ORM 与 PRM 的系统对比） | 既可用于终态筛选，更能直接充当束搜索或 MCTS 的节点估值与早停剪枝信号；代价是步骤级高质量监督数据的构造与标注成本更高 |
| 确定性外部验证器（Deterministic Verifier） | 由程序执行客观检验，如 24 点的 SymPy 校验、代码单测、编译检查或数据库断言 | 可逐条筛查候选并提供奖励信号，可靠性取决于检查规则的覆盖度。例如上述 24 点实现核对了数字和结果，却没有限制只能使用四则运算；代码单测也受限于测试覆盖度，而开放式任务往往不存在此类验证器 |

由此，第 3 篇的三条主线便闭合在一起：结构化约束与高信噪比接口（ACI / 视觉接地）有助于准确执行动作、清晰传回观察；检索与微调教会模型在庞大工具库里选对动作；而推理期搜索、推理模型与可靠验证器，则决定了系统在面对复杂多步问题时，能否把额外的计算预算真正转化为更高的解题成功率。至于多次尝试之间的经验怎样跨回合留存、长上下文退化如何治理、以及没有完美验算器时该如何评估智能体，将在下一篇[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)中继续展开。

## 5. 原文与实现

- 动作接口、约束解码与协议：约束解码与结构化输出参见 [Geng 等（EMNLP 2023）](https://arxiv.org/abs/2305.13971)、[Willard 与 Louf（2023）](https://arxiv.org/abs/2307.09702)、[XGrammar](https://arxiv.org/abs/2411.15100) 与 [OpenAI Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/)；工具调用、代码动作、ACI 与 MCP 见第 1 节各原论文及协议链接。
- 多模态输入与视觉接地：通用多模态视觉 token 架构可参考 [LLaVA（NeurIPS 2023）](https://arxiv.org/abs/2304.08485)；Set-of-Mark 与网页视觉接地见 [VisualWebArena](https://arxiv.org/abs/2401.13649) 及其[官方实现](https://github.com/web-arena-x/visualwebarena)，可对照图 2 跟踪元素编号如何变成一次点击。
- 工具检索与树搜索：Qin 等，[ToolLLM（ICLR 2024 Spotlight）](https://openreview.net/forum?id=dHng2O0Jjr) 的图号、表 3 和附录判分规则按 [arXiv v2](https://arxiv.org/pdf/2307.16789v2) 标注，训练样本和分支处理参见 [OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench/tree/d56fdd89faf8c91fa135090b212bb9057ee5cfc2)。
- 思维树与推理期扩展：Yao 等，[Tree of Thoughts（NeurIPS 2023）](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html) 的表 2、表 7 分别给出成功率和费用，估值规则与验算逻辑见 [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm/tree/8050e67d0e3a0fddc424d7fa5801538722a4c4cc)；MCTS 代理搜索见 [LATS（ICML 2024）](https://arxiv.org/abs/2310.04406)，ORM 与 PRM 对比见 [Lightman 等（ICLR 2024）](https://arxiv.org/abs/2305.20050)，推理期算力分配分析见 [Snell 等（ICLR 2025）](https://arxiv.org/abs/2408.03314)。
