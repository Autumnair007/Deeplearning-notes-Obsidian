---
type: overview-note
tags: [nlp, agent, language-model, multimodal, retrieval, fine-tuning, prompt-engineering]
status: todo
aliases: [工具学习与规划搜索, Agent 工具学习与搜索]
---
# Agent 的工具学习与规划搜索

阅读顺序（第 3/4 篇） · [① Agent 概览](1_LLM_Agent_Overview.md) → [② Agent 基础原理](2_LLM_Agent_Foundations.md) → ③ 工具学习与规划搜索 → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!abstract] 工具调用与搜索的分工
> “在美国区找一部片名含 Batman 的电影，排除剧集。”一个语法正确的查询仍可能把剧集混进结果。工具接口规定有哪些参数可选，模型根据任务填写参数，程序执行后还要核对返回的地区与类型。如果还要找到海报，系统就需要根据已有结果安排下一次查询。

[ReAct 图 1](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png) 中的 `Search[Apple Remote]` 只需给出条目名。[基础原理](2_LLM_Agent_Foundations.md) 和 [ReAct 精读](../ReAct/ReAct_paper_notes.md) 介绍了控制程序如何从回复中解析这个动作。影片查询同时涉及片名、地区和节目类型，适合用它比较不同动作接口。

## 1. 动作表示与工具执行

片库只开放了查询功能。助手能查到一部电影，却无法替用户把它加入片单。它在当前环境中可以选择的所有操作合起来，就叫**动作空间** $\mathcal A$。

以查影片为例，先把请求写成一句话：“片名中有 Batman，地区选美国，只要电影。”程序需要知道该把这三个条件填在哪里。应用程序编程接口（API）规定了服务能接受的请求和参数。沿用基础篇的记号，模型根据当前输入 $c_t$ 提出动作 $a_t$，执行器检查并执行请求，片库返回的记录就是观察 $o_t$。

下表比较同一项影片查询在几种接口中可能涉及的动作。

| 交互方式 | 模型可能写出什么（教学示意） | 接口需要解决什么问题 |
|---|---|---|
| 文本命令，如 ReAct 的领域专用语言（DSL） | `Search[Batman]` | 用约定的关键词和括号切分操作名及参数。只收一个标题的命令难以直接表达“排除剧集”等复合过滤条件 |
| 结构化函数调用（Function Calling） | `search_by_title` 加 `{"title":"batman","country":"us","show_type":"movie"}` | 用 JSON Schema 描述字段名、类型和允许值。但字段语法合法并不保证地区或过滤条件选得对 |
| 可执行代码，如 CodeAct | `[m for m in results if m["type"] == "movie"]` | 解释器可复用前序结果、执行循环与条件筛选，并直接返回运行时报错信息 |
| 带视觉标记的网页动作，如 VisualWebArena | `click [31]` | 将“图中那个链接”这样的视觉指向，准确映射到当前页面的元素编号与坐标位置 |

前三行比较动作的表达与组合方式。最后一行关注如何指定界面中的操作对象。给目标分配编号后，点击动作仍可写成文本命令或结构化函数调用。

### 1.1 工具定义、函数调用与结构化输出

读下面的定义时，先找 `title`、`country` 和 `show_type`。它们分别对应片名、地区和节目类型。如果把最后一项填成 `all`，即使片名和地区都填对了，结果里也可能混入剧集。

在**工具定义**（Tool Definition）中，名称用来路由请求，描述帮助模型分辨适用场景，参数模式（JSON Schema）规定输入结构。以下是为影片任务设计的只读接口，用 [Responses API 的函数格式](https://developers.openai.com/api/docs/guides/function-calling/) 表示。为便于核对过滤条件，这里把 `show_type` 设为必填，第 2.2 节的原始接口允许省略它。

```json
{
  "type": "function",
  "name": "search_by_title",
  "description": "按片名片段和地区查询片库。仅检索电影时选 movie。",
  "strict": true,
  "parameters": {
    "type": "object",
    "properties": {
      "title": {"type": "string"},
      "country": {"type": "string", "enum": ["us", "uk"]},
      "show_type": {"type": "string", "enum": ["movie", "series", "all"]}
    },
    "required": ["title", "country", "show_type"],
    "additionalProperties": false
  }
}
```

模型可以返回一个 `function_call` 项，其中 `name` 指向工具，`arguments` 是 JSON 编码的参数字符串，`call_id` 标识这次调用。**函数调用**提出一项操作请求，是否执行由应用决定。**结构化输出**约束生成内容的格式。在这个例子中，`strict: true` 用它约束参数的结构。应用也可以单独约束最终回复的格式，例如要求按固定字段返回已经核实的电影资料。

以下教学片段用 Python 字典表示一个完整的调用项。`tool` 是将上面的 JSON 解析后得到的字典，`catalog` 是本地只读片库，查询返回可序列化的记录列表。程序先检查调用标识是否可用，再用 `jsonschema` 校验参数。缺少标识时无法配对结果，直接报错。其他预期错误随调用标识一起回填。

```python
import json
from jsonschema import validate, ValidationError

def dispatch(call, tool, catalog):
    call_id = call.get("call_id")
    if call.get("type") != "function_call" or not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("invalid function call")

    def reply(data):
        return {"type": "function_call_output", "call_id": call_id,
                "output": json.dumps(data, ensure_ascii=False)}

    if call.get("name") != tool["name"] or tool["name"] != "search_by_title":
        return reply({"error": "unknown_tool"})
    raw = call.get("arguments")
    if not isinstance(raw, str):
        return reply({"error": "expected_json_string"})
    try:
        args = json.loads(raw)
        validate(instance=args, schema=tool["parameters"])
    except json.JSONDecodeError:
        return reply({"error": "invalid_json"})
    except ValidationError as exc:
        return reply({"error": "invalid_arguments", "path": list(exc.path),
                      "rule": exc.validator})
    if not args["title"].strip():
        return reply({"error": "empty_title"})
    try:
        rows = catalog.search_by_title(**args)
    except TimeoutError:
        return reply({"error": "timeout"})
    return reply({"rows": rows})
```

假设模型为调用 `c7` 提交了 `{"title":"batman","country":"us","show_type":"movie"}`。若查询成功，`output` 是形如 `{"rows":[{"id":"m42","title":"Batman","type":"movie"}]}` 的字符串。模型下一轮可以依据它回答或继续查 `m42`。`{"rows":[]}` 表示查询成功但没有匹配项，`{"error":"timeout"}` 则表示尚未取得结果。

程序把 `function_call_output` 作为下一次请求的输入项。若自行管理历史，还要保留原始请求与模型上轮返回的相关输出项。并发发起两次同名查询时，控制程序应按 `call_id` 配对，请求发出与完成的先后顺序可能不同。

**约束解码。** 仅用文字要求“输出 JSON”，模型仍可能漏掉引号。即使返回合法 JSON，也可能把 `show_type` 填成枚举之外的 `film`。严格的结构约束如何在生成时排除这类结果？

一种实现是把允许的语法编译成自动机。生成每个词元之前，解码器根据已有前缀判断哪些词元仍有合法的后续，将其余词元的 logits 设为 $-\infty$。只要至少还有一个有限的合法分数，经过 softmax 后非法词元的概率就为 0。例如已写出 `"show_type":"m` 后，合法续写必须能完成 `movie`。一个词元可能包含多个字符，判断时要检查整个词元对语法状态的影响。

正则语言可用有限状态机（FSM）处理。若语法允许对象与数组任意层嵌套，可以用上下文无关文法（CFG）描述，并借助带栈的下推自动机（PDA）跟踪未闭合的层级。相关实现见 [Geng 等（EMNLP 2023）](https://arxiv.org/abs/2305.13971)、[Willard 与 Louf（2023）](https://arxiv.org/abs/2307.09702) 及 [XGrammar](https://arxiv.org/abs/2411.15100)。[OpenAI Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/) 还结合了针对性的模型训练。

在允许 `us` 和 `uk` 的模式里，英国区的请求照样能通过校验。要拦住这类错误，可以在任务已有可信结构化约束时，用程序额外核对地区与节目类型。若用户提供的是演员名，现有工具又只支持片名，模型还需要能选择不调用、请求澄清或换工具。严格模式也有支持的 Schema 范围，拒答和生成截断应单独处理。

工具说明本身也占用 [LLM 基础与推理](../../1_NLP_Theory%20(理论)/LLM(大语言模型)/1_LLM_Foundations_and_Inference.md)中讨论的上下文窗口。比如每份工具定义按平均 200 个词元估算，50 份定义就要占去约 10,000 个词元。在送给模型之前，程序可以先按权限和当前页面状态排除不可用的工具，再按任务检索相关文档。第 2 节将讨论这一步漏掉正确工具时会发生什么。

### 1.2 工具接入与代码动作

模型有时会写出一个看似合理、实际并不存在的函数名。[Gorilla](https://arxiv.org/abs/2305.15334) 结合监督微调和接口文档检索来减少这类 API 幻觉，并在 APIBench 上评估调用准确性。[Berkeley Function Calling Leaderboard（BFCL）](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) 除了测试多函数选择和并行调用，还设置了无关函数检测（Irrelevance Detection），考查没有合适工具时模型能否放弃调用。

工具由不同服务提供时，应用可按[模型上下文协议（MCP）](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)接入。客户端通过 `tools/list` 发现可用工具及参数定义，通过 `tools/call` 发起调用并接收结果。协议统一了通信方式，工具的权限、选择与执行时机仍由应用和模型的决策流程控制。

如果每次调用只能查询一部电影，逐条让模型读取结果、决定下一次调用，会产生多轮往返。除了给服务增加批量接口，也可以把循环交给解释器。[CodeAct](https://arxiv.org/abs/2402.01030) 用可执行的 Python 代码表示动作。例如整理多部电影的海报时，一次回复就可以给出一段循环，逐条读取已有结果，只为包含海报地址的影片生成缩略图。若代码抛出 `KeyError`，解释器返回的错误信息可帮助模型检查字段名并修正代码。

代码动作还可能读写文件、发起网络请求，需要在执行前限制权限与资源。以 [OpenHands](https://arxiv.org/abs/2407.16741) 为例，CodeActAgent 可以在沙箱中使用命令行与 IPython 解释器。

### 1.3 视觉接地和 Set-of-Mark

网页没有相应的查询 API 时，智能体也可以直接操作界面。例如用户给出一张寿司拼盘照片，要求进入对应帖子的评论区。网页的文档对象模型（DOM）记录了元素的层级，无障碍树（AXTree）提供链接和按钮的角色与名称。若同时有多处“评论”链接，而缩略图又缺少具体的替代文本，单看文字很难定位正确的帖子。

[LLaVA（NeurIPS 2023）](https://arxiv.org/abs/2304.08485) 提供了一种把图像送入语言模型的方式。假设视觉编码器为一张图像输出 $N$ 个图块特征，每个特征有 $d_v$ 维。投影器把这组 $N\times d_v$ 特征映射为 $N\times d$ 的视觉嵌入，$d$ 是语言模型的隐藏维度。若文本有 $L$ 个词元，忽略额外边界标记，拼接后共有 $L+N$ 个位置参与自注意力。这是理解视觉语言模型（VLM）的一种结构示例，下面的网页实验不要求模型采用这一具体架构。

识别图像内容之后，系统还得把目标与具体的点击位置对应起来。若动作接口要求模型以文本输出像素或归一化坐标，分辨率、视口或页面布局的变化都可能造成误点。

把自然语言或参考图指向的对象与画面中的区域对应起来，称为**视觉接地**（Visual Grounding）。[Set-of-Mark（SoM）](https://arxiv.org/abs/2310.11441) 在候选对象上叠加标记，让模型通过选择编号指明目标。下图右上角是用户给出的参考照片。中间截图既给寿司缩略图编号，也给旁边的评论链接编号。

![VisualWebArena 给网页元素编号，智能体对照寿司参考图选择评论链接 31](../../../../99_Assets%20(资源文件)/images/VisualWebArena_Figure2.png)

*图源为 Koh 等，[VisualWebArena](https://arxiv.org/abs/2401.13649)，[ACL 2024 图 2，第 884 页](https://aclanthology.org/2024.acl-long.50/)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅从论文页面截取原图。左侧是原网页，中间的彩框和文字列表共用编号，右侧是模型收到的任务和输出。*

[放大查看图 2](../../../../99_Assets%20(资源文件)/images/VisualWebArena_Figure2.png) 时看中间截图的最下一行。寿司拼盘缩略图的标记为 **29**，右侧 `183 comments` 的链接标记为 **31**。目标是进入评论区，因此应输出 `click [31]`。

以 VisualWebArena 的 `image_som` 模式为例，编号从产生到执行经历以下步骤。

1. **为候选元素编号并建立映射。** [观察处理器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1121-L1135)在当前页面截图上框出可交互元素，生成编号与文本列表，并在程序内部保存“编号 → 页面元素坐标”的映射表。
2. **构造图文输入。** [提示构造器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322)把任务描述、当前网址、编号文字列表、上一步动作连同[带框截图与参考图](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L371-L398)一并送入多模态模型。
3. **根据编号执行点击。** [浏览器执行程序](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/actions.py#L1300-L1306)按编号[查出元素中心坐标](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1204-L1215)，除以视口宽高得到相对坐标，再触发点击。点击完成后，还需借助新网址或帖子标识核实是否确实进入了目标评论区。一旦页面发生滚动或刷新，编号 31 可能已对应别的控件，必须依据新一轮观察重新定位。

### 1.4 工具反馈与错误恢复

一次操作失败后，模型要根据观察判断哪些状态已经改变，哪些步骤需要重做。[SWE-agent（NeurIPS 2024）](https://arxiv.org/abs/2405.15793) 把专门面向语言模型设计的命令集合、观察格式与反馈机制统称为**智能体与计算机的交互接口**（Agent-Computer Interface，ACI）。

假设要修复第 700 行附近的代码。读取整个文件可能占满上下文，只展示开头 100 行又会漏掉目标。执行器可以先返回命中行号和文件路径，模型再选择要读的范围。

SWE-agent 的文件查看器一次最多展示 100 行，附有行号，`goto` 和搜索命令可以改变可见范围。编辑引入指定的静态检查错误时，程序拒绝这次修改，返回错误和修改前后的代码片段。模型既能看到失败原因，也知道磁盘上的文件仍是原版本。静态检查通过后仍需测试行为是否符合要求。

## 2. 工具选择与调用策略的学习

当工具库只有几个函数时，模型可以直接比较所有定义。工具库扩大后，系统通常先检索一组候选，再由模型决定是否调用、调用哪一个以及怎样填写参数。不同环节需要的监督信号各不相同。

### 2.1 Toolformer 的候选调用筛选

已有信息足以确认美国区片库中存在一部满足要求的电影时，重复查询只会增加开销。若已有结果仅覆盖英国区，美国区的情况仍需查证。要让模型学会这种取舍，需要区分有帮助的调用和多余的调用。

[Toolformer 第 2 节](https://arxiv.org/abs/2302.04761) 用工具返回值对文本预测的帮助构造自监督信号。模型根据少量示例，在原文 $x_1,\ldots,x_n$ 的候选位置 $i$ 提出调用。程序执行调用，得到真实结果。筛选时固定原文，改变附加的前缀 $z$，比较从第 $i$ 个词元开始的加权交叉熵

$$
L_i(z)=-\sum_{j=i}^n w_{j-i}\log p_M(x_j\mid z,x_{1:j-1}).
$$

$p_M$ 是筛选所用语言模型的条件概率，$w_{j-i}$ 是目标词元距离候选位置 $i$ 所对应的权重。三次计算预测的是同一段原文。按论文脚注 3，筛选时将 $z$ 放在整段原文之前，以免尚未学过调用格式的模型因为行文被打断而增加预测损失。下表使用教学数值。

| 筛选前缀 $z$ | 加权损失 |
|---|---:|
| 空前缀 | 3.0 |
| 只提供调用，不给结果 | 2.6 |
| 提供调用及结果，损失记为 $L_i^+$ | 1.4 |

即使不给工具结果，调用文本也可能已经包含有用提示。为了衡量结果带来的额外收益，Toolformer 取前两种对照中较小的损失作为基准 $L_i^-$。当 $L_i^--L_i^+\geq\tau_f$ 时，调用通过筛选。上例中改善量为 $\min(3.0,2.6)-1.4=1.2$，超过示例阈值 $\tau_f=1$。如果第三行损失变成 2.2，改善量就只有 0.4，这条调用会被过滤掉。

构造微调语料时，程序才把保留的调用和结果插入原文中 $x_i$ 之前的位置，再用语言建模目标训练。这个信号反映工具对续写的帮助，没有直接衡量外部服务的费用和副作用。

### 2.2 ToolLLM 的接口检索与调用示范

[ToolLLM](https://arxiv.org/abs/2307.16789) 处理的是另一个问题。面对上万个真实接口，模型每次只能读到部分文档。如果正确的接口没有进入候选集，模型即使学会了调用格式也很难完成任务。作者从 RapidAPI 收集 16,464 个接口，利用 ChatGPT 根据接口文档构造指令、标注相关 API，并在真实反馈下生成示范轨迹，形成 ToolBench 数据集。论文第 2.3 节报告保留了 126,486 对指令与解题路径。

| 模型 | 从什么示范中学习 | 收到影片问题后做什么 |
|---|---|---|
| API 检索器 | [训练时](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/retrieval/train.py#L66-L100)把用户指令与相关接口文档配对，以同批次内其他文档作为负对照 | 分别把指令和文档编码为向量，按[余弦相似度](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/retriever.py#L30-L56)排序，[核对本地文档](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L138-L155)后选出少量候选（题目已指定接口时可跳过） |
| ToolLLaMA 调用模型 | 监督微调，给定入选文档与交互历史 $h_{t-1}$，预测示范者的下一步回复 | 阅读候选接口说明与已有上下文，填写函数名和参数，根据返回值决定继续调用或直接作答 |

在 [ToolLLM v2 图 3](https://arxiv.org/pdf/2307.16789v2#page=4) 的示例中，`Search By Title` 要求提供片名和地区，可选参数 `show_type` 默认为 `all`。下面沿用图中的片名和字段，简化函数名与返回结果，演示一次完整交互（教学示意）。

```text
用户      在美国区找一部片名含 Batman 的电影，排除剧集。
模型      Action: search_by_title
          Action Input: {"title":"batman","country":"us","show_type":"movie"}
执行器    按函数名找到服务，发送参数，取回结果。
观察      [{"title":"Batman","type":"movie"}]
模型      美国区查询返回的电影中有《Batman》。
```

[调用模型](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/tool_llama_model.py#L87-L124)只负责产出请求文本，[执行器](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L330-L358)向外部服务发送请求并取回观察。若正确的接口已入库且可用，返回的候选却只有按演员检索的接口，先检查检索器召回和筛选步骤。若模型已读到正确文档，却漏填 `show_type` 导致结果混入剧集，再检查调用参数。这里的原始接口将 `show_type` 设成可选，即使语法完全通过检查，也可能漏掉用户的约束。

沿用 ToolBench 的单轮监督格式，可把这段示意交互拆成两条样本。第一条给出问题和工具说明，监督模型写出 `Action` 与 `Action Input`。第二条则把调用和返回的观察也放进输入，监督模型调用 `Finish`，以 `return_type="give_answer"` 和 `final_answer` 提交最终答复。如果误把未来的观察放进第一条输入，模型训练时就能利用查询结果反推参数，真正发起请求时却没有这条线索。

[[2_LLM_Agent_Foundations#5.1 监督微调与观察词元的损失掩码|基础原理第 5.1 节]]讨论了观察词元的损失掩码。这里每条样本只监督末轮助手回复，另一种实现是把两次决策按原顺序放在一条样本内，同时监督两处助手输出。两者都能保留因果顺序，计算量与损失权重可能不同。

> [!note]- 源码里的“单轮”监督与版本差异
> [Tree.py](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Tree/Tree.py#L137-L169) 沿路径回溯，在 `Action Input` 节点去掉末尾工具回复，保留助手消息。[预处理](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L17-L108)整理函数名与参数，[单轮模板](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/tool_conversation.py#L276-L287)和[训练脚本](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/train/train.py#L110-L166)让每条有效样本只对最后的助手回复计算[交叉熵](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)。此前观察保留在可读输入中，标签被忽略。分词长度核对失败时，脚本还可能忽略整条样本。
>
> 论文第 3.2 节微调的是 LLaMA-2 7B。[README](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L150) 列出了不同版本的权重，其中的[训练命令](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L209-L215)仍指向较早的 `huggyllama/llama-7b`。

### 2.3 在线接口变化与评测复现

接口下线、字段变更、限流和鉴权故障都可能影响 ToolBench 的复测成绩。[StableToolBench](https://arxiv.org/abs/2403.07714) 优先复用缓存中的响应，未命中时尝试调用真实接口。若仍得不到响应，就让语言模型依据接口文档和可用示例模拟返回值。这样便于重复测试，但模拟结果可能与真实后端状态不符。比较成绩时应记录响应来自缓存、真实服务还是模拟器。

## 3. 任务规划、分支搜索与执行回退

### 3.1 子目标之间的依赖与重规划

在影片查询的基础上，用户还要求提供海报和美国区详情链接。**任务分解**列出可以分别核验的子目标，**规划**安排依赖关系和备选路径，**执行**则根据实际观察更新进度。假设片库还提供详情和图片查询接口。

| 子目标 | 启动条件与动作 | 哪条观察才允许继续 |
|---|---|---|
| 确认影片 | 按片名、地区和类型搜索 | 返回满足条件的影片 ID，例如 `m42`。有多项时本题只需任选一部 |
| 取得详情链接 | 用 `m42` 读取美国区详情 | 响应中的 ID 和地区一致，且含有可用链接 |
| 取得海报 | 先读详情中的海报字段，若缺失则按 `m42` 查图片库 | 图片元数据指向同一影片，类型为海报 |
| 交付 | 汇总同一影片的两份结果 | 核对地区、类型、链接、海报归属以及尚未满足的约束 |

这个任务需要读取详情页。先查详情就有可能同时得到海报，省去一次请求。若两项查询互相独立，且延迟比请求数更重要，也可以在确认 ID 后并行发起。若图片库明确表示 `m42` 没有海报，可以重选影片。原来的详情链接仍然属于 `m42`，不能与另一部影片的海报拼成一份结果。

计划可以只规定下一步，收到新观察后重新规划。若值得保留多种备选方案，则可把一份交互历史看成树中的节点，把可选动作看成分支，用搜索控制先尝试哪条路径、保留哪些中间结果以及何时回退。

### 3.2 DFSDT 的分支展开与回退

ToolLLM 的 DFSDT（Depth-First Search-based Decision Tree）用深度优先搜索沿一条路径逐步尝试，遇到失败时返回分岔点。以寻找海报为例，用 $h$ 表示分岔前的交互历史。

```text
h 已确认影片 m42，还缺海报（教学示意）
├─ A 按 ID 查详情 → 没有海报，模型选择放弃这条路径
└─ B 按 ID 查图片 → 取得海报地址，模型提交答复
```

若把 B 直接接在 A 后面，模型仍需读入 A 路径的所有尝试。若从头开始，又要重复查片名。树搜索可以复用确认影片时的历史 $h$，再附上先前尝试过的调用、参数和结果，提示模型换一种查法。

以[公开示例](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L280-L294)中的 `DFS_woFilter_w2` 为例，它在[每个节点最多展开两个分支](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L464-L478)，省去了先批量生成再投票排序的环节。探索某个分支时，程序先[复制本地状态再执行动作](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L255-L275)，并把结果[写回当前分支记录](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L286-L319)。

假如走完 A 后模型通过 `Finish` 提交 `give_up_and_restart`，[执行器返回状态码 4](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L318-L329)。在这条简化路径上，程序[从放弃节点按 DFS 递归层级回退两层](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L120-L146)。只要分岔节点 $h$ 还有剩余尝试额度，就会[列出此前已试过的调用](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L148-L181)，提示模型尝试不同的动作，例如分支 B。如果放弃发生得更晚或分支额度已经耗尽，程序可能在其他位置切换路径。

回退恢复的是程序保存的对话历史和本地状态。已经计费的 API 请求、发出的邮件和提交的订单都会保留。需要比较多条操作路径时，可先在只读接口或沙箱里验证方案，再向真实服务提交有副作用的操作。

### 3.3 工具提交、轨迹导出与任务判分

模型提交了 `Finish`，只说明它选择结束这条路径。能否作为训练样本导出、能否在评测中得分，需要分别检查。

| 环节 | 实际检查了什么 |
|---|---|
| 执行器收到 `Finish` | 只要 `return_type` 为 `give_answer` 且带有 `final_answer` 字段，就可置 `success=1` 并返回状态码 3。即便最终答成了剧集，也能通过这一层格式检查 |
| [DFS.to_json](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L65-L92) 导出记录 | 若存在未剪枝的提交路径，优先导出它。否则若存在主动放弃的路径，可随机选一条，同样写入 `valid_data=True`。[预处理入口](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L41-L49)只按 `valid_data` 初筛，因此阅读数据时仍需核查 `finish_type` 才能区分 `give_answer` 与 `give_up` |
| ToolEval 判定通过 | 由 ChatGPT 结合指令与完整轨迹按规则评判。论文附录 A.5 允许不可解任务主动放弃。即便任务本身可解，在充分尝试所有候选接口仍未获得有效信息时，合理放弃也可能被判通过 |

论文称只保留通过的路径。仅凭导出脚本，无法推算公开数据中放弃样本的占比。

论文表 3 使用同一个 ChatGPT 在单工具（I1）、同类多工具（I2）和同集合多工具（I3）三类指令上评测，三类平均通过率分别为单次 ReAct 35.3%、ReAct@N 44.5%、DFSDT 63.8%。其中 ReAct@N 反复从头重试直到总成本与 DFSDT 大致相当，只要有一次成功就算通过。在这组任务与判分条件下，DFSDT 的平均通过率更高。实验没有单独测量“复用前序历史”与“显式提示已试失败动作”各自贡献了多少增益。

## 4. 推理路径搜索与答案验证

当分支只改变纸面上的中间算式时，回退就更简单了。控制程序可以直接从上一步的剩余数字重新计算，无须恢复任何远程服务的状态。

### 4.1 思维树的候选生成与分层筛选

[Tree of Thoughts（ToT，思维树）](https://arxiv.org/abs/2305.10601) 把一段可以独立评估的中间推理定义为一个“想法”（thought）。在经典的 24 点游戏里，每一步就是从当前剩余数字中取出两个做四则运算，再把结果放回，要求原题给出的四个数恰好各用一次。下面依据论文图 2 与第 4.1 节重排两条候选路径，`left` 表示当前还剩的数字。

```text
4 9 10 13
├─ A  4 + 9 = 13   (left: 10 13 13)
└─ B  13 - 9 = 4   (left: 4 4 10)
      └─ 10 - 4 = 6   (left: 4 6)
         └─ 4 * 6 = 24   (left: 24)
```

沿路径 B 推进时，先由 $13 - 9$ 算出一个新的 4，再用 10 减去原本的 4 得到 6，最后凑出 $(13-9)\times(10-4)=24$。单看中间状态 `4 4 10` 已经足够继续往下做算术，但要在最后还原出完整算式，系统还必须沿着路径记住这两个 4 分别从何而来。

在[作者配置](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L46-L54)中，24 点采用按层扩展、保留高分候选的束搜索（Beam Search）。[每轮搜索](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L49-L88)让当前保留的路径各推进一步，再将整层候选统一打分、最多留下前 $b$ 条。

模型先按[提议提示](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/prompts/game24.py#L52-L64)提出若干运算，[程序按行切分](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L34-L37)为候选节点，再由模型依据[估值提示](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/prompts/game24.py#L66-L105)判断剩余数字凑出 24 的可能性。

遇到未缓存的估值提示时，示例配置从模型采样三份判断。[实现代码](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L92)将 `sure`、`likely`、`impossible` 分别映射为 20、1、0.001 分并求和（论文第 4.1 节把中间档记作 `maybe`，源码中实际使用的是 `likely`）。由于 `sure` 的权重远高于 `likely`，一次乐观误判就可能左右排序结果。下面是假设的两组判断。

| 候选 | 三次判断（教学示意） | 总分 |
|---|---|---:|
| A，剩 `10 13 13` | `sure`、`impossible`、`impossible` | $20+0.001+0.001=20.002$ |
| B，剩 `4 4 10` | `likely`、`likely`、`likely` | $1+1+1=3$ |

假设这一层只有这两个候选。宽度 $b=1$ 时，程序只保留分数更高的 A。穷举 `10 13 13` 余下两步的合法四则运算无法凑出 24，而有解的 B 已被淘汰。若取 $b=5$，两条路径都能进入下一层。启发式分数只给出尝试顺序，增加搜索宽度能让部分被低估的分支保留更久，代价是要生成和评估更多候选。

[估值缓存](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L6-L26)会复用相同提示的打分，并在同一层遇到完全相同的路径文本时把重复项置零。不过 `4+9` 与 `9+4` 的表面文字不同，即便剩余数字完全一致、可以复用估值，仍可能在宽度 $b$ 中各占一个名额。[Graph of Thoughts（思维图）](https://arxiv.org/abs/2308.09687) 进一步放宽了树结构限制，允许把多条思路汇合到同一个后继节点。具体任务中哪些状态可以等价合并，则取决于后续推理是否还依赖路径细节。

### 4.2 候选排序、最终验算与成功率

24 点的[公开任务流程](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L27-L36)共分四轮。前三轮逐次做二元运算，如果第三轮报告剩余数字为 24，第四轮还要[让模型把分步运算还原为完整算式](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L65-L73)。

搜索过程中，[模型对候选答案的估值](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L83)只负责排序，最终是否算解出，交由确定性验算函数 [test_output](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L44-L55) 裁定。该函数截取末行等号左侧的表达式，用正则表达式提取数字串，检查排序后是否与原题的四个数字一致，再用符号计算库 SymPy 验算结果是否等于 24。右侧写出的结果和中间步骤均不参与这项判断。因此，只交 `4 * 6 = 24` 会因缺少原数而判错。反过来，即使中间某步写错，只要末行完整算式合法且等于 24 也能通过。

论文第 4.1 节、表 2 比较了 GPT-4 在 100 道较难的 24 点题目上的表现。前三行都使用思维链样本，区别在于最后如何选解和计分。

| 方法 | 怎样统计成功 | 成功率 |
|---|---|---:|
| 思维链（CoT） | 每次独立写完步骤和答案，按单条输出取平均 | 4.0% |
| CoT 自一致性（CoT-SC，$k=100$） | 100 份答案按多数投票选出一份，再看对错 | 9.0% |
| CoT（best of 100） | 外部验算器逐份检查，只要有一份通过就算解出（oracle 口径） | 49% |
| ToT，$b=1$ | 每层比较多个候选，保留一条，最终通过验算 | 45% |
| ToT，$b=5$ | 每层最多保留五条，最终至少一条通过验算 | 74% |

同样是 100 次采样，9% 衡量投票选出的答案能否通过，49% 衡量候选中是否存在正确答案。少数正确解可能被重复出现的错误解压过。若想把候选中的正确解交给用户，还要有办法把它找出来。

[运行入口](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/run.py#L24-L39)区分了“候选平均得分”与“至少一个候选通过的题目比例”。某题保留五条候选、仅一条正确时，前者记 $1/5$，后者记 1。

论文附录 B.3 表 7 按当时 API 价格估算，CoT 采样 100 次每题约 0.47 美元，宽度 5 的 ToT 每题约 0.74 美元。[仓库说明](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L81-L84)注明，公开日志对应的是论文发表后的另一次运行，宽度 5 的得分为 **69%**，略低于论文表 2 报告的 74%。

### 4.3 推理期计算与评估器

CoT-SC、DFSDT 与 ToT 都增加了解题阶段的计算量。这类方法常称为**推理期计算扩展**（Test-Time Compute Scaling）。[Snell 等（ICLR 2025）](https://arxiv.org/abs/2408.03314) 在数学推理实验中发现，较小模型已经具备一定解题能力、推理需求相对预训练规模较低时，按难度分配推理期算力可能比单纯扩大模型规模更有效。下表比较额外计算用在何处。

| 路线 | 核心做法 | 典型代表 | 优势与局限 |
|---|---|---|---|
| 并行采样与筛选 | 独立采样多条完整思路，再按票数或评估分数选择答案 | CoT-SC、Best-of-N | 候选可以并行生成，但不能共享中间推理成果。单次命中率很低时，增加采样也可能找不到解 |
| 显式树 / 图搜索 | 由外部控制程序维护中间状态节点，结合估值、剪枝与回溯探索多条路径 | ToT、DFSDT、Graph of Thoughts、[LATS（ICML 2024）](https://arxiv.org/abs/2310.04406)（结合蒙特卡洛树搜索与环境反馈） | 可以集中探索有希望的分支。需要维护和恢复状态，错误的中间估值可能提前淘汰可行路径 |
| 延长单次推理 | 通过后训练提高模型在单次回答中展开长推理的能力（可验证奖励示例见[LLM 训练与对齐](../../1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md)），呈现分解、检验与自我回溯行为 | [OpenAI o1](https://openai.com/index/learning-to-reason-with-llms/)、[DeepSeek-R1](https://arxiv.org/abs/2501.12948) | 无需外部程序显式维护搜索树。生成长度和延迟可能增加，自我检查也会出错 |

推理模型可能在一段回复中改正前面的算式，或重新尝试另一种解法。仅凭这类输出，无法推断模型内部运行了固定的树搜索算法。

对需要筛选候选的方法，评估器能读到哪些信息、在何时提供分数，决定了它能否帮助搜索中途剪枝。

| 筛选机制 | 评估粒度与来源 | 在搜索 / 重排中的角色与局限 |
|---|---|---|
| 结果奖励模型（Outcome Reward Model，ORM） | 依据完整轨迹或最终答案训练，给出总体分数 | 可用于最终重排。仅有结果对错的监督时，较难定位最早出错的一步 |
| 过程奖励模型（Process Reward Model，PRM） | 对推理链的每一步中间状态给出细粒度评分（见 [Lightman 等，ICLR 2024](https://arxiv.org/abs/2305.20050) 对 ORM 与 PRM 的系统对比） | 可给中间步骤排序，也可汇总后评估完整解答。步骤正确性与从该节点出发的成功概率含义不同，作为搜索估值前应验证二者关系 |
| 确定性外部验证器（Deterministic Verifier） | 由程序执行客观检验，如 24 点的 SymPy 校验、代码单测、编译检查或数据库断言 | 可逐条筛查候选并提供奖励信号，可靠性取决于检查规则的覆盖度。例如上述 24 点实现核对了数字和结果，却没有限制只能使用四则运算。代码单测也受限于测试覆盖度，而开放式任务往往不存在此类验证器 |

外部验算器能够过滤掉部分错误答案。失败轨迹还可用于下一次重试，[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)讨论如何从中提取有用的建议、检验建议是否有效。

## 5. 原文与实现

- **动作接口、约束解码与协议**　约束解码与结构化输出参见 [Geng 等（EMNLP 2023）](https://arxiv.org/abs/2305.13971)、[Willard 与 Louf（2023）](https://arxiv.org/abs/2307.09702)、[XGrammar](https://arxiv.org/abs/2411.15100) 与 [OpenAI Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/)。工具调用、代码动作、ACI 与 MCP 见第 1 节各原论文及协议链接。
- **多模态输入与视觉接地**　通用多模态视觉 token 架构可参考 [LLaVA（NeurIPS 2023）](https://arxiv.org/abs/2304.08485)。Set-of-Mark 与网页视觉接地见 [VisualWebArena](https://arxiv.org/abs/2401.13649) 及其[官方实现](https://github.com/web-arena-x/visualwebarena)，可对照图 2 跟踪元素编号如何变成一次点击。
- **工具检索与树搜索**　Qin 等，[ToolLLM（ICLR 2024 Spotlight）](https://iclr.cc/virtual/2024/poster/18267) 可从[会议论文集](https://proceedings.iclr.cc/paper_files/paper/2024/hash/28e50ee5b72e90b50e7196fde8ea260e-Abstract-Conference.html)或 [OpenReview](https://openreview.net/forum?id=dHng2O0Jjr) 查阅。本文的图号、表 3 和附录判分规则按 [arXiv v2](https://arxiv.org/pdf/2307.16789v2) 标注，训练样本和分支处理参见 [OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench/tree/d56fdd89faf8c91fa135090b212bb9057ee5cfc2)。
- **思维树与推理期扩展**　Yao 等，[Tree of Thoughts（NeurIPS 2023）](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html) 的表 2、表 7 分别给出成功率和费用，估值规则与验算逻辑见 [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm/tree/8050e67d0e3a0fddc424d7fa5801538722a4c4cc)。MCTS 代理搜索见 [LATS（ICML 2024）](https://arxiv.org/abs/2310.04406)，ORM 与 PRM 对比见 [Lightman 等（ICLR 2024）](https://arxiv.org/abs/2305.20050)，推理期算力分配分析见 [Snell 等（ICLR 2025）](https://arxiv.org/abs/2408.03314)。
