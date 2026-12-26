---
type: concept-note
tags: [machine-learning, reinforcement-learning, policy-gradient, ppo]
status: in-progress
aliases: [强化学习, 强化学习基础]
---

# 强化学习：从多步决策到策略优化

一道百科问答题中，模型连续搜索三次，最后提交答案。前三次搜索的即时奖励都是 0，答对才得 1 分。第二次搜索只返回了一串候选标题，模型据此改写查询，第三次才找到正确条目。训练时，怎样评价第二次搜索的作用？

在[监督学习](supervised_learning_concepts(监督学习概念).md)中，可以请人示范每一步该执行的动作。强化学习（Reinforcement Learning，RL）则允许系统自己尝试一系列动作，根据环境给出的奖励调整策略。每次搜索都会改变下一步能看到的信息，也会影响最终答对的机会。评价一个动作时，需要把它对后续收益的影响也算进去。

## 1. 马尔可夫决策过程与部分可观测性

### 1.1 状态、动作与策略

看到几个同名条目时，可以点开软件页，也可以留在原来的页面里查找。假如让模型在同样的情况下反复选择，它有时点开软件页，有时留在原页。**给每种做法分配多大概率**，就是这里说的策略。

先考虑完全可观测的环境。第 $t$ 步开始时，智能体知道当前状态 $s_{t-1}$。策略（policy）$\pi_\theta$ 根据状态给可选动作分配概率，$\theta$ 是可训练参数。从分布中采样动作 $a_t$ 并执行，环境转移到 $s_t$，同时给出即时奖励 $r_t$。

$$
a_t\sim\pi_\theta(\cdot\mid s_{t-1}),\qquad
(s_t,r_t)\sim P(\cdot\mid s_{t-1},a_t).
$$

这里用联合分布 $P$ 描述下一状态和奖励。给定当前状态和动作后，更早的经历不再为这次转移和奖励提供额外信息，这就是**马尔可夫性**。指定状态空间、动作空间、初始状态分布和上述环境规律，就得到了一个[马尔可夫决策过程（Markov Decision Process，MDP）](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)。如果任务限定搜索次数，剩余次数也应当纳入状态，以便判断还能采取哪些动作。

以百科查询为例，环境可能保存当前页的正文、上次查找的关键词和下一条匹配结果的位置。同样是执行 `Lookup[keyboard]`，在不同页面上可能返回不同的句子。即使页面相同，连续查找两次也可能读到不同的结果。只记录“上一个动作是搜索”，就丢失了影响下一次反馈的信息。

### 1.2 观察与历史

策略实际能读到的往往只有几句摘要或一串候选标题，记作观察（observation）$o_t$。在[部分可观测马尔可夫决策过程（POMDP）](https://web.stanford.edu/group/sisl/public/dmu.pdf#page=160)中，环境状态仍满足马尔可夫性，但同一条观察可能对应多个状态。一种常见的建模方式是先采样 $(s_t,r_t)$，再按 $O(o_t\mid s_t,a_t)$ 生成观察。

例如，搜索同名条目得到一串候选标题时，环境可能仍保留之前打开的页面。要判断这时能在哪一页内查找，策略还需要参考先前的操作。设初始观察 $o_0$ 包含任务说明，每步奖励都对智能体可见。第 $t$ 步行动前的历史（history）为

$$
h_{t-1}=(o_0,a_1,r_1,o_1,\ldots,a_{t-1},r_{t-1},o_{t-1}).
$$

下文用 $x_t$ 表示**第 $t$ 步行动前的信息**。完全可观测时取 $x_t=s_{t-1}$，部分可观测时可以取 $x_t=h_{t-1}$，两种策略都写成 $\pi_\theta(a_t\mid x_t)$。如果已知初始分布和环境规律，还可以根据历史推断当前状态，维护一个后验分布 $\mu_{t-1}(s)=\Pr(s_{t-1}=s\mid h_{t-1})$，称为信念状态（belief state）。

历史保留了每一步的交互细节，信念状态只保留当前各个可能状态的概率。在标准 POMDP 中，这个分布足以预测给定动作后的环境反馈。工程中常将历史压缩成一段上下文。如果摘要只留下候选标题，漏掉了之前打开的页面，策略就无法区分原本需要不同处理的情形。后面依赖马尔可夫性的价值递推，在这种表示上通常只能近似成立。

从初始状态到任务终止的一次完整交互称为一个回合（episode）。按时间记录状态或观察、动作和奖励，就得到一条轨迹（trajectory）$\tau$。实际日志未必含有隐藏状态。训练时需要能还原决策前的输入、所选动作、奖励和结束原因。

## 2. 回报、价值函数与优势函数

回到开头的四步问答。第二次搜索没有直接得分，但从这一步往后，模型还查到了正确的条目，最后答对拿了 1 分。若不打折扣，这一步的**即时奖励是 0，回报却是 1**。

设回合在第 $T$ 步结束。从第 $t$ 步起，把当下和未来的奖励按时间折扣后求和，得到**回报**（return）

$$
G_t=\sum_{j=t}^{T}\gamma^{j-t}r_j
=r_t+\gamma G_{t+1},\qquad G_{T+1}=0.
$$

折扣因子 $0\le\gamma\le1$ 决定未来奖励的权重。对于 $[0,0,0,1]$ 这列奖励，$\gamma=1$ 时四步的回报都是 1。若 $\gamma=0.9$，回报依次为 $[0.729,0.81,0.9,1]$。此时即使最终得分相同，晚一步答对也会使起点回报打折。以下考虑有限回合，允许取 $\gamma=1$。

假设每次都从同一张候选列表开始，答对得 1 分，答错得 0 分，暂不考虑折扣。用一组假设的数字比较两种做法。

- **照平常的方式选**，平均每 100 次答对 65 次。
- **这一步指定搜索软件条目**，之后仍照平常的方式做，平均每 100 次答对 80 次。

每 100 次多答对 15 次，平均每次就多得 0.15 分。这 0.15 分就是在这里选择“搜索软件条目”的**优势**。

把例子写成通用形式。$x$ 表示行动前掌握的信息，$a$ 表示指定的动作，$\pi$ 表示平常采用的策略。下式中的 $\mathbb E$ 表示在给定条件下取平均。三行分别是状态价值、动作价值和优势。

$$
\begin{aligned}
V^\pi(x)&=\mathbb E_\pi[G_t\mid x_t=x],\\
Q^\pi(x,a)&=\mathbb E_\pi[G_t\mid x_t=x,a_t=a],\\
A^\pi(x,a)&=Q^\pi(x,a)-V^\pi(x).
\end{aligned}
$$

$V^\pi$ 描述照常行动的平均回报。$Q^\pi$ 只指定当前这一步，之后继续按 $\pi$ 行动。两者相减得到优势（advantage），定义可对照 [Murphy《Reinforcement Learning: An Overview》第 2.1 节](https://arxiv.org/abs/2412.05265v5)。

上例中的 0.65 是怎样算出来的？假设平常有 75% 的机会搜索软件条目，25% 的机会在旧页查找，后者只有 20% 的机会答对。把两种情况合起来，平均分就是 $0.75\times0.8+0.25\times0.2=0.65$。继续搜索的优势为 $0.8-0.65=+0.15$，查旧页的优势为 $0.2-0.65=-0.45$。按照原来的选择概率加权，正负优势恰好抵消。

$$
V^\pi(x)=\sum_a\pi(a\mid x)Q^\pi(x,a),\qquad
\sum_a\pi(a\mid x)A^\pi(x,a)=0.
$$

查旧页的平均表现较差，偶尔也能答对。这时 $G_t-V^\pi=1-0.65=0.35$，是正数，但查旧页的真实优势仍是 $-0.45$。用单条轨迹估计优势时，后续决策带来的随机性也会反映在这个数值里。

把 $G_t=r_t+\gamma G_{t+1}$ 代入 $Q^\pi$ 的定义。给定下一步的充分信息 $x_{t+1}$ 后，此后按策略行动的期望回报就是 $V^\pi(x_{t+1})$。于是得到贝尔曼期望方程的一种写法，终止后的价值约定为 0。

$$
Q^\pi(x,a)=\mathbb E_\pi
\left[r_t+\gamma V^\pi(x_{t+1})\mid x_t=x,a_t=a\right].
$$

这条等式给出了两种估值途径。可以等任务结束后计算实际回报，也可以只观察一步奖励，再用价值函数估计剩余回报。前一种方法直接给出了训练策略所需的样本，后一种方法将在第 4 节用于估计优势。

## 3. 策略梯度与 REINFORCE

### 3.1 轨迹概率与对数导数

以回合起点的期望回报 $J(\theta)=\mathbb E_{\tau\sim p_\theta}[G_1]$ 为优化目标，其中 $p_\theta$ 是采用策略 $\pi_\theta$ 时的轨迹分布。答对得 1 分、答错得 0 分的判分规则没有提供对模型参数的导数。但改变参数会改变各种轨迹出现的概率，从而改变期望回报。

为便于直接对求和式求导，假设状态、观察、动作和奖励都只有有限种取值，回合步数有上限。策略可微，且在给定输入下，有非零概率的动作集合不随参数变化。推导时把完整环境状态也记入 $\tau$。令 $p_0$ 为初始状态和观察的联合分布，$E$ 为下一状态、观察与奖励的联合分布。假设二者都不直接依赖 $\theta$，则

$$
p_\theta(\tau)=p_0(s_0,o_0)
\prod_{t=1}^T
\pi_\theta(a_t\mid x_t)
E(s_t,o_t,r_t\mid s_{t-1},a_t).
$$

固定一条轨迹后，它的回报 $G_1$ 也就确定了。对概率非零的轨迹，利用 $\nabla_\theta p=p\nabla_\theta\log p$，就能把对概率的求导改写成在原分布下求期望。对上式取对数，乘积变成求和，初始分布和环境项对 $\theta$ 的导数都为零。

$$
\begin{aligned}
\nabla_\theta J
&=\sum_\tau G_1\nabla_\theta p_\theta(\tau)\\
&=\mathbb E_{\tau\sim p_\theta}
  [G_1\nabla_\theta\log p_\theta(\tau)]\\
&=\mathbb E_{\tau\sim p_\theta}\left[
  \sum_{t=1}^T G_1\nabla_\theta\log\pi_\theta(a_t\mid x_t)
  \right].
\end{aligned}
$$

$\nabla_\theta\log p_\theta(\tau)$ 称为得分函数（score function），这里的“得分”指对数概率对参数的梯度，与任务给出的分数无关。用采样轨迹的回报给这个梯度加权，就能估计策略梯度，无需知道环境的转移概率。比如检索器固定时，搜索结果会改变后续策略的输入，但检索器本身没有对应的梯度项。如果检索器也是需要联合训练的随机策略，轨迹概率中还要计入它做出选择的概率。

### 3.2 回报的时间范围与基线

上式给每一步的梯度都乘上了同一个 $G_1$，其中包含行动之前已经得到的奖励。为了消去这部分与当前决策无关的波动，考虑一个在采样 $a_t$ 之前就能根据历史确定的标量 $b_t$。固定这段历史，对当前动作求期望，有

$$
\begin{aligned}
\mathbb E_{a_t\sim\pi_\theta}
[b_t\nabla_\theta\log\pi_\theta(a_t\mid x_t)]
&=b_t\sum_a\nabla_\theta \pi_\theta(a\mid x_t)\\
&=b_t\nabla_\theta 1=0.
\end{aligned}
$$

这个等式可以用两次。先将起点回报拆成 $G_1=\sum_{j<t}\gamma^{j-1}r_j+\gamma^{t-1}G_t$。第一项在行动前已经确定，去掉它不改变期望梯度。再从 $G_t$ 中减去一个给定历史后与当前动作无关的**基线**（baseline）$b_t$，例如行动前预测的期望回报。合适的基线可以减小梯度方差。

$$
\nabla_\theta J=\mathbb E_{\tau\sim p_\theta}
\left[\sum_{t=1}^{T}
\gamma^{t-1}(G_t-b_t)\nabla_\theta\log\pi_\theta(a_t\mid x_t)
\right].
$$

取 $b_t=V^\pi(x_t)$，给定 $(x_t,a_t)$ 后，$G_t-b_t$ 的条件期望恰好是 $A^\pi(x_t,a_t)$。即使估值不准，只要基线满足上面的条件，把它从完整回报里减掉也不改变期望梯度。反过来，如果用包含当前轨迹得分的样本均值作基线，它就可能随当前动作变化，不能直接套用这个证明。

[Williams 提出的 REINFORCE](https://doi.org/10.1007/BF00992696) 用扣除基线后的奖励给对数概率梯度加权（见[原文第 4 节](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf#page=5)）。推广到上面的[多步回报形式](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)，就能用完整回合的样本估计策略梯度。对单条轨迹，构造下面的代理损失，训练时再对独立采样的回合取平均。负号把最大化回报转成优化器常用的梯度下降形式。

$$
\mathcal L_{\mathrm{PG}}=
-\sum_{t=1}^{T}\gamma^{t-1}
\operatorname{stopgrad}(G_t-b_t)\log\pi_\theta(a_t\mid x_t).
$$

在 PyTorch 中，`stopgrad` 对应 `detach()`。这里把 $G_t-b_t$ 当作固定权重，只对动作的对数概率求导。若基线由共享网络给出，省略这一步会让梯度沿着基线分支反传，多出推导中没有的一项。

以终局判分为例，取 $\gamma=1$、$b_t=0.6$。答对时权重为 $+0.4$，答错时为 $-0.6$。只考虑这一步的梯度，前者鼓励提高已选动作的概率，后者鼓励降低它。若直接用得分作权重，答错的轨迹权重为 0，对本次策略梯度没有直接贡献。

上式在每条轨迹内部求和。若先除以各自的 $T$ 再对轨迹取平均，长轨迹中每一步的权重都会变小。实际更新还取决于不同动作在共享参数上产生的梯度。

> [!note] 策略梯度中的两处折扣
> $G_t$ 中的折扣从第 $t$ 步算起，外面的 $\gamma^{t-1}$ 则把它折算到回合起点。[广义优势估计论文第 2 节](https://arxiv.org/pdf/1506.02438v6#page=2)从不折扣的目标出发，在估计优势时引入 $\gamma$ 调节偏差与方差。实际训练常对采到的时间步等权平均。当 $\gamma<1$ 时，这种做法通常不能直接解释为起点折扣目标 $\mathbb E[G_1]$ 的无偏梯度。

## 4. Actor-Critic 与广义优势估计

假设第二次搜索找到了候选标题，最后却因为抄错答案而得零分。只用完整回报训练时，这个偶然失误会影响此前所有动作的权重。如果能在第二步结束时估计接下来答对的概率，就可以少依赖一次实际作答的结果。

在 **Actor-Critic** 方法中，Actor 用 $\pi_\theta$ 给动作分配概率，Critic 负责估值。这里采用状态价值函数 $V_\phi(x_t)$ 作为 Critic，$\phi$ 为它的参数。两者可以各用一套网络，也可以共用编码器，分别接输出动作 logits 的策略头和输出标量的价值头。记 $v_t$ 为采样时保存的行动前估值，计算本批优势时保持不变。

### 4.1 从时序差分误差到 GAE

根据第 2 节的贝尔曼关系，观察一次转移后，可以用实际奖励加上下一步估值来估算动作价值。这种借助已有估计补足未来回报的做法称为自举（bootstrapping）。再减去步前估值，得到**时序差分误差**（temporal-difference error，TD error）。

$$
\delta_t=r_t+\gamma v_{t+1}-v_t.
$$

若 $x_t$ 保留了预测后续回报所需的信息，且 $v$ 等于真实的 $V^\pi$，根据贝尔曼方程，给定 $(x_t,a_t)$ 后 $\delta_t$ 的期望就是 $Q^\pi(x_t,a_t)-V^\pi(x_t)$。实际的 Critic 可能估错下一步价值。由于不同动作会进入不同的状态，这部分误差可能随动作而变，无法像步前基线那样在期望中自动抵消。

一种折中的做法是多观察几步真实奖励，再用 Critic 估计剩下的回报。把相邻两步的误差按折扣相加，中间的 $v_{t+1}$ 恰好抵消。推广到 $n$ 步，得到优势估计 $\hat A_t^{(n)}$。

$$
\begin{aligned}
\delta_t+\gamma\delta_{t+1}
&=r_t+\gamma r_{t+1}+\gamma^2v_{t+2}-v_t,\\
\hat A_t^{(n)}
&=\sum_{j=0}^{n-1}\gamma^j\delta_{t+j}\\
&=\sum_{j=0}^{n-1}\gamma^jr_{t+j}+\gamma^n v_{t+n}-v_t.
\end{aligned}
$$

[广义优势估计（Generalized Advantage Estimation，GAE）](https://arxiv.org/pdf/1506.02438v6#page=5)将不同步数的估计加权平均。设从当前步到这段连续轨迹末尾共有 $N$ 步可用，取 $0\le\lambda\le1$。给一步估计权重 $1-\lambda$，给两步估计权重 $\lambda(1-\lambda)$，依此类推。对于有限片段，把剩余权重 $\lambda^{N-1}$ 全给最后一项。距离当前 $j$ 步的误差只出现在至少观察了 $j+1$ 步的估计里，这些项的总权重恰为 $\lambda^j$。于是

$$
\begin{aligned}
\hat A_t
&=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\hat A_t^{(n)}
  +\lambda^{N-1}\hat A_t^{(N)}\\
&=\sum_{j=0}^{N-1}(\gamma\lambda)^j\delta_{t+j}
=\delta_t+\gamma\lambda\hat A_{t+1}.
\end{aligned}
$$

计算时从片段末尾往前递推，片段以外的优势初始化为 0。$\lambda=0$ 时只用一步误差，结果较依赖 Critic。$\lambda=1$ 且采到真实终点时，所有中间估值都抵消，得到 $G_t-v_t$，更容易受到后续随机性的影响。这里 $\gamma$ 决定回报中未来奖励的折扣，$\lambda$ 决定不同步数的估计各占多大权重。

### 4.2 四步搜索轨迹的优势估计

开头的例子取自 [ReAct 的百科问答](../../20_Areas%20(应用领域)/NLP%20(自然语言处理)/2_Agents%20(智能体)/Foundations%20(基础专题)/2_LLM_Agent_Foundations.md)。Apple Remote 最初是为控制某个程序而设计的。题目要求找出另一种能控制该程序的设备。第一次搜索查到程序名 Front Row，第二次只得到同名候选标题，第三次才打开正确的软件页，最后提交答案。

把每次外部动作当作一步，只有最后答对才得 1 分，取 $\gamma=1$。表中估值是为演算设定的数值，ReAct 原论文的提示实验没有训练这个 Critic。

| 步 | 动作 | 步前 → 步后估值 | $\delta_t$ | $\hat A_t$（$\lambda=0.95$） | $\hat A_t$（$\lambda=1$） |
|---:|---|---:|---:|---:|---:|
| 1 | `Search[Apple Remote]` | 0.30 → 0.50 | +0.20 | +0.6421 | +0.70 |
| 2 | `Search[Front Row]` | 0.50 → 0.45 | −0.05 | +0.4654 | +0.50 |
| 3 | `Search[Front Row (software)]` | 0.45 → 0.85 | +0.40 | +0.5425 | +0.55 |
| 4 | `Finish[keyboard function keys]` | 0.85 → 0 | +0.15 | +0.1500 | +0.15 |

第二步结束后，估值下降了 0.05。若取 $\lambda=0$，这一步的优势估计就是 $-0.05$。取 $\lambda=0.95$ 时，第三步成功打开软件页和第四步答对带来的正误差也会传回来。代入递推式可得

$$
\hat A_2=-0.05+0.95(0.40+0.95\times0.15)=0.465375.
$$

将未标准化的优势加回步前估值，得到 Critic 的回归目标 $v_2+\hat A_2=0.965375$。本例中它介于一步自举目标 $0.45$ 与完整回报 $1$ 之间。第二步的优势估计为正，说明把后续结果算进来后，表现超过了原来的预期。单凭这条轨迹还无法判断，换成别的搜索动作是否也能答对。

### 4.3 回合终止、时间截断与自举

假如上例只采到第二步，搜索任务仍能继续。此时用 $0.45$ 估计后续回报，得到 $\delta_2=0+0.45-0.50=-0.05$。如果误把第二步当作任务终点，误差就变成 $-0.50$。保留这个估值的同时，GAE 递推必须停在片段末尾，以免接上另一个回合的误差。

| 最后一次转移的情形 | 下一状态能否自举？ | GAE 能否接上缓存中的下一条误差？ |
|---|---|---|
| 回合内的普通步骤 | 能 | 能 |
| 成功、失败，或用尽任务规定的机会，真正终止 | 不能 | 不能 |
| 因外部时间限制重置环境，或这一批数据到此为止 | 能，用截断前最后一次转移得到的状态 | 不能，下一条来自新回合或尚未采到 |

[Gymnasium](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) 用 `terminated` 表示任务按自身规则终止，用 `truncated` 表示因任务之外的限制而中断。若只是训练程序已收满一批数据，环境可以继续运行，两个标志都可以为假。并行环境若自动重置，返回的观察可能已经属于下一回合，此时应使用接口保留的最终观察来计算截断处的估值。

下面是可独立运行的 PyTorch 教学示例。每个输入张量长度均为 $L$，按时间排列，无填充。`v_next` 单独保存每次转移后的估值。`terminated` 决定这一步能否自举，两个结束标志共同决定能否接上下一条误差。缓存最后一个位置没有后续误差，由 `tail` 的初值 0 处理。

```python
import torch

@torch.no_grad()
def gae(reward, v, v_next, terminated, truncated, gamma=1.0, lam=0.95):
    # reward、v、v_next 为浮点张量，两个结束标志为布尔张量。
    assert reward.ndim == 1 and reward.shape == v.shape == v_next.shape
    assert terminated.shape == truncated.shape == reward.shape
    assert terminated.dtype == truncated.dtype == torch.bool
    delta = reward + gamma * v_next.masked_fill(terminated, 0.0) - v
    carry = ~(terminated | truncated)
    adv = torch.empty_like(delta)
    tail = delta.new_zeros(())
    for i in reversed(range(len(delta))):
        tail = delta[i] + gamma * lam * carry[i] * tail
        adv[i] = tail
    return adv, v + adv

r = torch.tensor([0., 0., 0., 1.])
v = torch.tensor([0.30, 0.50, 0.45, 0.85])
v_next = torch.tensor([0.50, 0.45, 0.85, 0.])
term = torch.tensor([False, False, False, True])
trunc = torch.zeros_like(term)
adv, target = gae(r, v, v_next, term, trunc)
print(adv)     # tensor([0.6421, 0.4654, 0.5425, 0.1500])
print(target)  # tensor([0.9421, 0.9654, 0.9925, 1.0000])

# 第二步因外部时限重置，第三步起是另一回合。后者的分数不能传回第二步。
trunc[1] = True
cut_adv, cut_target = gae(r, v, v_next, term, trunc)
torch.testing.assert_close(cut_adv[1], torch.tensor(-0.05))
torch.testing.assert_close(cut_target[1], torch.tensor(0.45))
```

[Stable-Baselines3 v2.5.0](https://github.com/DLR-RM/stable-baselines3/blob/v2.5.0/stable_baselines3/common/on_policy_algorithm.py#L234-L262) 采用另一种等价处理。对于带有最终观察的超时重置，采集器在写入缓存前先把 $\gamma v_{t+1}$ 加到最后一步奖励里。[缓存倒序计算](https://github.com/DLR-RM/stable-baselines3/blob/v2.5.0/stable_baselines3/common/buffers.py#L403-L438)时用回合边界同时切断下一步估值和后续误差。若把已经补过价值的奖励送进上面的函数再自举一次，就会重复计算。

## 5. 近端策略优化（PPO）

### 5.1 同策略采样、异策略学习与重要性采样

第 3 节的梯度估计要求用当前策略采样。这种用待评估或待改进的策略本身收集数据的方式，称为同策略学习（on-policy）。如果产生数据的行为策略与要学习的目标策略不同，就涉及异策略学习（off-policy）。

收集新轨迹的代价往往很高。假设用策略快照 $\pi_{\mathrm{old}}$ 采集 512 条轨迹，每 256 条更新一次参数。即使所有数据只用一遍，处理后半批时，当前策略 $\pi_\theta$ 也已经变了。[近端策略优化（Proximal Policy Optimization，PPO）](https://spinningup.openai.com/en/latest/algorithms/ppo.html)通常仍归入同策略方法。它用最新的策略采集一批数据，在这批数据上做有限次更新，随后重新采样。为了复用这批数据，需要先衡量策略更新后动作概率的变化。

假设在同一页面上只有两个选择。旧策略平均每 100 次会继续搜索 40 次、直接提交 60 次。新策略更愿意搜索，比例变成了 52 次和 48 次。用旧记录估计新策略的表现时，每条搜索记录按 $52/40=1.3$ 份算，每条提交记录按 $48/60=0.8$ 份算。这样，原来 40 条搜索记录就相当于 52 条，60 条提交记录相当于 48 条。

固定行动前信息 $x$，记旧策略可能选到的动作集合为 $\mathcal S_x=\{a:\pi_{\mathrm{old}}(a\mid x)>0\}$。只要新策略可能选择的动作都在 $\mathcal S_x$ 内，就可以对任意实值函数 $F(x,a)$ 写出

$$
\begin{aligned}
\mathbb E_{a\sim\pi_\theta(\cdot\mid x)}[F(x,a)]
&=\sum_{a\in\mathcal S_x}\pi_{\mathrm{old}}(a\mid x)
\frac{\pi_\theta(a\mid x)}{\pi_{\mathrm{old}}(a\mid x)}F(x,a)\\
&=\mathbb E_{a\sim\pi_{\mathrm{old}}(\cdot\mid x)}
[\rho(x,a)F(x,a)].
\end{aligned}
$$

这里的权重 $\rho(x,a)=\pi_\theta(a\mid x)/\pi_{\mathrm{old}}(a\mid x)$ 称为概率比。用旧分布的样本加权估计新分布下的期望，就是**重要性采样**（importance sampling）。如果采样程序会过滤候选动作，记录概率时必须计入过滤和重新归一化。旧策略概率为零的动作无法靠重加权补回来。

取 $F=A^{\pi_{\mathrm{old}}}$，再用采样数据估出的 $\hat A_t$ 代替真实优势，就可以构造最大化 $\rho_t\hat A_t$ 的代理目标。这里的 $\rho_t=\rho(x_t,a_t)$ 只修正**给定 $x_t$ 时的动作分布**。换了策略，走到 $x_t$ 的概率也会变化。例如，新策略也许第一步就换了查询词，根本看不到原来的候选标题。如果要对整条轨迹换分布，按第 3 节的轨迹概率分解，在环境不变且新轨迹均有旧策略覆盖时，初始分布和环境项约去，剩下的权重为

$$
\frac{p_\theta(\tau)}{p_{\mathrm{old}}(\tau)}
=\prod_{t=1}^{T}\rho_t.
$$

概率比连乘容易使长轨迹的权重剧烈波动。PPO 保留旧策略访问到的状态分布，只使用单步概率比，因此是局部近似。刚开始更新时，$\rho_t=1$，分母固定，分子仍然参与求导。将优势估计视为常数，有

$$
\nabla_\theta(\rho_t\hat A_t)
=\rho_t\hat A_t\,\nabla_\theta\log\pi_\theta(a_t\mid x_t).
$$

因此在新旧策略一致时，这一项的梯度就是用 $\hat A_t$ 加权的对数概率梯度。随着更新次数增加，新策略可能逐渐偏离采样策略，旧样本对新策略的代表性也会下降。

### 5.2 PPO 的截断目标与梯度方向

直接最大化 $\rho_t\hat A_t$ 时，少数偶然成功的动作就可能推动策略发生很大的变化。[PPO 原论文](https://arxiv.org/pdf/1707.06347v2#page=3)提出了两种方案，一种截断代理目标，另一种用 KL 散度衡量新旧策略的差异并自适应地调整惩罚强度。这里讨论常用的截断方案 **PPO-Clip**。令 $0<\epsilon<1$，将概率比限制在 $[1-\epsilon,1+\epsilon]$ 内的操作记为 $\operatorname{clip}$。对单个样本，记 $\rho=\rho_t$、$A=\hat A_t$。训练时最大化下式在采样步骤上的平均值。

$$
\begin{aligned}
f(\rho,A)&=\min\left(\rho A,
\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A\right)\\
&=\begin{cases}
A\min(\rho,1+\epsilon), & A\ge 0,\\
A\max(\rho,1-\epsilon), & A<0.
\end{cases}
\end{aligned}
$$

如果只使用 `clip` 后的乘积，概率比一旦越界，两侧的梯度都会消失。取两个目标的较小值，可以只在**沿有利方向变化过大**时停止奖励这种变化。$A>0$ 时，提高动作概率会增大目标，超过上界后目标变平。$A<0$ 时，乘以负数会反转大小关系，此时降低概率才会增大目标，低于下界后目标变平。

下图取 $\epsilon=0.2$，横轴是同一动作的新旧概率比，纵轴是要最大化的单步目标。沿实线从 $\rho=1$ 向两侧看，水平段表示继续改变概率不再增加这一项的收益，另一侧的斜线则保留了纠正反向变化的梯度。

![正优势时概率比超过 1.2 后目标不再增加，负优势时概率比低于 0.8 后目标不再增加](../../99_Assets%20(资源文件)/images/PPO_Clipping_Brake.svg)

| 优势 | 旧概率 → 新概率 | $\rho_t$ | 单步目标 | 这一项的作用 |
|---:|---:|---:|---:|---|
| $+1$ | 0.40 → 0.52 | 1.30 | $\min(1.30,1.20)=1.20$ | 继续提高概率没有额外收益 |
| $+1$ | 0.40 → 0.28 | 0.70 | $\min(0.70,0.80)=0.70$ | 仍鼓励提高概率 |
| $-1$ | 0.25 → 0.18 | 0.72 | $\min(-0.72,-0.80)=-0.80$ | 继续降低概率没有额外收益 |
| $-1$ | 0.25 → 0.35 | 1.40 | $\min(-1.40,-1.20)=-1.40$ | 仍鼓励降低概率 |

曲线变平意味着该样本的截断策略项梯度为零。其他动作与它共享网络参数，价值损失、熵奖励和优化器动量也可能推动更新。因此，实际概率比仍可能超出 $[0.8,1.2]$，截断也不保证真实回报单调提高。

### 5.3 从采样缓存到一次更新

[PPO 论文算法 1](https://arxiv.org/pdf/1707.06347v2#page=5)先用当前策略与环境交互并收集轨迹（rollout），计算优势，再分小批次优化若干轮，之后重新采样。下面以前馈网络为例，假设有 $B$ 个并行环境，每个环境采 $L$ 步，离散动作数为 $K$。

1. **采样。** 保存每一步的输入、动作、旧对数概率、奖励、旧估值和结束原因。动作与这些标量各为 $[L,B]$。在每个环境内沿时间轴倒序算 GAE 和回归目标，再把样本展平。提前展平可能让一个环境的奖励流入另一个环境。
2. **重新评估。** 对含 $M$ 个时间步的小批次，当前网络输出 $[M,K]$ 的 logits 和 $[M]$ 的估值。取当时选中的动作，计算其在当前策略下的对数概率。不能在这一步重新采一个动作去和旧概率相比。新旧对数概率相减，再取指数，便是概率比。
3. **更新。** 将截断目标取负，再加上价值估计与回归目标之间的加权均方误差作为损失，可额外减去策略熵以鼓励探索。[原文式 (9)](https://arxiv.org/pdf/1707.06347v2#page=5)写成最大化形式，代码使用梯度下降时各项符号要相应反转。复用期间保存的旧对数概率、优势和目标不随网络更新。

下面用一个可独立运行的 PyTorch 示例计算单个小批次的损失。假定已去掉填充位置，`actions` 为形状 $[M]$ 的整数索引。实际训练中，`adv` 和 `target` 可由第 4 节的 `gae` 返回。这里省去熵奖励，价值损失系数取 0.5。

```python
import torch

def ppo_loss(logits, values, actions, old_logp, adv, target, eps=0.2):
    assert logits.ndim == 2 and actions.shape == (logits.size(0),)
    assert actions.shape == old_logp.shape == adv.shape == values.shape == target.shape
    logp = torch.distributions.Categorical(logits=logits.float()).log_prob(actions)
    ratio = (logp - old_logp.detach().float()).exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("策略概率比溢出或无效，请检查采样记录与重算结果")
    weight = adv.detach()
    s1 = ratio * weight
    s2 = ratio.clamp(1 - eps, 1 + eps) * weight
    actor_loss = -torch.minimum(s1, s2).mean()
    critic_loss = (values - target.detach()).square().mean()
    return actor_loss + 0.5 * critic_loss

# 对应上表四个例子。每行有两个备选动作，采样时都选中了第 0 个。
p = torch.tensor([0.52, 0.28, 0.18, 0.35])
logits = torch.stack((p, 1 - p), dim=1).log().requires_grad_()
values = torch.zeros(4, requires_grad=True)
actions = torch.zeros(4, dtype=torch.long)
old_logp = torch.tensor([0.40, 0.40, 0.25, 0.25]).log()
adv = torch.tensor([1., 1., -1., -1.])
target = torch.zeros(4)  # 让这一批的价值损失为 0，便于单独核对策略项
loss = ppo_loss(logits, values, actions, old_logp, adv, target)
loss.backward()
print(logits.grad[:, 0])  # tensor([ 0.0000, -0.1260,  0.0000,  0.2275])
```

第 1、3 行落在曲线的水平段上，梯度为零。第 2 行的梯度为负，梯度下降会提高已选动作的 logit，第 4 行则相反。代码用概率的对数构造一组等价的 logits，实际训练直接使用网络输出，依次调用 `optimizer.zero_grad()`、`loss.backward()` 和 `optimizer.step()`。若价值头输出 $[M,1]$，应先用 `squeeze(-1)` 去掉末维，否则与 $[M]$ 的目标相减可能广播成 $[M,M]$。

PPO 的截断发生在求指数之后。即使两个对数概率都有限，差值过大时，概率比也可能溢出。例如旧对数概率为 $-100$、新值为 $-0.1$，用 `float32` 计算 $\exp(99.9)$ 会得到无穷大。若优势为正，取最小值后损失仍可能有限，反向传播却会出现 `NaN`。遇到这种情况，应先核对动作索引、采样时的输入和旧策略版本，再检查更新幅度。

[Stable-Baselines3 v2.5.0 的 PPO 更新](https://github.com/DLR-RM/stable-baselines3/blob/v2.5.0/stable_baselines3/ppo/ppo.py#L207-L271)默认还在样本数大于 1 的小批次内标准化优势，价值网络仍拟合标准化之前构造的目标。若设置 `target_kl`，它会在估计的策略偏移过大时提前结束这批数据的优化。

上面的百科问答以四次外部动作作为四个决策步。若训练的是逐词元生成的模型，写出一次搜索请求就可能包含多次决策。[LLM 训练与对齐](../../20_Areas%20(应用领域)/NLP%20(自然语言处理)/1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md)把概率比落实到单个词元，进一步区分采样策略和参考策略。[Agent 基础原理](../../20_Areas%20(应用领域)/NLP%20(自然语言处理)/2_Agents%20(智能体)/Foundations%20(基础专题)/2_LLM_Agent_Foundations.md)则以 Search-R1 为例，说明在策略损失中屏蔽观察位置后，为什么仍要检查 GAE 沿哪些位置递推。
