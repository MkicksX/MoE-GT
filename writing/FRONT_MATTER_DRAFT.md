# Front Matter Draft

## Title
Improving MoE-DP Robustness with Golden Ticket Search

## Chinese Abstract

机器人长时序操作任务中的一个突出问题是：策略在标准条件下可以完成任务，但执行过程中一旦出现外部扰动，后续动作就容易持续偏离，最终导致任务失败。本文研究的是这一类部署阶段的抗干扰问题。我们以 `MoE-DP` 为基础策略，在不重新训练模型的前提下，引入 Golden Ticket（GT）的 fixed-noise adaptation 思路，在推理阶段搜索并选择更合适的固定初始噪声，以改善受扰场景下的 rollout 表现。

本文关心的关键问题，不是候选噪声能否在局部评测中获得更高分数，而是一个 ticket 是否真正适合部署。原因在于，同一个 ticket 往往会同时影响无干扰表现与受扰表现，因此局部评测中得分更高的 ticket，并不一定能够带来更稳健的整体收益。针对这一问题，本文将 GT 在 `MoE-DP (MimicGen)` 中的接入整理为一套更保守的比较与接受流程，使 fixed-noise adaptation 成为一条低侵入、training-free 的测试时增强路径。

实验结果表明，该方法在多个机器人操作任务上能够带来可复现的抗干扰增益。以 `Kitchen_Cleanup_T0`、`Table_Cleanup_T0`、`Mug_Cleanup_T0` 和 `Hammer_Cleanup_T0` 为例，GT 接入后能够在保持或基本保持标准任务表现的同时，提高受扰评测下的成功率。同时，实验也显示该方法并非对所有任务都稳定有效；在 `Kitchen_T0` 这类更复杂的多子项长时序任务上，固定 ticket 仍难以同时兼顾主任务表现与全部抗干扰子项。本文的结果表明，GT 可以作为一种低侵入的测试时接口接入 `MoE-DP`，但其收益仍然受到任务结构与接受规则的约束。

## English Abstract

Long-horizon robot manipulation policies may perform well under standard evaluation conditions while remaining fragile during execution. Once an external disturbance occurs, later actions can drift away from the intended plan and the whole task may fail. This paper studies that deployment-time robustness problem in the `MoE-DP` setting. Instead of retraining the policy, we adapt the fixed-noise idea of Golden Ticket (GT) to `MoE-DP / MimicGen` and search for test-time noise tickets that improve perturbed rollouts while keeping the policy frozen.

A candidate ticket can obtain a higher local score without being suitable for deployment. In practice, a ticket that improves perturbed evaluation may also degrade standard-task behavior. We therefore organize GT adaptation as a conservative comparison-and-acceptance procedure with explicit standard-performance checks, turning fixed-noise adaptation into a low-intrusion, training-free test-time enhancement path.

Experiments on multiple robot manipulation tasks show that this approach can yield reproducible robustness gains. Positive results are observed on tasks such as `Kitchen_Cleanup_T0`, `Table_Cleanup_T0`, `Mug_Cleanup_T0`, and `Hammer_Cleanup_T0`, where robustness improves while standard performance is preserved or only slightly changed. At the same time, the results reveal clear limits: on more complex multi-reset settings such as `Kitchen_T0`, a fixed ticket still struggles to preserve both main-task performance and all robustness sub-metrics. Overall, the paper shows that GT can serve as a practical low-intrusion test-time interface for `MoE-DP`, while also making its current boundary conditions explicit.

## Introduction

机器人操作策略在仿真评测中常常可以完成抓取、搬运、整理等任务，但这并不意味着它们在实际执行中就足够稳。对于长时序任务而言，只要中途出现一次物体偏移、状态重置或执行扰动，后续动作就可能逐步偏离原计划，最终导致整个任务失败。这里真正需要关注的，并不是策略是否学会了任务本身，而是当执行过程被打断之后，策略是否仍然具备把任务继续接回来的能力。因此，除了标准成功率之外，部署阶段的抗干扰能力本身也值得被单独研究。

解决这一问题的一条直接路线，是继续训练策略，使模型把新的扰动分布也纳入学习过程。但这样做一方面成本更高，另一方面也容易把训练期改进与部署期适配的收益混在一起。本文关注的是一个更窄、也更容易辨认的问题：当机器人策略主体保持冻结时，测试阶段是否还存在足够有用的可控自由度，可以在不重训模型的前提下改善受扰场景下的表现。我们选择在 `MoE-DP` 这一长时序 diffusion policy 基座上讨论这个问题，因为它本身在标准任务上已经较强，更适合用来观察测试时增强是否真的提供了额外价值。

本文采用的具体接口来自 Golden Ticket（GT）的 fixed-noise adaptation。对 diffusion policy 而言，动作并不是一次性直接输出的，而是从初始噪声出发，经过逐步去噪生成的。因此，初始噪声不仅是采样过程中的随机因素，也可以被看作一种测试时控制变量。GT 的基本思路，是在不改动策略参数的前提下，搜索一个更合适的固定初始噪声 `ticket`，使策略在给定任务上产生更稳定的 rollout。将这一思路用于机器人长时序操作时，最直接的困难在于：一个 `ticket` 可能在受扰评测中带来增益，但它同样可能损害无干扰条件下原本正常的行为。

这正是本文要解决的核心问题。对实际部署而言，值得接受的 `ticket` 不应只是“局部得分更高的 ticket”，而应是在受扰条件下提供增益、同时又不过度破坏标准任务表现的 ticket。尤其在长时序任务中，前段动作的微小偏差往往会沿执行链条持续放大，因此局部评测上的优势并不自动等于整体可部署性。基于这一点，本文将工作重点从“如何继续提高搜票分数”转向“如何更保守地比较、筛选和接受 ticket”，也就是如何把局部抗干扰信号转化为更可信的部署决策。

围绕这一目标，本文在冻结 `MoE-DP` 的前提下系统研究 GT-style fixed-noise adaptation，并提出一套带有主任务约束的 ticket selection protocol，用于组织候选 `ticket` 的比较、复评和最终接受。本文不修改 `MoE-DP` 的训练目标，也不引入新的策略模块，而是把重点放在低侵入的测试时增强上。实验结果表明，这一路径在多个机器人操作任务上表现出可复现的正向趋势；与此同时，`Kitchen_T0` 一类任务也显示出明确的局限，说明 fixed-noise adaptation 的收益仍然依赖任务结构与接受规则。总体上，本文将 `MoE-DP + GT` 这一路线组织为一条更清楚、更可评估、也更接近部署语境的测试时增强方案。

## Related Work

### 1. Diffusion Policies for Visuomotor Control

本文建立在 diffusion policy 的生成式控制路线之上。`Diffusion Policy: Visuomotor Policy Learning via Action Diffusion` 表明，动作扩散可以作为连续控制策略的一种有效参数化方式，并能够在统一生成框架下建模多峰动作分布与序列决策。对本文而言，这条文献线最重要的意义，在于它明确了测试时采样过程本身就是策略行为的一部分，因此采样变量可以成为测试时适配的自然入口。

本文与这条文献线的区别不在于是否继续增强 diffusion policy 本体，而在于研究对象已经从训练期的策略设计转向部署期的行为保持。已有工作主要讨论 backbone、表示、模型容量或训练机制如何提高基础性能；本文则把这些部分视为既定条件，讨论冻结策略之后是否仍存在一个足够窄、但可操作的测试时接口。

### 2. Long-Horizon Diffusion Manipulation

如果说早期 diffusion policy 工作更强调生成式动作建模本身，那么后续如 `3D Diffusion Policy` 一类工作则进一步把这一框架推进到更复杂的感知条件和更困难的操作场景。对本文而言，这类工作的关键意义在于，它们把长时序 rollout 中的采样偏差与误差累积问题明确地带入了更接近真实部署的操作环境中。

本文继承的并不是这条文献线中“更强模型”这一结论，而是一个更具体的背景判断：在长时序 diffusion manipulation 中，测试时的微小采样偏差可能被后续闭环执行持续放大。正是在这一背景下，固定噪声候选及其接受规则才具备单独研究的必要性。

### 3. MoE-DP

`MoE-DP` 是本文直接建立其上的策略基座。与一般 diffusion policy 相比，`MoE-DP` 通过 mixture-of-experts 结构提升策略容量与任务覆盖面，使模型能够更好地处理更长时序、更复杂任务组合下的决策过程。对本文而言，选择 `MoE-DP` 不是简单地挑选一个现成 baseline，而是因为它同时满足两个条件。第一，它在标准测试条件下已经较强，因此本文的问题不会退化成“如何再训练一个更好的策略”，而会转化为“在既有强基座上，测试时是否还存在剩余的稳健性空间可被利用”。第二，它本身面向的就是长时序、多阶段、易受 rollout 偏差累积影响的任务设置，因此 fixed-noise adaptation 在其上既具有挑战性，也更具研究价值。

这也决定了本文与 `MoE-DP` 原文的关系。本文并不修改 expert 设计、路由机制或训练目标，也不试图提出一个替代 `MoE-DP` 的新架构；相反，本文将 `MoE-DP` 视为冻结的部署对象，研究在不改变该策略主体的前提下，fixed-noise adaptation 能否作为额外接口提供增益。也就是说，`MoE-DP` 在本文中不是被改写的方法对象，而是被测试时协议接入的强基座；而这种接入本身，就是本文要验证的关键点之一。

### 4. Test-Time Adaptation and Golden Ticket

机器人策略的 test-time adaptation 文献为本文提供了直接的问题背景。总体而言，这一方向已经表明，当部署分布偏离训练分布时，性能修复并不必然要求重新训练整个策略；研究者可以通过在线调整内部状态、修正推理流程、引入附加校正模块，或借助部署时观测到的额外信号来缓解分布偏移带来的性能退化。像 `ADPro` 这样的工作进一步说明，test-time adaptation 在机器人控制中并非只是一种分析设定，而可以成为现实部署中的实际手段。

`Golden Ticket` 为本文提供了最直接的方法起点。其核心洞见，是将固定初始噪声视为一种可搜索的测试时控制变量，从而在不更新策略参数的前提下改变扩散采样轨迹，并以极低侵入的方式影响最终动作序列。对本文而言，这一点尤为重要，因为它把测试时适配入口收缩到一个足够清晰、也足够可控的接口上，使“冻结策略而仍尝试改善部署表现”成为可以被系统评测的操作方案。

本文与一般 test-time adaptation 工作的区别，在于适配接口被压缩得更窄。许多方法仍依赖显式在线更新、辅助网络、额外观测反馈或更丰富的部署交互过程；本文则固定预训练 `MoE-DP` 的全部参数，不增设新的策略模块，只允许在扩散采样过程中的可控变量上施加影响。本文与 GT 的区别也不在于重新定义 fixed-noise idea 本身，而在于当候选 `ticket` 同时影响受扰评测与标准评测时，如何通过一套更保守的 selection/acceptance protocol 决定哪些候选真正值得部署。相较于 GT，本文增加的不是更强的 `ticket` 搜索能力，而是一套用于比较、筛选和接受候选 `ticket` 的评估机制。

## Method

### 1. Problem Setting

本文考虑一个冻结的 `MoE-DP` 策略 $\pi_\theta$。训练阶段、模型参数与主干结构均保持不变；测试阶段给定标准评测环境 $\mathcal{E}_{std}$、受扰评测环境 $\mathcal{E}_{pert}$，以及一组固定噪声候选 $\mathcal{N}=\{\epsilon_i\}_{i=1}^K$。方法的目标是在这些候选中输出一个最终接受的 `ticket` $\epsilon^\star$，使策略在 $\mathcal{E}_{pert}$ 中获得额外稳健性，同时尽量保持 $\mathcal{E}_{std}$ 中的原有表现。

在这一设定下，本文求解的不是参数更新问题，而是一个候选接受问题：在不更新 $\theta$ 的前提下，如何从固定噪声候选集合中选择一个可部署的 `ticket`。之所以可以这样表述，是因为本文采用的测试时接口来自 `Golden Ticket` 的 fixed-noise adaptation。对扩散式策略而言，初始噪声会影响后续动作采样轨迹，因此可以被视为一种测试时控制变量。

记 $s_{pert}(\epsilon)$ 表示候选 `ticket` $\epsilon$ 在受扰评测环境 $\mathcal{E}_{pert}$ 上的平均表现，$s_{std}(\epsilon)$ 表示其在标准评测环境 $\mathcal{E}_{std}$ 上的平均表现。作为抽象的决策视图，本文先保留满足标准任务约束的候选集合

\[
\mathcal{A}=\{\epsilon \in \mathcal{N}\mid s_{std}(\epsilon)\ge \tau_{std}\},
\]

其中 $\tau_{std}$ 表示可接受的标准表现下界，通常取为基线表现或其保守下界。满足该约束的候选会进入正式重评估，并据此得到最终接受结果。于是，最终接受的 `ticket` 可写为

\[
\epsilon^\star=
\begin{cases}
\arg\max_{\epsilon \in \mathcal{A}} \; R(\epsilon), & \mathcal{A}\neq \emptyset,\\
\varnothing, & \mathcal{A}=\emptyset,
\end{cases}
\]

这样的方法形式直接体现了两个约束：候选 `ticket` 必须在同一冻结策略上比较，且最终接受不能只依据单次受扰评测分数，而必须同时纳入标准任务保持与正式重评估结果。与实现对应时，公式中的 $\mathcal{A}$ 对应确认阶段经过标准阈值过滤后形成的候选池，$\tau_{std}$ 对应任务脚本中给定的标准表现阈值（实现中为 `baseline_test_min`），而 $R(\epsilon)$ 则由最终排序规则实例化。对一般任务而言，这一排序由 `safe_reset` 或 `reset_only` 给出；对异构受扰子项更明显的任务，则由任务特定的平衡排序规则实例化。

### 2. GT-Style Fixed-Noise Adaptation on Frozen MoE-DP

在实现上，本文保留 `MoE-DP` 原有训练与推理主流程，只在测试阶段替换扩散采样的初始噪声。给定同一个观测序列，策略不再为每次 rollout 重新采样独立初始噪声，而是使用候选固定噪声向量 $\epsilon_i$ 驱动动作采样。由于动作是通过逐步去噪生成的，初始噪声会沿整个采样链条影响中间轨迹，并最终改变 rollout 的动作取样偏好。对冻结的 `MoE-DP` 而言，这意味着不同 `ticket` 对应的是同一预训练策略上的不同行为偏置，而不是对参数本身的重新学习。

对长时序 `MoE-DP` 而言，这种作用并不只体现为局部动作扰动。早期采样偏置一旦出现，往往会沿后续执行链条被持续放大，因此固定噪声更接近于对整段 rollout 施加一种受限的测试时调节，而不是对单步采样结果做孤立修正。

本文沿用 GT-style random search 生成候选，即从固定噪声分布中采样多个 $\epsilon_i$，并将它们作为待评估的固定噪声候选。在本文中，fixed-noise adaptation 的职责仅限于候选生成：它定义候选从哪里来，并提供一组能够产生可比较行为偏置的噪声实例。由于这些偏置会同时影响受扰评测与标准评测，同一个 `ticket` 既可能在 `test_reset` 中带来额外抗干扰收益，也可能在 `test` 中带来小幅正向变化。因此，本节只说明候选如何产生以及候选差异从何而来；至于这些候选何时应被接受，则交由后续搜索与接受协议处理。

### 3. Three-Stage Conservative Ticket Search

本文的方法核心是一套更保守的选票选择协议。在实际实现中，这一协议由 `coarse`、`refine` 和 `confirm` 三个阶段组成，分别承担候选生成、候选比较和最终接受三个职责。

从统计对象上看，每个候选 `ticket` $\epsilon$ 在某一评测口径 $m \in \{\texttt{test},\texttt{test\_reset}\}$ 下都会产生一组 rollout 分数 $\{r_j^{(m)}(\epsilon)\}_{j=1}^{n_m}$。协议真正使用的不是一次 episode 的成败，而是阶段预算下的经验均值

\[
\hat{s}_m(\epsilon)=\frac{1}{n_m}\sum_{j=1}^{n_m} r_j^{(m)}(\epsilon).
\]

在 `coarse` 和 `refine` 阶段，协议主要利用 $\hat{s}_{pert}(\epsilon)$ 进行候选重排；在 `confirm` 阶段，协议同时保留 $\hat{s}_{pert}(\epsilon)$、$\hat{s}_{std}(\epsilon)$，以及按 reset 子项拆分的更细粒度分数。各阶段都会记录对应预算下的阶段均值，而最终接受只发生在确认阶段，而不是发生在早期粗筛结果上。

这三阶段各自对应一类不同的风险。`coarse` 阶段解决的是候选覆盖问题：在较低预算下快速提出一组可能有用的固定噪声候选。`refine` 阶段解决的是低预算排序噪声问题：通过更高预算重评估，判断候选能否在更稳定的条件下保持排序优势。`confirm` 阶段解决的则是最终接受问题：只有当候选在更正式的双口径评测下仍然成立时，它才值得被视为可部署 `ticket`。因此，三阶段设计分别围绕覆盖、重排和接受三类风险展开。

#### 3.1 Stage-Wise Candidate Comparison

在 `coarse` 阶段，方法首先采样固定噪声候选，并使用较低预算对每个候选做初步评估。所有候选在该阶段共享同一组起始 seeds。这样做的目的不是消除所有随机性，而是保证候选至少在同一组初始条件上被比较。该阶段的输出是按阶段均值排序后的候选列表，而不是最终要部署的 `ticket`；实现上，对应候选数 `num_tickets` 和预算 `coarse_n_test`。

在 `refine` 阶段，协议只保留粗筛中排名靠前的少量候选，并在更高预算下重新评估。该阶段仍然使用共享的阶段 seeds，以判断候选能否在更高预算下保持排序优势，而不是让一次低预算波动直接决定最终去留。实现上，这一过程由候选保留数和重评估预算控制，对应 `refine_topk` 与 `refine_n_test`。同时，`coarse`、`refine` 和 `confirm` 使用互不重叠的 seed pools，因而各阶段比较建立在彼此独立的受控评测上。

阶段分数都只是当前预算下的经验均值；它们用于阶段内排序，但不直接充当最终接受依据。真正与最终接受更接近的统计量，是确认阶段在两种评测口径下得到的正式均值及其 reset 子项分解。因此，前两个阶段更适合被理解为候选筛选阶段。

#### 3.2 Confirm Stage as Final Acceptance

当搜索目标为 `test_reset` 时，协议进一步进入确认阶段。此时不会重新扩展候选集合，而是只对重排阶段排名最高的少量候选做正式重评估。与前两阶段只看单一目标不同，确认阶段会分别评估每个候选在 `test_reset` 与 `test` 两种口径下的表现，并同时保留更细粒度的受扰子项分数。该阶段的作用，是把最终接受决策建立在更接近正式评测的统计上；实现上，对应 `confirm_topk` 和 `confirm_n_test`。

确认阶段同时评估 `test_reset` 与 `test`，从而把两件事区分开来：候选是否提供了额外抗干扰收益，以及这种收益是否以不可接受的标准性能代价换来。对长时序任务而言，这一区分尤其重要，因为 rollout 前段的轻微偏置往往会被后续执行放大，最终同时影响正常测试与扰动测试。

#### 3.3 Task-Aware Acceptance Rule

完成确认后，协议首先依据标准任务阈值形成可接受候选池；在实现上，这一阈值对应 `baseline_test_min`。若存在满足标准阈值的候选，则仅在这些候选中继续排序；若不存在，则回退到全部确认候选。这一点与前文的标准任务约束一致，但在实现上表现为明确的候选过滤条件，而不是连续惩罚项。写成集合形式，可将确认阶段的可接受候选写为

\[
\mathcal{A}_{conf}=\{\epsilon \in \mathcal{C}_{conf}\mid \hat{s}_{std}(\epsilon)\ge \tau_{std}\},
\]

其中 $\mathcal{C}_{conf}$ 表示进入确认阶段的候选集合。若 $\mathcal{A}_{conf}$ 非空，则在 $\mathcal{A}_{conf}$ 内排序；否则回退到 $\mathcal{C}_{conf}$ 全体。这个空池回退在实现中是显式存在的，因此本文的方法并不是一条不可违反的硬约束优化，而是一条带有保守过滤优先级的接受协议。

最终排序由选择规则决定；在实现上，对应 `selection_mode`。当前版本支持三种实例化方式。朴素规则 `reset_only` 只按受扰平均分排序。更保守的 `safe_reset` 在优先追求受扰收益的同时，把标准任务表现作为第二排序键。对于 `Kitchen_T0` 这类受扰子项异构性更强的任务，协议还支持一种面向异构 reset 子项的平衡排序规则：它先比较最弱受扰子项的分数，再结合整体受扰表现与标准表现共同排序；在实现中，这一规则对应 `kitchen_balanced`。这一平衡规则不是新的搜索器，而是同一接受规则在特定任务结构下的保守化实例。

若记确认阶段的排序函数为 $Q(\epsilon)$，则它并不一定是单个标量。在 `reset_only` 下，$Q(\epsilon)=\hat{s}_{pert}(\epsilon)$；在 `safe_reset` 下，$Q(\epsilon)$ 对应按 $\big(\hat{s}_{pert}(\epsilon),\hat{s}_{std}(\epsilon)\big)$ 的字典序排序；在 `kitchen_balanced` 下，则进一步把最弱 reset 子项分数置于更高优先级。这说明最终接受本身是任务结构相关的排序问题，而不是所有任务都共享同一条聚合分数轴。

一个简化后的协议可写为算法 1。

```text
Algorithm 1  Conservative Ticket Selection on Frozen MoE-DP
Input: frozen policy πθ, candidate count K, coarse/refine/confirm budgets,
       baseline_test_min, selection_mode
Output: accepted ticket ε*

1: Sample K candidate tickets
2: Evaluate all tickets under coarse stage with shared coarse seeds
3: Keep top refine_topk tickets
4: Re-evaluate retained tickets under refine stage with shared refine seeds
5: if eval_mode != test_reset then
6:     return top refined ticket
7: end if
8: Keep top confirm_topk refined tickets
9: Evaluate each retained ticket on both test_reset and test under confirm seeds
10: Form eligible pool using baseline_test_min on confirm_test_mean
11: If eligible pool is empty, fall back to all confirm tickets
12: Rank pool by selection_mode
13: Return top-ranked ticket
```

从实现边界看，本文只在测试时增加固定噪声候选、阶段性评估与最终接受规则，不改动 `MoE-DP` 的训练目标、网络结构、专家分解方式或 checkpoint 语义。训练脚本、原始 rollout 接口与主干策略参数均保持冻结；新增逻辑主要集中在独立的搜票脚本与评测时的噪声注入接口。这样可以把性能变化更集中地归因到测试时适配本身，而不是混入新的训练期因素。

## Notes

- 中文摘要中的正例当前保留 `Kitchen_Cleanup_T0` 与 `Table_Cleanup_T0`；若主表最终调整，可替换为更稳的代表任务组合。
- `Table_Cleanup_T0` 的表述需和最新结果口径保持一致，避免混入旧版 baseline/GT 数值。
- 若实验定稿进一步强化 `Hammer_Cleanup_T0` 的 repaired tradeoff 叙事，可在引言第三段补入一句概括。
- `Kitchen_T0` 的 limitation 口径后续需与实验章节完全对齐，保持“关键边界案例”而非“偶发失败样本”。
- related work 转 LaTeX 时需统一引用键，本稿不补 BibTeX。
- 如果最终主结果只保留最强正例与关键反例，摘要中的例子应相应收缩。
