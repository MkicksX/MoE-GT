# Related Work Draft

## 2 Related Work

### 2.1 Diffusion Policies for Visuomotor Manipulation

近年来，扩散策略已经成为机器人操作中最具代表性的生成式策略范式之一。`Diffusion Policy: Visuomotor Policy Learning via Action Diffusion` 将动作生成建模为条件扩散过程，证明了扩散模型不仅能够表达多模态动作分布，也能够在复杂操作任务中取得较强性能。在此基础上，`3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations` 进一步强调三维表示对于泛化能力的重要性，而 `One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation` 则把关注点转向推理效率，探索如何在尽量保留性能的同时压缩扩散式策略的执行开销。

这一脉络中的大多数工作都在回答同一个问题：如何把扩散策略本体做得更强、更快或更易泛化。相比之下，本文并不重新设计扩散策略主干，也不引入新的表示学习或蒸馏目标。我们的关注点更靠后，即当策略已经训练完成之后，是否仍然存在一种足够低侵入的测试时适配空间，可以在不改动主干参数的前提下带来额外的抗干扰收益。因而，本文与上述工作的关系不是替代，而是补充：它讨论的是训练后、执行前这一层的增强可能性。

### 2.2 MoE-Enhanced Diffusion Policies and Long-Horizon Robust Manipulation

在扩散策略进一步走向长时序复杂操作之后，如何通过结构设计提升技能分解、失败恢复和整体稳定性，成为另一条关键主线。`MoE-DP: An MoE-Enhanced Diffusion Policy for Robust Long-Horizon Robotic Manipulation with Skill Decomposition and Failure Recovery` 正是在这一背景下，将 mixture-of-experts 机制引入扩散策略，以增强长时序机器人操作中的执行鲁棒性。对本文而言，MoE-DP 不只是一个 baseline，而是整个研究的主体宿主：我们的主要实验并不离开这一基座，而是在其上研究测试时增强是否仍有空间。

因此，本文与 MoE-DP 原文的关系需要明确区分。MoE-DP 关注的是如何在训练阶段和策略结构层面提升长时序操作能力，并将抗干扰表现作为整体鲁棒性的一部分；而本文讨论的是，在这一基座保持不变的前提下，是否还能叠加一种低侵入的测试时增强机制。换言之，本文不是另起炉灶提出新的长时序操作框架，而是把 GT-style fixed-noise adaptation 作为一个附加层接到 MoE-DP 上，考察这种附加层在什么条件下有效、又在什么条件下暴露出明显边界。

### 2.3 Test-Time Adaptation for Robot Policies

更一般地看，本文也属于 test-time adaptation 的 broader 语境。相关工作的共同目标，是在不完全重训模型的前提下，利用测试阶段可获得的信息缓解分布偏移或环境变化。放到机器人操作场景中，这一问题往往更敏感，因为测试时的任何调整都可能直接影响闭环控制稳定性。与本文最接近的一类工作，是那些试图在扩散式机器人策略上引入测试时调整的研究，例如 `ADPro: a Test-time Adaptive Diffusion Policy via Manifold-constrained Denoising and Task-aware Initialization for Robotic Manipulation`。这类方法说明，扩散策略并非只能在离线训练阶段被优化，测试时仍然存在可以利用的适配自由度。

不过，本文与典型 test-time adaptation 工作之间仍有明显差别。第一，我们并不在测试阶段继续更新模型参数，也不引入额外的在线学习回路；第二，我们操作的适配变量不是权重或特征统计量，而是一个固定初始噪声 ticket。正因如此，本文更接近一种 inference-time selection protocol，而不是完整的在线自适应框架。它的优势在于足够低侵入、可以直接叠加在现有基座之上；它的局限也同样清楚，即适配空间本身较窄，因此更依赖 ticket 比较与选择协议的稳健性。

### 2.4 Golden Ticket and Fixed-Noise Policy Adaptation

与本文最直接相关的工作是 `You've Got a Golden Ticket: Improving Generative Robot Policies With A Single Noise Vector`。该工作提出，通过为生成式机器人策略搜索一个固定噪声向量，可以在冻结策略参数的情况下改善策略表现。对本文而言，GT 的价值首先在于它提供了一个非常干净的切入点：当策略已经训练完成时，噪声初始化本身也可以成为测试时增强的控制变量，而不必立刻诉诸额外训练或更重的在线适配机制。

不过，本文并不把自己的实现直接等同于 GT 的 released code path。更准确地说，我们借用了 GT 的 fixed-noise search 核心思想，并将其迁移到 `MoE-DP / MimicGen` 任务设置中。本文的增量也不在于提出一种比 GT 更强的优化算法，而在于进一步指出：当 fixed-noise search 从原始设置迁移到当前的抗干扰评测场景后，真正决定效果的往往不是“是否搜索 ticket”本身，而是“如何在不明显破坏标准性能的前提下比较和选择 ticket”。因此，本文与 GT 的关系应理解为低侵入思想迁移与协议稳定化，而不是对原方法的直接替代。

## Notes for Integration

- 本章当前适合作为中文初稿，后续转 LaTeX 时再统一引用格式。
- 若后续需要更正式的引用键，可分别为以下论文补 BibTeX：
  - `Diffusion Policy: Visuomotor Policy Learning via Action Diffusion`
  - `3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations`
  - `One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation`
  - `MoE-DP: An MoE-Enhanced Diffusion Policy for Robust Long-Horizon Robotic Manipulation with Skill Decomposition and Failure Recovery`
  - `ADPro: a Test-time Adaptive Diffusion Policy via Manifold-constrained Denoising and Task-aware Initialization for Robotic Manipulation`
  - `You've Got a Golden Ticket: Improving Generative Robot Policies With A Single Noise Vector`
- 如果后续 Fermat 返回更好的 manipulation-specific TTA 文献，可优先替换 `ADPro` 所在小节中的配角文献，而不改动本章主结构。
