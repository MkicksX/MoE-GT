# Scripts Guide

这个目录现在按“用途”来理解，不要把所有 `run_*.sh` 当成同一层级。

## 1. 主流程脚本

这些是最值得保留心智负担最低的入口，后续也应尽量围绕它们组织实验。

- `train_policy.sh`
  - 训练单个策略
- `eval_policy_mimicgen_async.sh`
  - 用给定 checkpoint 跑正式 eval / rollout
- `search_golden_ticket.py`
  - 搜索 GT noise
- `eval_with_gt.py`
  - GT 评估辅助脚本
- `gt_common.py`
  - GT 相关公共加载逻辑
- `_runtime_env.sh`
  - 统一 Python / 环境变量设置

## 2. 按任务复现实验入口

优先看 `by_task/`，因为这里保存的是“按任务整理好的可复用命令入口”。

- `by_task/Kitchen_Cleanup_T0/`
- `by_task/Kitchen_T0/`
- `by_task/Mug_Cleanup_T0/`
- `by_task/Hammer_Cleanup_T0/`
- `by_task/Table_Cleanup_T0/`
- `by_task/Coffee_Preparation_T0/`

这些脚本主要用于：
- baseline 训练 + eval
- GT 搜索 + eval
- 个别任务的高预算 GT
- 新版三阶段安全筛票验证

如果你只是想复现某个任务，先看这里，不要先翻顶层一堆 `run_*.sh`。

## 3. Rescue / 分析脚本

这些不是常规主线，而是为排查失败任务、补救 GT 候选而写的实验脚本。

- `run_kitchent0_rescue.sh`
  - `Kitchen_T0` 多 search seed rescue
- `run_hammer_rescue.sh`
  - `Hammer_Cleanup_T0` 多 search seed rescue
- `run_kitchen_hammer_rescue.sh`
  - 顺跑上面两个 rescue
- `eval_checkpoints.py`
  - 批量评估 checkpoint 的辅助脚本

只有当某个任务出现“GT 伤主任务”或“高预算搜索反而退化”时，才优先看这一组。

## 4. 任务包装脚本

现在以 `by_task/` 为主入口。

历史上放在顶层 `scripts/` 的任务包装脚本已经归档；如果继续新增任务，优先新增到 `by_task/<TASK>/`，不要继续把顶层堆满。

## 5. 归档脚本

`archive/` 里放的是明显的一次性串联脚本，不建议作为当前主流程继续复用。

目前包括：

- `archive/run_overnight_coffee_then_kitchent0.sh`
  - 历史上的一晚串跑脚本
  - 含有阶段性实验假设，容易和现在流程混淆
- `archive/task_wrappers/`
  - 旧的顶层任务包装脚本
  - 已被 `by_task/` 下的自包含脚本替代

## 建议使用顺序

1. 看根目录 `RESEARCH_CONTEXT.md` 了解当前项目状态
2. 跑常规任务时先看 `scripts/by_task/`
3. 需要改主流程时只动：
   - `train_policy.sh`
   - `eval_policy_mimicgen_async.sh`
   - `search_golden_ticket.py`
4. 需要排障时再看 rescue 脚本
