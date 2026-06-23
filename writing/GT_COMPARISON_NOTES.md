# GT Original vs V1 vs V2 Comparison Notes

## Evidence Levels

- Confirmed: directly supported by the GT paper, official project/repo, or local code/scripts.
- High-confidence inference: strongly implied by multiple sources, but not stated verbatim in one place.
- Cannot confirm: insufficient direct evidence; should not be stated as fact in the paper.

## Core Fact Chain

### 1. What original GT does

- Confirmed: the original GT paper defines the method as replacing Gaussian initial noise with a fixed constant noise vector and finding that vector by search while keeping the pretrained policy frozen.
- Confirmed: the official robomimic README says ticket generation is done by randomly sampling many Gaussian noise vectors and evaluating them on a fixed set of environments.
- Confirmed: the official robomimic implementation (`lottery_ticket.py`) evaluates each sampled noise on the same parallel environment set, ranks tickets by success rate then mean reward, and saves the ranked list.
- Confirmed: official generalization evaluation is separated from search. `opt_noise.py` loads saved ranked tickets and evaluates selected ticket indices on many seeds / episodes.
- Confirmed: the paper describes the search as Monte-Carlo policy evaluation and also explicitly mentions naive random search.
- Confirmed: the paper reports typical robomimic-scale budgets of searching 5000 tickets on 100 environments and then evaluating on 100 episodes across 5 random seeds.
- Confirmed: the paper discusses held-out evaluation environments in several places, including hardware and search-vs-held-out budgeting discussion.

### 2. What our V1 does

- Confirmed: local `moedp_baseline_gt.sh` scripts use `search_golden_ticket.py` with `--num_tickets 16 --coarse_n_test 1 --refine_topk 4 --refine_n_test 5 --eval_mode test_reset`.
- Confirmed: current local `search_golden_ticket.py` still contains a coarse/refine structure even for those V1 scripts.
- High-confidence inference: this coarse/refine structure predates V2 and is what the project currently means by “V1”, because the task scripts labeled baseline GT call only the coarse/refine-era parameter subset and do not pass confirm-stage safety parameters.
- Confirmed: V1 task scripts do not pass `confirm_topk`, `confirm_n_test`, `baseline_test_min`, or `selection_mode`.
- Confirmed: V1 searches only against `test_reset` and then applies the single selected ticket for a separate formal eval script.
- Confirmed: V1 budgets are much smaller than the official GT robomimic budgets.

### 3. What our V2 adds

- Confirmed: local `search_golden_ticket.py` now has three stages: `coarse`, `refine`, `confirm`.
- Confirmed: all tickets within the same stage share the same `test_start_seed`, and coarse/refine/confirm use non-overlapping seed pools.
- Confirmed: when `eval_mode=test_reset`, confirm evaluates both `test_reset` and `test`.
- Confirmed: V2 introduces `baseline_test_min` as a hard eligibility threshold on confirm-time `test` performance when such candidates exist.
- Confirmed: V2 introduces `selection_mode` with `reset_only`, `safe_reset`, and `kitchen_balanced`.
- Confirmed: `kitchen_balanced` ranks by minimum reset submetric first, then aggregate reset mean, then test mean.
- Confirmed: V2 task wrappers increase search-stage budgets substantially, typically from `1/5` to `4/20`, and add confirm budgets of `50` or `100`.
- Confirmed: task wrappers set task-specific `baseline_test_min` and sometimes task-specific selection logic, e.g. `Kitchen_T0` uses `kitchen_balanced`.

## Safe Comparison Table

| Item | GT original paper / official implementation | Our V1 | Our V2 |
| --- | --- | --- | --- |
| Search stage count | Confirmed: effectively one search stage in official robomimic code, followed by separate evaluation of saved ranked tickets | Confirmed: two-stage local search interface used in baseline scripts (`coarse` + `refine`) | Confirmed: three-stage local search (`coarse` + `refine` + `confirm`) |
| Ticket generation | Confirmed: random Gaussian sampling of candidate fixed noises | Confirmed: random Gaussian sampling | Confirmed: random Gaussian sampling |
| `coarse/refine/confirm` | Confirmed: no such three-stage structure in official robomimic code | Confirmed: coarse/refine present; no explicit confirm parameters used in baseline scripts | Confirmed: coarse/refine/confirm all active |
| Shared seed within a stage | Confirmed: official robomimic search uses a fixed set of environments for all candidate noises in one search run | High-confidence inference: intended in current code path via `test_start_seed`; historical V1 behavior may have differed before later edits | Confirmed: explicit per-stage shared seed starts in code |
| Held-out confirm inside search | Confirmed: no built-in confirm stage inside official search; held-out evaluation is a separate script | Confirmed: no in-search held-out confirm in baseline scripts | Confirmed: yes, via confirm stage |
| Simultaneously check `test_reset` and `test` | Confirmed: no evidence of this in original GT robomimic code | Confirmed: no | Confirmed: yes, in confirm when searching on `test_reset` |
| Task-specific selection logic | Cannot confirm as a core GT design; paper discusses Pareto / cross-task properties but official robomimic search ranks by success then reward | Confirmed: no explicit task-specific selection mode in baseline scripts | Confirmed: yes, via task-specific `baseline_test_min` and `selection_mode`, including `kitchen_balanced` |
| Typical search budget / eval protocol | Confirmed: robomimic paper setup uses 5000 tickets x 100 search envs; eval uses 100 episodes across 5 seeds | Confirmed: 16 tickets, coarse 1, refine 5, final eval outside search | Confirmed: usually 16 tickets, coarse 4, refine 20, confirm 50 or 100, plus safety filter |

## Answer Skeleton for Paper Agent

### A. Original GT search core

- Confirmed safe wording: original GT searches over fixed initial noise vectors while freezing the pretrained policy.
- Confirmed safe wording: in the official robomimic implementation, this is instantiated as random search over many Gaussian-sampled fixed noises, scored on a fixed search environment set, with final generalization evaluation run separately afterward.

### B. V1 vs original GT

- Same:
  - fixed-noise ticket idea
  - frozen pretrained policy
  - random ticket sampling
  - ticket ranking by rollout performance
- Different:
  - V1 uses a much smaller search budget
  - V1 is adapted to MimicGen `test_reset` evaluation rather than the official robomimic setup
  - V1 introduces a local coarse/refine shortlist flow not evidenced in the official GT robomimic code
- High-confidence but not fully historical:
  - if discussing unfair candidate comparison due to different rollout seeds in older V1 runs, phrase it as a property of the earlier local implementation lineage, not as a claim about original GT

### C. V2 vs V1

- Confirmed additions:
  - explicit confirm stage
  - stage-wise shared seeds with disjoint seed pools across stages
  - confirm-time dual checking of `test_reset` and `test`
  - baseline-preserving threshold on `test`
  - task-specific conservative selectors (`safe_reset`, `kitchen_balanced`)
  - larger per-ticket evaluation budgets

### D. Evidence boundary

- Confirmed:
  - original GT is random-search-based in official robomimic code
  - V2 contains confirm/safety/task-specific logic
  - V1 baseline scripts use much lower budgets and do not activate those V2 controls
- High-confidence inference:
  - “V1” in project writing should denote the earlier local low-budget coarse/refine search workflow
- Cannot confirm:
  - do not claim the original GT paper or official code used coarse/refine/confirm
  - do not claim the original GT jointly optimized `test_reset` and `test`
  - do not claim all historical V1 runs definitely used non-shared seeds unless you have archived pre-V2 code or logs proving it

## Recommended Safe Wording

- Safest framing:
  - “We start from the original GT idea of searching for a fixed noise vector for a frozen policy.”
  - “Our V1 is a local migration of that idea to the MimicGen/MoE-DP setting, using a substantially smaller search budget and a local shortlist search routine.”
  - “Our V2 is a stabilization layer on top of V1 rather than part of the original GT method: it adds a confirm stage, stage-controlled shared seeds, dual `test_reset`/`test` checking, and task-specific conservative selection rules.”

- Avoid:
  - “GT uses coarse/refine/confirm”
  - “GT enforces baseline-preserving test constraints”
  - “GT jointly optimizes reset and non-reset metrics”
  - “Our V2 is faithful to the official implementation” unless qualified as “faithful to the fixed-noise random-search spirit, but with added local stabilization logic”

## Links

- Paper: https://arxiv.org/abs/2603.15757
- Project page: https://lottery-tickets.rai-inst.com/
- Official repo: https://github.com/rai-opensource/lottery_tickets
- Official robomimic README: https://github.com/rai-opensource/lottery_tickets/blob/main/src/lottery_tickets/robomimic_dppo_lt/README.md
- Official robomimic search implementation: https://github.com/rai-opensource/lottery_tickets/blob/main/src/lottery_tickets/robomimic_dppo_lt/lottery_ticket.py
- Official robomimic held-out evaluation implementation: https://github.com/rai-opensource/lottery_tickets/blob/main/src/lottery_tickets/robomimic_dppo_lt/opt_noise.py
