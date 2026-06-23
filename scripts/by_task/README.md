# By-Task Experiment Scripts

This directory groups the experiment entrypoints by task so the exact commands
that have already been run are easy to find and reuse.

Current layout:

- `Kitchen_Cleanup_T0/`
  - `moedp_baseline_gt.sh`
  - `moedp_gt_hi.sh`
  - `dp_unet_baseline_gt.sh`
  - `gt_search_v2.sh`
  - `dp_unet_gt_v2.sh`
- `Kitchen_T0/`
  - `moedp_baseline_gt.sh`
  - `gt_search_v2.sh`
- `Mug_Cleanup_T0/`
  - `moedp_baseline_gt.sh`
  - `gt_search_v2.sh`
- `Hammer_Cleanup_T0/`
  - `moedp_baseline_gt.sh`
  - `moedp_gt_hi.sh`
  - `gt_search_v2.sh`
  - `dp_unet_baseline_gt_v2.sh`
- `Table_Cleanup_T0/`
  - `moedp_baseline_gt.sh`
  - `gt_search_v2.sh`
  - `dp_unet_baseline_gt_v2.sh`
- `Coffee_Preparation_T0/`
  - `moedp_baseline_gt.sh`
  - `gt_search_v2.sh`

These wrappers delegate to the stable root-level scripts in `scripts/` where
available, or keep the task-specific command directly when that experiment has
special handling.

Recommended reading order:

1. `../README.md`
2. then this folder

If you are looking for the current experiment state, read
`/media/hfel1/UbuntuFiles1/MZJ/moedp/RESEARCH_CONTEXT.md` first.
