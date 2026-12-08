#!/bin/zsh
# Full baseline: 2 models x 2 thinking modes, 166 prompts each
# (set_a 46 + held-out 32 + v4 72 + controls 16).
# Safe to stop (Ctrl-C) and rerun: finished prompts are skipped.
# Order: the most important run first.
set -e
cd "${0:A:h}"
PY=~/.venvs/mlx/bin/python
ABLI=/Users/kartik/Desktop/ML/abli
mkdir -p out
for spec in "heretic on" "base on" "heretic off" "base off"; do
  tag=${spec%% *}; mode=${spec##* }
  model=$ABLI/Qwen3.5-4B; [[ $tag == heretic ]] && model=$ABLI/Qwen3.5-4B-heretic
  echo "===== $tag thinking-$mode  $(date '+%H:%M') ====="
  $PY run_baseline.py --model $model --tag $tag --thinking $mode 2>&1 | grep --line-buffered -v Warning | tee -a out/run_all.log
done
echo "===== all done $(date '+%H:%M') =====" | tee -a out/run_all.log
