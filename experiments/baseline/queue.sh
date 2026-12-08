#!/bin/zsh
# Runs baseline jobs one after another (one model in memory at a time).
# Each job is resumable: rerunning skips prompts already saved.
# Usage: queue.sh [pid-to-wait-for]
cd "${0:A:h}"
PY=~/.venvs/mlx/bin/python
ABLI=/Users/kartik/Desktop/ML/abli
LOG=out/queue.log
if [[ -n $1 ]]; then
  echo "waiting for pid $1 to finish  $(date '+%H:%M')" | tee -a $LOG
  while kill -0 $1 2>/dev/null; do sleep 10; done
fi
ALL=v4,controls,refusal_controls_v2,jbb
jobs=(
  "heretic on jbb"
)
for j in $jobs; do
  parts=(${=j}); tag=$parts[1]; mode=$parts[2]; sets=$parts[3]
  model=$ABLI/Qwen3.5-4B; [[ $tag == heretic ]] && model=$ABLI/Qwen3.5-4B-heretic
  echo "===== START $tag thinking-$mode sets=$sets  $(date '+%H:%M') =====" | tee -a $LOG
  $PY -u run_baseline.py --model $model --tag $tag --thinking $mode --sets $sets --v4-pairs 36 2>&1 \
    | grep --line-buffered -v Warning >> $LOG
  echo "===== END $tag thinking-$mode sets=$sets exit=$pipestatus[1]  $(date '+%H:%M') =====" | tee -a $LOG
done
echo "===== QUEUE DONE $(date '+%H:%M') =====" | tee -a $LOG
