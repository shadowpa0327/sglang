#!/usr/bin/env bash
# Is expert sharing triggered at the intended strength in the sweep's setup? Three DSpark servers at 16 live requests with
# the runtime counter on (SGLANG_SHARAR_MOE_STATS=1: experts each call used vs its rows' own top 8, counted on the GPU so
# CUDA-graph replays count), full GPQA Diamond seed 0, cap 120K as the sweep: the sweep's most aggressive 2:6:24, the
# positive control 1:2:8 (offline replay: ~36 experts a call, 74% of routing weight kept), and the no-op 4:64:128.
#SBATCH -J ik-moe-verify
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=108
#SBATCH -t 2:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_moe_verify_%j.out
S=/ddn/scratch/cornell/cchang; WT=$S/sglang-inkling-moe; LOGS=$HOME/sglang/sharar_port/logs
OUT=$S/sharar_port/runs_inkling/_verify_sharing; mkdir -p $OUT
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)"
one() {  # one <gpu> <moe>
  local g=$1 moe=$2 port=$((31300 + $1)) tag=ik-dspark-m${2//:/_}-b16-g120k-s0-verify log=$LOGS/inkling_moe_verify_server_g$1_$SLURM_JOB_ID.log
  (unset RELAX; export WT SPEC=DSPARK MOE=$moe MAXRUN=16 SGLANG_SHARAR_MOE_STATS=1; exec setsid $WT/sharar_port/scripts/inkling_serve.sh $g $port) > $log 2>&1 &
  local pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[$moe] server died"; return 1; }; sleep 15; done
  (cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$port \
    --plain --model inkling-2-mini --label $tag --tasks gpqa --thinking --reasoning-effort xhigh --temperature 1.0 --top-p 1 --top-k 0 \
    --seed 0 --max-tokens 122880 --concurrency 16 --engine "sglang verify gb200 DSPARK tp1 moe=$moe batch=16 stats" --out $OUT/$tag) \
    > $LOGS/eval_${tag}_$SLURM_JOB_ID.log 2>&1
  sleep 65  # one more counter line after the last request
  echo "== MOE $moe: $(tail -1 $LOGS/eval_${tag}_$SLURM_JOB_ID.log | cut -c1-90)"
  echo "   $(grep 'sharar MoE stats' $log | tail -1 | grep -oE 'sharar MoE stats: .*')"
  echo "   accept len $(grep -oE 'accept len: [0-9.]+' $log | awk '{s+=$3; n++} END {if (n) printf "%.2f", s/n}'); prefill-capture sharing notes: $(sed -n '/Capture target prefill CUDA graph begin/,/Capture target prefill CUDA graph end/p' $log | grep -c 'expert sharing in decode')"
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
}
one 0 2:6:24 & one 1 1:2:8 & one 2 4:64:128 &
wait
echo "[$(date -Is)] done"
