#!/usr/bin/env bash
# One-GPU test-queue check of Inkling-2-Mini + DSpark with the research features (this worktree): expert sharing (MOE)
# and relaxed acceptance (RELAX); the thinking probe, then a GPQA slice (LIMIT questions, seed 0, official sampling).
# Usage: MOE=4:16:48 RELAX=2:1.0 sbatch inkling_fast_debug.sbatch   EXTRA: more server args (e.g. the DFlash2 drafter), SPEC: DSPARK / DFLASH / none   Several configs side by side, one GPU each:
# CONFIGS="MOE=4:16:48 RELAX=2:1.0" sbatch --gres=gpu:2 inkling_fast_debug.sbatch  (configs comma-separated; - for off)
#SBATCH -J inkling-fast-dbg
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=36
#SBATCH -t 2:00:00
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_fast_debug_%j.out
S=/ddn/scratch/cornell/cchang
export WT=$(cd $(dirname $(readlink -f $0 2>/dev/null || echo $0))/../.. 2>/dev/null && pwd)
[ -d "$WT/python/sglang" ] || export WT=${WT_DEFAULT:-$S/sglang-inkling-fast}
LOGS=$HOME/sglang/sharar_port/logs
if [ -n "$CONFIGS" ]; then  # one run of this script a GPU, each with its own MOE / RELAX
  g=0; IFS=, read -ra cfgs <<< "$CONFIGS"
  for c in "${cfgs[@]}"; do
    (unset CONFIGS MOE RELAX; eval "export $(echo $c | sed 's/=-/=/g')"; GPU=$g PORT=$((30700 + g)) OUTSUF=-g$g bash $WT/sharar_port/scripts/inkling_fast_debug.sbatch) \
      > $LOGS/inkling_fast_debug_${SLURM_JOB_ID}-g$g.out 2>&1 &
    g=$((g + 1)); done
  wait; for f in $LOGS/inkling_fast_debug_${SLURM_JOB_ID}-g*.out; do echo "=== $f"; cat $f; done; exit; fi
port=${PORT:-30700}
tag=ik-$(echo ${SPEC:-DSPARK} | tr A-Z a-z)-m${MOE:-off}-r${RELAX:-off}; tag=${tag//:/_}
log=$LOGS/inkling_fast_debug_server_${SLURM_JOB_ID}${OUTSUF}.log
echo "[$(date -Is)] $(hostname) WT=$WT MOE=${MOE:-off} RELAX=${RELAX:-off}"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed -n "$((${GPU:-0} + 1))p"
setsid $WT/sharar_port/scripts/inkling_serve.sh ${GPU:-0} $port $EXTRA > $log 2>&1 &
pid=$!
until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
  kill -0 $pid 2>/dev/null || { echo "server died"; grep -v "Ignore import\|server_args=" $log | grep -E "Error|error|Traceback|File \"" | tail -20; exit 1; }; sleep 15; done
echo "[$(date -Is)] ready"; grep -E "sharar W3 attached|sharar MoE" $log | cut -c1-200
$S/envs/sglang-main/bin/python -I $S/tmp/inkling_probe.py http://127.0.0.1:$port
grep -E "expert sharing in|DSpark: sampled" $log | cut -c1-160 | sort -u | head -4
(cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$port \
  --plain --model inkling-2-mini --label $tag-dbg --tasks gpqa --limit ${LIMIT:-20} --thinking --reasoning-effort xhigh \
  --temperature 1.0 --top-p 1 --top-k 0 --seed 0 --max-tokens 122880 --concurrency 16 \
  --engine "sglang $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty) gb200 ${SPEC:-DSPARK} tp1 moe=${MOE:-off} relax=${RELAX:-off}" \
  --out $S/sharar_port/runs_inkling/_dev/$tag-dbg-$SLURM_JOB_ID$OUTSUF) 2>&1 | tr '\r' '\n' | grep -v "^\s*$" | tail -3
grep -oE "accept len: [0-9.]+" $log | tail -3
grep -E "Traceback|Error" $log | grep -v server_args | head -5
kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
echo "[$(date -Is)] done"
