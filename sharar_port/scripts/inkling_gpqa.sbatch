#!/usr/bin/env bash
# Inkling-2-Mini GPQA Diamond with DSpark on one GB200 node: one TP1 server a GPU (inkling_serve.sh, the setup verified
# on the debug node), one seed each on GPUs 0-2, GSM8K 100 on GPU 3. Sampling as Thinking Machines evaluates Inkling:
# temperature 1.0 only (generation_config: no top-p / top-k), reasoning effort 0.99 (xhigh); cap 120K in the 131,072
# context. Usage: sbatch inkling_gpqa.sbatch   Env: SPEC (DSPARK, or none for plain decode), SEEDS ("0 1 2")
#SBATCH -J inkling-gpqa
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_gpqa_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-main
SERVE=$WT/sharar_port/scripts/inkling_serve.sh
LOGS=$HOME/sglang/sharar_port/logs
RUNS=$S/sharar_port/runs_inkling; mkdir -p $RUNS
SPEC=${SPEC:-DSPARK}; export SPEC
spec_tag=$(echo $SPEC | tr A-Z a-z)
COMMIT=$(git -C $WT rev-parse --short HEAD)
echo "[$(date -Is)] node $(hostname); GPUs before anything starts:"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

serve() {  # serve <gpu> <port>: start a server, wait for it; prints its pid
  local log=$LOGS/inkling_gpqa_server_g$1_${SLURM_JOB_ID}.log
  setsid $SERVE $1 $2 > $log 2>&1 &
  local pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$2/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[gpu $1] server died: $(grep -m1 -E 'Error|error:' $log | cut -c1-200)" >&2; return 1; }
    sleep 15; done
  echo $pid
}

g=0
for seed in ${SEEDS:-0 1 2}; do
  ( port=$((30600 + g)); pid=$(serve $g $port) || exit 1
    echo "[$(date -Is)] gpu $g ready (seed $seed)"
    tag=ik-$spec_tag-g120k-s$seed
    (cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run \
      --url http://127.0.0.1:$port --plain --model inkling-2-mini --label $tag --tasks gpqa --thinking --reasoning-effort xhigh \
      --temperature 1.0 --top-p 1 --top-k 0 --seed $seed --max-tokens 122880 --concurrency 16 \
      --engine "sglang main+#51926+sharar-port@$COMMIT gb200 $SPEC tp1" --out $RUNS/$tag) > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1
    echo "[$(date -Is)] $tag rc=$? $(tail -2 $LOGS/eval_${tag}_${SLURM_JOB_ID}.log | tr '\n' ' ' | cut -c1-220)"
    grep -oE "accept len: [0-9.]+" $LOGS/inkling_gpqa_server_g${g}_${SLURM_JOB_ID}.log | tail -1
    kill -TERM -- -$pid 2>/dev/null ) &
  g=$((g + 1))
done
( port=30603; pid=$(serve 3 $port) || exit 1
  echo "[$(date -Is)] gpu 3 ready (GSM8K)"
  HF_HUB=$S/hf_home/hub $S/envs/sglang-sharar/bin/python -I $HOME/sglang/sharar_port/scripts/gsm8k_quick.py \
    http://127.0.0.1:$port 100 $HOME/sglang/sharar_port/results/gsm8k_inkling_${spec_tag}_${SLURM_JOB_ID}.json
  kill -TERM -- -$pid 2>/dev/null ) &
wait
echo "[$(date -Is)] done"
