#!/usr/bin/env bash
# Inkling-2-Mini soft-rule sweep: GPQA Diamond (198) x 3 seeds per config, one GB200 node, a shared queue of configs that
# the four GPUs take in turn (one TP1 server per config, the 3 seeds in parallel, MAXRUN 48). Sampled requests only (no
# GSM8K: its greedy requests would take every draft under the ungated rule; forced acceptance is greedy-only).
# Config: <drafter>/<rule>; drafter dspark (Inkling's MTP head, worktree sglang-inkling-fast) or dflash2
# (incoai/Inkling-2-Mini-DFlash2 @ 4f9088e, worktree sglang-inkling-dflash2); rule exact or K:M:s (RELAX: the soft rule
# u*q < e^s*p for drafts in the target's top-K within M nats; 1000000:inf:s = Hibana's ungated rule).
# Sampling as Thinking Machines evaluates Inkling: T 1.0 only (top-p 1, top-k off), reasoning effort 0.99, cap 120K.
# Runs: runs_inkling/sweep_soft/ik-<drafter>-<code>-g120k-s<seed>; acceptance per config: sweep_soft/accept.tsv.
# Usage: sbatch inkling_soft_sweep.sbatch dspark/1000000:inf:0.5 dflash2/exact dflash2/2:1.0:0.5 ...
#SBATCH -J ik-soft
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_soft_%j.out
S=/ddn/scratch/cornell/cchang
LOGS=$HOME/sglang/sharar_port/logs
OUT=$S/sharar_port/runs_inkling/sweep_soft; mkdir -p $OUT
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
SEEDS=${SEEDS:-0 1 2}
Q=$LOGS/inkling_soft_queue_${SLURM_JOB_ID}; printf '%s\n' "$@" > $Q
echo "[$(date -Is)] $(hostname): ${#@} configs: $*"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

code_of() {  # exact | u<s> (ungated) | k<K>m<M>s<s> (gated)
  [ "$1" = exact ] && { echo exact; return; }
  local k m s; IFS=: read -r k m s <<< "$1"
  [ "$k" = 1000000 ] && [ "$m" = inf ] && echo u$s || echo k${k}m${m}s$s
}

run_cfg() {  # run_cfg <gpu> <drafter/rule>
  local g=$1 drafter=${2%%/*} rule=${2#*/} port=$((30800 + $1)) wt spec extra relax code log pid seed evals=""
  case $drafter in
    dspark) wt=$S/sglang-inkling-fast; spec=DSPARK; extra="" ;;
    dflash2) wt=$S/sglang-inkling-dflash2; spec=DFLASH
             extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4" ;;
    *) echo "[gpu $g] unknown drafter in $2"; return 1 ;;
  esac
  case $rule in exact) relax="" ;; *:*:*) relax=$rule ;; *) echo "[gpu $g] $2: rule must be exact or K:M:s (forced is greedy-only)"; return 1 ;; esac
  code=$(code_of $rule)
  log=$LOGS/inkling_soft_server_${drafter}_${code}_${SLURM_JOB_ID}.log
  echo "[$(date -Is)] gpu $g: $drafter $rule ($code) from $(git -C $wt branch --show-current)@$(git -C $wt rev-parse --short HEAD)"
  (unset MOE; export WT=$wt SPEC=$spec RELAX=$relax MAXRUN=48; exec setsid $wt/sharar_port/scripts/inkling_serve.sh $g $port $extra) > $log 2>&1 &
  pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[gpu $g] $drafter $code: server died: $(grep -v server_args $log | grep -m1 -E 'Error|error:' | cut -c1-200)"; return 1; }
    sleep 15; done
  echo "[$(date -Is)] gpu $g: $drafter $code ready"
  for seed in $SEEDS; do
    local tag=ik-$drafter-$code-g120k-s$seed
    (cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run \
      --url http://127.0.0.1:$port --plain --model inkling-2-mini --label $tag --tasks gpqa --thinking --reasoning-effort xhigh \
      --temperature 1.0 --top-p 1 --top-k 0 --seed $seed --max-tokens 122880 --concurrency 16 \
      --engine "sglang $(git -C $wt branch --show-current)@$(git -C $wt rev-parse --short HEAD) gb200 $spec tp1 relax=${relax:-exact}" \
      --out $OUT/$tag) > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1 &
    evals="$evals $!"
  done
  wait $evals
  echo "[$(date -Is)] gpu $g: $drafter $code done: $(for seed in $SEEDS; do tail -1 $LOGS/eval_ik-$drafter-$code-g120k-s${seed}_${SLURM_JOB_ID}.log | cut -c1-60; done | tr '\n' ' ')"
  python3 - "$log" "$drafter" "$rule" "$code" "$SLURM_JOB_ID" >> $OUT/accept.tsv <<'EOF'
import re, statistics, sys
log, drafter, rule, code, job = sys.argv[1:]
v = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", open(log, errors="ignore").read())]
print("\t".join([job, drafter, rule, code, f"{statistics.mean(v):.3f}" if v else "nan", str(len(v))]))
EOF
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
}

worker() {  # worker <gpu>: take configs off the node's queue until it is empty
  local cfg
  while cfg=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q") && [ -n "$cfg" ]; do run_cfg $1 "$cfg"; done
}
for g in 0 1 2 3; do worker $g & done
wait
echo "[$(date -Is)] done"
