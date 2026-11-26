#!/usr/bin/env bash
# Inkling-2-Mini greedy relaxed verification: GSM8K (1,319) and MMLU-Pro (1,400: the first 100 of each category) at
# temperature 0, one GB200 node, a shared queue of units the four GPUs take in turn (each unit: one TP1 server at 16 live
# requests, both tasks; greedy is deterministic, so no seeds). Greedy rows accept a draft equal to the target's argmax, or
# within its top K and M logits of the argmax (dflash_relaxed); the bonus stays the argmax. No expert sharing: the rule alone.
# Unit: <drafter>/<rule>/<mode>; drafter dspark or dflash2; rule exact or K:M; mode nothink (the tasks' own output caps:
# GSM8K 640, MMLU-Pro 4,096 tokens; reasoning effort none, Inkling's no-thinking: its template ignores enable_thinking) or think-<effort> (thinking on at that reasoning effort, THINK_MAXTOK tokens, default
# 32768). Runs: runs_inkling/sweep_greedy/ik-<drafter>-<exact|k<K>m<M>>-greedy-<mode>; acceptance per run:
# sweep_greedy/accept.tsv (job, drafter, rule, mode, mean accept length, log lines).
# Usage: sbatch inkling_greedy_sweep.sbatch dspark/exact/nothink dspark/3:2.0/nothink ...
#SBATCH -J ik-greedy
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_greedy_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
THINK_MAXTOK=${THINK_MAXTOK:-32768}
NOTHINK_MAXTOK=${NOTHINK_MAXTOK:-}  # nothink output cap for both tasks (unset: the tasks' own, 640 / 4,096); tags -c<cap/1024>k
EVAL=${EVAL:-$S/sharar-eval-effort}  # sharar-eval branch effort-none: --reasoning-effort none
OUT=$S/sharar_port/runs_inkling/sweep_greedy; mkdir -p $OUT
Q=$LOGS/inkling_greedy_queue_${SLURM_JOB_ID}; printf '%s\n' "$@" > $Q
echo "[$(date -Is)] $(hostname) greedy gsm8k,mmlupro, nothink cap ${NOTHINK_MAXTOK:-task defaults}: ${#@} units: $*"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

run_unit() {  # run_unit <gpu> <drafter/rule/mode>
  local g=$1 drafter rule mode spec extra pid log tag rev code think port=$((31600 + $1))
  IFS=/ read -r drafter rule mode <<< "$2"
  case $drafter in
    dspark) spec=DSPARK; extra="" ;;
    dflash2) spec=DFLASH; extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4" ;;
    *) echo "[gpu $g] unknown drafter in $2"; return 1 ;;
  esac
  case $rule in exact) code=exact ;; *:*) code=k${rule%%:*}m${rule##*:} ;; *) echo "[gpu $g] $2: rule must be exact or K:M"; return 1 ;; esac
  case $mode in
    nothink) think=(--reasoning-effort none ${NOTHINK_MAXTOK:+--max-tokens $NOTHINK_MAXTOK}) ;;
    think-low|think-medium|think-xhigh) think=(--thinking --reasoning-effort ${mode#think-} --max-tokens $THINK_MAXTOK) ;;
    *) echo "[gpu $g] $2: mode must be nothink or think-<low|medium|xhigh>"; return 1 ;;
  esac
  tag=ik-$drafter-$code-greedy-$mode$([ $mode = nothink ] && [ -n "$NOTHINK_MAXTOK" ] && echo -c$((NOTHINK_MAXTOK / 1024))k)
  log=$LOGS/inkling_greedy_server_${tag}_${SLURM_JOB_ID}.log
  rev="$(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
  echo "[$(date -Is)] gpu $g: $tag ($rev)"
  (unset RELAX MOE TRUNK TRUNK_CHECK; export WT SPEC=$spec MAXRUN=16
   [ $mode != nothink ] && export CTX=$((THINK_MAXTOK + 8192))
   [ $rule != exact ] && export RELAX=$rule
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $g $port $extra) > $log 2>&1 &
  pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[gpu $g] $tag: server died: $(grep -v server_args $log | grep -m1 -E 'Error|error:' | cut -c1-200)"; return 1; }
    sleep 15; done
  echo "[$(date -Is)] gpu $g: $tag ready: $(grep -m1 '^inkling_serve:' $log | grep -oE 'SGLANG_SHARAR_MOE=[^ ]+ RELAXED=[^ ]+')"
  (cd $EVAL && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run \
    --url http://127.0.0.1:$port --plain --model inkling-2-mini --label $tag --tasks gsm8k,mmlupro --temperature 0 "${think[@]}" \
    --concurrency 16 --engine "sglang $rev gb200 $spec tp1 relax=$rule greedy $mode batch=16" --out $OUT/$tag) > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1
  echo "[$(date -Is)] gpu $g: $tag rc=$? $(tail -1 $LOGS/eval_${tag}_${SLURM_JOB_ID}.log | cut -c1-80)"
  python3 - "$log" "$drafter" "$rule" "$mode" "$SLURM_JOB_ID" >> $OUT/accept.tsv <<'EOF'
import re, statistics, sys
log, drafter, rule, mode, job = sys.argv[1:]
v = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", open(log, errors="ignore").read())]
print("\t".join([job, drafter, rule, mode, f"{statistics.mean(v):.3f}" if v else "nan", str(len(v))]))
EOF
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
}

worker() {  # worker <gpu>: take units off the node's queue until it is empty
  local unit
  while unit=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q") && [ -n "$unit" ]; do run_unit $1 "$unit"; done
}
for g in 0 1 2 3; do worker $g & done
wait
echo "[$(date -Is)] done"
