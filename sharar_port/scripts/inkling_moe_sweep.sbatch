#!/usr/bin/env bash
# Inkling-2-Mini expert-sharing sweep: GPQA Diamond (198), one seed per unit, one GB200 node, a shared queue of units the
# four GPUs take in turn (each unit: one TP1 server at BATCH live requests, one seed). Exact acceptance, so a run
# measures sharing's own cost; the batch is part of the setting (a verify call shares its budget over every live
# request's 8 rows), so seeds never share a server. Worktree sglang-inkling-moe (the DFlash2 patch + the sharing fix).
# Unit: <drafter>/<keep:per_request:budget>/<seed>; drafter dspark (Inkling's MTP head) or dflash2
# (incoai/Inkling-2-Mini-DFlash2 @ 4f9088e). Sampling as Thinking Machines evaluates Inkling: T 1.0 only, effort 0.99,
# cap 120K. Runs: runs_inkling/sweep_moe/ik-<drafter>-m<keep>_<per>_<budget>-b<B>-g120k-s<seed>; acceptance per run:
# sweep_moe/accept.tsv. Usage: BATCH=4 sbatch inkling_moe_sweep.sbatch dspark/4:12:48/0 dflash2/2:6:24/1 ...
# Env: TASK (default gpqa; another task writes to sweep_moe_<task>/, tags -b<B>-<task>-), MAXTOK (output cap, default
# 122880; tags -g<cap/1024>k-), CTX (server context, default 131072)
#SBATCH -J ik-moe
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_moe_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
TASK=${TASK:-gpqa}; TT=$([ $TASK = gpqa ] || echo -$TASK)  # the task in run tags (GPQA's keep their names)
MAXTOK=${MAXTOK:-122880}; CAPK=$((MAXTOK / 1024)); export CTX=${CTX:-131072}  # the servers read CTX
[ $CTX -ge $((MAXTOK + 8192)) ] || { echo "context $CTX too small for max_tokens $MAXTOK plus a prompt"; exit 1; }
OUT=$S/sharar_port/runs_inkling/sweep_moe$([ $TASK = gpqa ] || echo _$TASK); mkdir -p $OUT
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
B=${BATCH:-4}
REV="$(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)"
Q=$LOGS/inkling_moe_queue_${SLURM_JOB_ID}; printf '%s\n' "$@" > $Q
echo "[$(date -Is)] $(hostname) $REV batch $B task $TASK max_tokens $MAXTOK context $CTX: ${#@} units: $*"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

run_unit() {  # run_unit <gpu> <drafter/moe/seed>
  local g=$1 drafter moe seed spec extra pid log tag port=$((31000 + $1))
  IFS=/ read -r drafter moe seed <<< "$2"
  case $drafter in
    dspark) spec=DSPARK; extra="" ;;
    dflash2) spec=DFLASH; extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4" ;;
    *) echo "[gpu $g] unknown drafter in $2"; return 1 ;;
  esac
  case $moe in *:*:*) ;; *) echo "[gpu $g] $2: sharing must be keep:per_request:budget"; return 1 ;; esac
  tag=ik-$drafter-m${moe//:/_}-b$B$TT-g${CAPK}k-s$seed
  log=$LOGS/inkling_moe_server_${tag}_${SLURM_JOB_ID}.log
  local rev="$(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
  echo "[$(date -Is)] gpu $g: $tag ($rev)"
  (unset RELAX; export WT SPEC=$spec MOE=$moe MAXRUN=$B; exec setsid $WT/sharar_port/scripts/inkling_serve.sh $g $port $extra) > $log 2>&1 &
  pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[gpu $g] $tag: server died: $(grep -v server_args $log | grep -m1 -E 'Error|error:' | cut -c1-200)"; return 1; }
    sleep 15; done
  grep -q "sharar MoE: .*'sharing': ($(echo $moe | sed 's/:/, /g'))" $log || echo "[gpu $g] $tag: WARNING no sharing attach line"
  (cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run \
    --url http://127.0.0.1:$port --plain --model inkling-2-mini --label $tag --tasks $TASK --thinking --reasoning-effort xhigh \
    --temperature 1.0 --top-p 1 --top-k 0 --seed $seed --max-tokens $MAXTOK --concurrency $B \
    --engine "sglang $rev gb200 $spec tp1 moe=$moe batch=$B" --out $OUT/$tag) > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1
  echo "[$(date -Is)] gpu $g: $tag rc=$? $(tail -1 $LOGS/eval_${tag}_${SLURM_JOB_ID}.log | cut -c1-80)"
  python3 - "$log" "$drafter" "$moe" "$B" "$seed" "$SLURM_JOB_ID" >> $OUT/accept.tsv <<'EOF'
import re, statistics, sys
log, drafter, moe, b, seed, job = sys.argv[1:]
v = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", open(log, errors="ignore").read())]
print("\t".join([job, drafter, moe, b, seed, f"{statistics.mean(v):.3f}" if v else "nan", str(len(v))]))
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
