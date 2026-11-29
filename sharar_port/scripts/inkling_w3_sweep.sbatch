#!/usr/bin/env bash
# Inkling-2-Mini on Hibana's W3 checkpoint (yemara/Inkling-2-Mini-hibana-w3) against the release checkpoint: one GB200 node,
# a shared queue of units the four GPUs take in turn (each unit: one TP1 server at 16 live requests, one seed). Every
# arm runs this worktree (sglang-inkling-w3), so the arms differ only in their settings.
# Unit: <drafter>/<relax>/<moe>/<seed>/<w3>/<task>; drafter dspark or dflash2; relax exact or K:M:s; moe none or
# keep:per_request:budget; w3 none (the release: NVFP4 / MXFP8 experts, BF16 attention), all (3-bit experts at every
# call, 3-bit attention in decode / verify), experts or attn; task gpqa or lcb_v6_2408_2505. Sampling as Thinking
# Machines evaluates Inkling: T 1.0 only (top-p 1, top-k 0), reasoning effort xhigh (0.99). Harness: sharar-eval-ik
# (the tree of the earlier Inkling GPQA / LCB references).
# Runs: runs_inkling/sweep_w3_<task>/ik-<drafter>-<relax code>-<moe code>-<w3 code>-<task>-g<cap>k-s<seed>; acceptance
# per run: sweep_w3_<task>/accept.tsv (job, drafter, relax, moe, seed, mean accept length, log lines, w3).
# Usage: MAXTOK=196608 CTX=262144 sbatch inkling_w3_sweep.sbatch dspark/exact/none/0/all/gpqa ...
#SBATCH -J ik-w3
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_w3_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-w3
EVAL=${EVAL:-$S/sharar-eval-ik}
W3DIR=${W3DIR:-$S/models/inkling2-mini-hibana-w3-97a6095}
LOGS=$HOME/sglang/sharar_port/logs
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
MAXTOK=${MAXTOK:-196608}; CAPK=$((MAXTOK / 1024)); export CTX=${CTX:-262144}  # the servers read CTX
[ $CTX -ge $((MAXTOK + 8192)) ] || { echo "context $CTX too small for max_tokens $MAXTOK plus a prompt"; exit 1; }
Q=$LOGS/inkling_w3_queue_${SLURM_JOB_ID}; printf '%s\n' "$@" > $Q
echo "[$(date -Is)] $(hostname) max_tokens $MAXTOK context $CTX W3 $W3DIR eval $(git -C $EVAL rev-parse --short HEAD)$(git -C $EVAL diff --quiet || echo -dirty): ${#@} units: $*"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

relax_code() {  # exact | u<s> (ungated) | k<K>m<M>s<s> (gated)
  [ "$1" = exact ] && { echo exact; return; }
  local k m s; IFS=: read -r k m s <<< "$1"
  [ "$k" = 1000000 ] && [ "$m" = inf ] && echo u$s || echo k${k}m${m}s$s
}

run_unit() {  # run_unit <gpu> <drafter/relax/moe/seed/w3/task>
  local g=$1 drafter relax moe seed w3 task spec extra pid log tag rev out w3code port=$((31500 + $1))
  IFS=/ read -r drafter relax moe seed w3 task <<< "$2"
  case $drafter in
    dspark) spec=DSPARK; extra="" ;;
    dflash2) spec=DFLASH; extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4" ;;
    *) echo "[gpu $g] unknown drafter in $2"; return 1 ;;
  esac
  case $relax in exact|*:*:*) ;; *) echo "[gpu $g] $2: relax must be exact or K:M:s"; return 1 ;; esac
  case $moe in none|*:*:*) ;; *) echo "[gpu $g] $2: moe must be none or keep:per_request:budget"; return 1 ;; esac
  case $w3 in none) w3code=bf16 ;; all) w3code=w3 ;; experts) w3code=w3exp ;; attn) w3code=w3attn ;;
    *) echo "[gpu $g] $2: w3 must be none, all, experts or attn"; return 1 ;; esac
  case $task in gpqa|lcb_v6_2408_2505) ;; *) echo "[gpu $g] $2: task must be gpqa or lcb_v6_2408_2505"; return 1 ;; esac
  [[ $seed =~ ^[0-9]+$ ]] || { echo "[gpu $g] $2: seed must be a number"; return 1; }
  out=$S/sharar_port/runs_inkling/sweep_w3_$task; mkdir -p $out
  tag=ik-$drafter-$(relax_code $relax)-$([ $moe = none ] && echo noshare || echo m${moe//:/_})-$w3code-$task-g${CAPK}k-s$seed
  [ -e $out/$tag ] && { echo "[gpu $g] $tag: $out/$tag exists, skipped"; return 1; }
  log=$LOGS/inkling_w3_server_${tag}_${SLURM_JOB_ID}.log
  rev="$(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
  echo "[$(date -Is)] gpu $g: $tag ($rev)"
  (unset RELAX MOE TRUNK TRUNK_CHECK TWIST W3 W3_PARTS W3_CHECK; export WT SPEC=$spec MAXRUN=16
   [ $relax != exact ] && export RELAX=$relax; [ $moe != none ] && export MOE=$moe
   [ $w3 != none ] && export W3=$W3DIR W3_PARTS=$w3
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $g $port $extra) > $log 2>&1 &
  pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[gpu $g] $tag: server died: $(grep -v server_args $log | grep -m1 -E 'Error|error:' | cut -c1-200)"; return 1; }
    sleep 15; done
  echo "[$(date -Is)] gpu $g: $tag ready: $(grep -m1 '^inkling_serve:' $log | grep -oE 'RELAXED=[^ ]+|SGLANG_SHARAR_MOE=[^ ]+|w3=[^ ]+' | tr '\n' ' ')$(grep -m1 -oE "sharar W3 \(Inkling\): \{'attention_matrices': [0-9]+, 'expert_layers': [0-9]+" $log)"
  (cd $EVAL && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run \
    --url http://127.0.0.1:$port --plain --model inkling-2-mini --label $tag --tasks $task --thinking --reasoning-effort xhigh \
    --temperature 1.0 --top-p 1 --top-k 0 --seed $seed --max-tokens $MAXTOK --concurrency 16 \
    --engine "sglang $rev gb200 $spec tp1 relax=$relax moe=$moe w3=$w3 batch=16" --out $out/$tag) > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1
  echo "[$(date -Is)] gpu $g: $tag rc=$? $(tail -1 $LOGS/eval_${tag}_${SLURM_JOB_ID}.log | cut -c1-80)"
  python3 - "$log" "$drafter" "$relax" "$moe" "$seed" "$SLURM_JOB_ID" "$w3" >> $out/accept.tsv <<'EOF'
import re, statistics, sys
log, drafter, relax, moe, seed, job, w3 = sys.argv[1:]
v = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", open(log, errors="ignore").read())]
print("\t".join([job, drafter, relax, moe, seed, f"{statistics.mean(v):.3f}" if v else "nan", str(len(v)), w3]))
EOF
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
}

worker() {  # worker <gpu>: take units off the node's queue until it is empty
  local unit
  while unit=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q") && [ -n "$unit" ]; do run_unit $1 "$unit"; done
}
# one worker per visible GPU (a 2-GPU test-queue job runs two)
for g in $(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 ))); do worker $g & done
wait
echo "[$(date -Is)] done"
