#!/usr/bin/env bash
# Inkling-2-Mini relaxed verification and expert sharing, alone and together: one GB200 node, a shared queue of units the
# four GPUs take in turn (each unit: one TP1 server at 16 live requests, one seed). All arms run this worktree
# (sglang-inkling-moe: the sharing fixes, the relaxed acceptance, the DFlash2 patch), so they differ only in their settings.
# Unit: <drafter>/<relax>/<moe>/<seed>; drafter dspark or dflash2; relax exact or K:M:s (sampled requests only: forced
# acceptance is greedy-only); moe none or keep:per_request:budget. Sampling as Thinking Machines evaluates Inkling:
# T 1.0 only, reasoning effort 0.99.
# TRUNK=fp8 (job-wide): sharar's FP8 trunk on every unit's target (the attention projections), tags -fp8 after the moe code.
# TWIST=1 (job-wide): a gated K:M:s is the pre-softmax twist (sharar #373: exact verification against softmax(z + s*1[gate]))
# instead of the soft coin; relax code w<K>m<M>s<s>, accept.tsv relax K:M:s+twist.
# Runs: runs_inkling/sweep_combo_<task>/ik-<drafter>-<relax code>-<moe code>[-fp8]-<task>-g<cap>k-s<seed>; acceptance per run:
# sweep_combo_<task>/accept.tsv (job, drafter, relax, moe, seed, mean accept length, log lines, trunk).
# Usage: TASK=lcb_v6_2408_2505 MAXTOK=262144 CTX=270336 sbatch inkling_combo_sweep.sbatch dspark/3:2.0:0.5/4:12:48/0 ...
#SBATCH -J ik-combo
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH --no-requeue
#SBATCH -o /ddn/scratch/cornell/cchang/sglang-inkling-far-pages/sharar_port/logs/inkling_combo_%j.out
S=/ddn/scratch/cornell/cchang
WT=${WT:-$S/sglang-inkling-far-pages}
EVAL=${EVAL:-$S/sharar-eval}  # the harness checkout (pin it: a worktree at the references' commit)
# PAGES=n (job-wide, or a unit's fifth field drafter/relax/moe/seed/pages): n far pages a DFlash2 draft reads (dflash_far_pages.py, sharar #336) with the compact draft cache at
# its 2048-token window; tags -pg<n> after the trunk. TASK=ruler2-*: RULER v2, greedy, thinking off (reasoning effort
# none), the first LIMIT items, one run a unit (seed 0 untagged, seed n > 0 a replicate tagged -r<n>). SAVE_TEXT=1 keeps
# every whole generation. Relaxed units count their relaxed accepts in $LOGS/relaxed_stats_<tag>_<job>.json.
PAGES_ARM=${PAGES:-0}; LIMIT=${LIMIT:-240}
LOGS=$WT/sharar_port/logs; mkdir -p $LOGS  # this worktree's, not the shared ~/sglang
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
TASK=${TASK:-lcb_v6_2408_2505}
MAXTOK=${MAXTOK:-262144}; CAPK=$((MAXTOK / 1024)); export CTX=${CTX:-270336}  # the servers read CTX
[ $CTX -ge $((MAXTOK + 8192)) ] || { echo "context $CTX too small for max_tokens $MAXTOK plus a prompt"; exit 1; }
OUT=$S/sharar_port/runs_inkling/sweep_combo_$TASK; mkdir -p $OUT
TRUNK_ARM=${TRUNK:-bf16}; case $TRUNK_ARM in bf16|fp8) ;; *) echo "TRUNK=$TRUNK_ARM: bf16 or fp8"; exit 1 ;; esac
TWIST_ARM=${TWIST:-0}; case $TWIST_ARM in 0|1) ;; *) echo "TWIST=$TWIST_ARM: 0 or 1"; exit 1 ;; esac
Q=$LOGS/inkling_combo_queue_${SLURM_JOB_ID}; printf '%s\n' "$@" > $Q
echo "[$(date -Is)] $(hostname) task $TASK max_tokens $MAXTOK context $CTX trunk $TRUNK_ARM twist $TWIST_ARM pages $PAGES_ARM eval $(git -C $EVAL rev-parse --short HEAD): ${#@} units: $*"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

relax_code() {  # exact | u<s> (ungated) | k<K>m<M>s<s> (gated)
  [ "$1" = exact ] && { echo exact; return; }
  local k m s; IFS=: read -r k m s <<< "$1"
  [ "$k" = 1000000 ] && [ "$m" = inf ] && echo u$s || echo $([ $TWIST_ARM = 1 ] && echo w || echo k)${k}m${m}s$s
}

run_unit() {  # run_unit <gpu> <drafter/relax/moe/seed>
  local g=$1 drafter relax moe seed upages pages spec extra pid log tag rev port=$((31400 + $1))
  IFS=/ read -r drafter relax moe seed upages <<< "$2"
  pages=${upages:-$PAGES_ARM}  # a unit's fifth field, if any, overrides the job's PAGES
  case $drafter in
    dspark) spec=DSPARK; extra="" ;;
    dflash2) spec=DFLASH; extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4"
             [ $pages -gt 0 ] && extra="$extra --speculative-draft-window-size 2048" ;;
    *) echo "[gpu $g] unknown drafter in $2"; return 1 ;;
  esac
  case $relax in exact|*:*:*) ;; *) echo "[gpu $g] $2: relax must be exact or K:M:s"; return 1 ;; esac
  case $moe in none|*:*:*) ;; *) echo "[gpu $g] $2: moe must be none or keep:per_request:budget"; return 1 ;; esac
  [ $pages -gt 0 ] && [ $drafter != dflash2 ] && { echo "[gpu $g] $2: far pages need the DFlash2 draft"; return 1; }
  tag=ik-$drafter-$(relax_code $relax)-$([ $moe = none ] && echo noshare || echo m${moe//:/_})$([ $TRUNK_ARM = fp8 ] && echo -fp8)$([ $pages -gt 0 ] && echo -pg$pages)-$TASK-g${CAPK}k-s$seed
  local MODE=(--thinking --reasoning-effort xhigh --temperature 1.0 --top-p 1 --top-k 0 --seed $seed --max-tokens $MAXTOK)
  [[ $TASK == ruler2* ]] && { tag=${tag%-g${CAPK}k-s$seed}-l$LIMIT$([ $seed = 0 ] || echo -r$seed); MODE=(--reasoning-effort none --limit $LIMIT); }
  log=$LOGS/inkling_combo_server_${tag}_${SLURM_JOB_ID}.log
  rev="$(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
  echo "[$(date -Is)] gpu $g: $tag ($rev)"
  (unset RELAX MOE TRUNK TRUNK_CHECK TWIST SGLANG_DFLASH_DRAFT_PAGES SGLANG_DFLASH_RELAXED_STATS; export WT SPEC=$spec MAXRUN=16
   [ $relax != exact ] && export SGLANG_DFLASH_RELAXED_STATS=$LOGS/relaxed_stats_${tag}_${SLURM_JOB_ID}.json
   [ $pages -gt 0 ] && export SGLANG_DFLASH_DRAFT_PAGES=$pages
   [ $relax != exact ] && export RELAX=$relax; [ $moe != none ] && export MOE=$moe; [ $TRUNK_ARM = fp8 ] && export TRUNK=fp8; [ $TWIST_ARM = 1 ] && [ $relax != exact ] && export TWIST=1
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $g $port $extra) > $log 2>&1 &
  pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[gpu $g] $tag: server died: $(grep -v server_args $log | grep -m1 -E 'Error|error:' | cut -c1-200)"; return 1; }
    sleep 15; done
  echo "[$(date -Is)] gpu $g: $tag ready: $(grep -m1 '^inkling_serve:' $log | grep -oE 'SGLANG_SHARAR_MOE=[^ ]+ RELAXED=[^ ]+') $(grep -m1 '^inkling_serve:' $log | grep -oE 'trunk=[^ ]+ twist=[^ ]+')"
  (cd $EVAL && SHARAR_RESULTS=$S/sharar_results SHARAR_SAVE_TEXT_DIR=${SAVE_TEXT:+$OUT/texts/$tag} VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run \
    --url http://127.0.0.1:$port --plain --model inkling-2-mini --label $tag --tasks $TASK "${MODE[@]}" --concurrency 16 \
    --engine "sglang $rev gb200 $spec tp1 relax=$relax$([ $TWIST_ARM = 1 ] && echo +twist) moe=$moe trunk=$TRUNK_ARM pages=$pages batch=16" --out $OUT/$tag) > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1
  echo "[$(date -Is)] gpu $g: $tag rc=$? $(tail -1 $LOGS/eval_${tag}_${SLURM_JOB_ID}.log | cut -c1-80)"
  python3 - "$log" "$drafter" "$relax$([ $TWIST_ARM = 1 ] && [ $relax != exact ] && echo +twist)" "$moe" "$seed" "$SLURM_JOB_ID" "$TRUNK_ARM" >> $OUT/accept.tsv <<'EOF'
import re, statistics, sys
log, drafter, relax, moe, seed, job, trunk = sys.argv[1:]
v = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", open(log, errors="ignore").read())]
print("\t".join([job, drafter, relax, moe, seed, f"{statistics.mean(v):.3f}" if v else "nan", str(len(v)), trunk]))
EOF
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
}

worker() {  # worker <gpu>: take units off the node's queue until it is empty
  local unit
  while unit=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q") && [ -n "$unit" ]; do run_unit $1 "$unit"; done
}
NGPU=$(nvidia-smi -L | wc -l)  # one worker per GPU the job holds (a 2-GPU test job too)
for g in $(seq 0 $((NGPU - 1))); do worker $g & done
wait
echo "[$(date -Is)] done"
