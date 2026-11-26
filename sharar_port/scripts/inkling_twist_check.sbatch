#!/usr/bin/env bash
# Gate for the pre-softmax twist sweep (sharar #373; submit the sweep with --dependency=afterok on this job): the relaxed-rule
# tests on a GPU (the soft rule's and the twist's law through the real chain kernel), then per drafter an exact server and a
# TWIST=1 RELAX=3:2.0:2 server on the first 40 GPQA questions (T 1.0, top-p 1, top-k 0, reasoning effort low, 32K tokens). Exits non-zero
# unless every test passes, both servers of a pair answer, and the twist server accepts more per verify round than exact.
#SBATCH -J ik-twist-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 1:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_twist_check_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
OUT=$S/sharar_port/twist_check_$SLURM_JOB_ID; mkdir -p $OUT
ENV=$S/envs/sglang-main  # the serve script's toolchain: the GPU tests JIT-build kernels too (ninja, nvcc)
export CUDA_HOME=$ENV/lib/python3.12/site-packages/nvidia/cu13 XDG_CACHE_HOME=$S/cache TRITON_CACHE_DIR=$S/triton_cache TORCH_EXTENSIONS_DIR=$S/torch_extensions
export PATH=$ENV/bin:$CUDA_HOME/bin:$PATH
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
rc=0
for t in test_relaxed_soft.py test_relaxed_twist.py; do
  echo "== $t"
  (cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$WT/python $S/envs/sglang-main/bin/python $WT/sharar_port/scripts/$t) 2>&1 | grep -v -i -E "warn|raw_cnt" | tail -12
  [ ${PIPESTATUS[0]} -eq 0 ] || rc=1
done
serve() {  # serve <gpu> <port> <drafter> <relax or -> <log>
  local spec=DSPARK extra=""
  [ $3 = dflash2 ] && spec=DFLASH extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4"
  (unset RELAX MOE TRUNK TRUNK_CHECK TWIST; export WT SPEC=$spec MAXRUN=16; [ "$4" != - ] && export RELAX=$4 TWIST=1
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2 $extra) > $5 2>&1 &
  echo $!
}
accept() { grep -oE 'accept len: [0-9.]+' $1 | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f", n ? s/n : 0}'; }
for d in dspark dflash2; do
  l0=$LOGS/inkling_twist_check_server_${d}_exact_$SLURM_JOB_ID.log; l1=$LOGS/inkling_twist_check_server_${d}_twist_$SLURM_JOB_ID.log
  p0=$(serve 0 31900 $d - $l0); p1=$(serve 1 31901 $d 3:2.0:2 $l1)
  ready=1
  for port in 31900 31901; do
    until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
      if ! kill -0 $p0 2>/dev/null || ! kill -0 $p1 2>/dev/null; then ready=0; break 2; fi
      sleep 15; done; done
  if [ $ready = 0 ]; then echo "$d: a server died: $(grep -h -m2 -E 'Error|Traceback' $l0 $l1 | cut -c1-200)"; rc=1; kill -TERM -- -$p0 -$p1 2>/dev/null; wait; continue; fi
  grep -h -m1 "^inkling_serve:" $l0 $l1 | cut -c1-220
  evals=()
  for pair in "31900 exact" "31901 twist"; do set -- $pair
    (cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$1 --plain \
      --model inkling-2-mini --label twistcheck-$d-$2 --tasks gpqa --limit 40 --thinking --reasoning-effort low --temperature 1.0 --top-p 1 --top-k 0 \
      --seed 0 --max-tokens 32768 --concurrency 16 --engine "twist check $d $2" --out $OUT/$d-$2) > $LOGS/inkling_twist_check_eval_${d}_$2_$SLURM_JOB_ID.log 2>&1 &
    evals+=($!)
  done
  wait "${evals[@]}"
  a0=$(accept $l0); a1=$(accept $l1)
  kill -TERM -- -$p0 -$p1 2>/dev/null; wait $p0 $p1 2>/dev/null
  res=$(python3 - "$OUT" "$d" <<'EOF'
import glob, json, sys
out, d = sys.argv[1:]
for arm in ("exact", "twist"):
    xs = [x for f in glob.glob(f"{out}/{d}-{arm}/gpqa/s*.json") for x in json.load(open(f))["items"]]
    print(f"{arm} n={len(xs)} accuracy {100 * sum(x['correct'] for x in xs) / max(len(xs), 1):.1f}%", end=" | ")
EOF
)
  errs=$(grep -c Traceback $l0 $l1 | awk -F: '{s+=$2} END {print s}')
  verdict=$(python3 -c "print('PASS' if $a1 >= $a0 + 0.02 and $errs == 0 and '$res'.count('n=40 ') == 2 else 'FAIL')")
  echo "$d: $res accept exact $a0, twist 3:2.0 s=2 $a1, server errors $errs -> $verdict"
  [ $verdict = PASS ] || rc=1
done
echo "[$(date -Is)] done, rc=$rc"; exit $rc
