#!/usr/bin/env bash
# Gate for the gated-vs-ungated Flash-Next sweep (submit the sweep with --dependency=afterok on this job): for each new rule
# encoding, MTP ungated (fastqadmtpu0.5) and DFlash2 ungated (fastqadu0.5), one TP2 server of this checkout on the first 24
# GPQA questions (thinking on, T 1.0, top-p 0.95, top-k 20, 64K cap) through the pinned harness. Exits non-zero unless both
# answer all 24 with no server traceback and accept clearly more per verify round than exact did on GPQA (MTP 2.23,
# DFlash2 2.93 tokens; at least +0.2), which shows the relaxed rule is on.
#SBATCH -J fn-gate-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 2:00:00
#SBATCH --no-requeue
#SBATCH -o /ddn/scratch/cornell/cchang/sglang-fn-soft/sharar_port/logs/fn_gate_check_%j.out
PORT_ROOT=/ddn/scratch/cornell/cchang/sglang-fn-soft/sharar_port
export ENV_SH=$PORT_ROOT/scripts/env_gb200.sh PORT_ROOT
source $ENV_SH
EVAL=${EVAL:-/ddn/scratch/cornell/cchang/sharar-eval-fn}
export SHARAR_RESULTS=/ddn/scratch/cornell/cchang/sharar_results
export CTX=$(( (64 + 8) * 1024 )) MAXRUN=24
COMMIT=$(git -C $PORT_ROOT rev-parse --short HEAD)$(git -C $PORT_ROOT diff --quiet || echo -dirty)
OUT=$PORT_ROOT/gatecheck_$SLURM_JOB_ID; mkdir -p $OUT
echo "[$(date -Is)] $(hostname) $(git -C $PORT_ROOT branch --show-current)@$COMMIT, harness $(git -C $EVAL rev-parse --short HEAD)"
rc=0
for spec in "fastqadmtpu0.5 2.23" "fastqadu0.5 2.93"; do
  set -- $spec; arm=$1; exact=$2
  log=$PORT_ROOT/logs/gatecheck_${arm}_$SLURM_JOB_ID.log
  setsid $PORT_ROOT/scripts/armfn.sh $arm 0,1 30100 > $log 2>&1 &
  pid=$!
  up=1
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:30100/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { up=0; break; }; sleep 15; done
  if [ $up = 0 ]; then echo "$arm: server died: $(grep -m2 -E 'Error|Traceback' $log | cut -c1-200)"; rc=1; continue; fi
  echo "[$(date -Is)] $arm: ready"
  tag=fn-gatecheck-$arm-s0
  (cd $EVAL && VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:30100 --plain --model qwen38-flashnext \
    --label $tag --tasks gpqa --limit 24 --thinking --temperature 1.0 --seed 0 --max-tokens 65536 \
    --concurrency 24 --engine "sglang sharar-port@$COMMIT gb200 $arm gatecheck" --out $OUT/$tag) \
    > $PORT_ROOT/logs/eval_gatecheck_${arm}_$SLURM_JOB_ID.log 2>&1
  acc=$(grep -oE 'accept len: [0-9.]+' $log | awk '{s+=$3; n++} END {printf "%.3f", n ? s/n : 0}')
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
  res=$(python3 - "$OUT/$tag" <<'EOF'
import glob, json, sys
xs = [x for f in glob.glob(f"{sys.argv[1]}/gpqa/s*.json") for x in json.load(open(f))["items"]]
print(f"n={len(xs)} accuracy {100 * sum(x['correct'] for x in xs) / max(len(xs), 1):.1f}% capped {sum(bool(x.get('capped')) for x in xs)}")
EOF
)
  st=$PORT_ROOT/results/stats_fn-${arm}_30100.json  # serve.sh's relaxed stats: the rule key each request ran under
  [ -f $st ] && echo "$arm: rule keys in the server's stats: $(python3 -c "import json, sys; print(', '.join(json.load(open(sys.argv[1]))['rules']))" $st 2>&1 | cut -c1-200)"
  errs=$(grep -c Traceback $log)
  verdict=$(python3 -c "print('PASS' if $acc >= $exact + 0.2 and $errs == 0 and 'n=24 ' in '$res' else 'FAIL')")
  echo "$arm: $res, accept $acc (exact on GPQA $exact), server tracebacks $errs -> $verdict"
  [ $verdict = PASS ] || rc=1
done
echo "[$(date -Is)] done, rc=$rc"; exit $rc
