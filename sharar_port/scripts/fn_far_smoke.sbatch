#!/usr/bin/env bash
# Gate for the Flash-Next far-page runs (submit them with --dependency=afterok on this job): Flash-Next (3-bit QAD +
# sharing 4:12:64) with its DFlash2 draft, TP2 on both GPUs, one server at a time.
#   1. fastqadexact     RULER v2 64K, first 24 items, greedy: exact, far pages off (as the sweep's references ran)
#   2. fastqadexactpg8  the same items with 8 far pages: exact verification is lossless, so the scores must agree
#      (answers mostly identical; a near tie can flip under a different acceptance pattern), acceptance must rise
#   3. fastqadu0.5pg8   GPQA, first 8 questions, thinking at a 32K cap, sampled: the ungated soft rule with far pages
#      (the sampled path and the TP2 page-mass all-reduce), far pages must fire and every answer must come back
# Exits non-zero unless the math tests pass and all three phases hold; prints each phase's wall time (the far-page
# selection's cost on the sweep's budget).
#SBATCH -J fn-far-smoke
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 2:00:00
#SBATCH --no-requeue
#SBATCH -o /ddn/scratch/cornell/cchang/sglang-far-pages/sharar_port/logs/fn_far_smoke_%j.out
PORT_ROOT=/ddn/scratch/cornell/cchang/sglang-far-pages/sharar_port
export ENV_SH=$PORT_ROOT/scripts/env_gb200.sh PORT_ROOT
source $ENV_SH
EVAL=${EVAL:-/ddn/scratch/cornell/cchang/sharar-eval-fn}
export SHARAR_RESULTS=/ddn/scratch/cornell/cchang/sharar_results
COMMIT=$(git -C $PORT_ROOT rev-parse --short HEAD)$(git -C $PORT_ROOT diff --quiet || echo -dirty)
OUT=$PORT_ROOT/far_smoke_$SLURM_JOB_ID; mkdir -p $OUT
echo "[$(date -Is)] $(hostname) $(git -C $PORT_ROOT branch --show-current)@$COMMIT"
rc=0
(cd /tmp && PYTHONPATH=$(dirname $PORT_ROOT) python $PORT_ROOT/scripts/test_far_pages.py) 2>&1 | grep -v -i warn | tail -3
[ ${PIPESTATUS[0]} -eq 0 ] || rc=1
phase() {  # phase <arm> <ctx> <eval args...>: serve, evaluate into $OUT/<arm>, stop; prints accept and wall time
  local arm=$1 ctx=$2; shift 2
  local log=$PORT_ROOT/logs/far_smoke_${arm}_$SLURM_JOB_ID.log t0
  (export CTX=$ctx MAXRUN=8; exec setsid $PORT_ROOT/scripts/armfn.sh $arm 0,1 30100) > $log 2>&1 &
  local pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:30100/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "$arm: server died: $(grep -m2 -E 'Error|Traceback' $log | cut -c1-240)"; return 1; }; sleep 15; done
  t0=$(date +%s)
  (cd $EVAL && VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:30100 --plain --model qwen38-flashnext \
    --label far-smoke-$arm "$@" --concurrency 8 --engine "sglang draft-far-pages@$COMMIT gb200 $arm" --out $OUT/$arm) \
    > $PORT_ROOT/logs/far_smoke_eval_${arm}_$SLURM_JOB_ID.log 2>&1
  local erc=$? wall=$(( $(date +%s) - t0 ))
  local acc=$(grep -oE 'accept len: [0-9.]+' $log | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f", n ? s/n : 0}')
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
  while pgrep -g $pid > /dev/null; do sleep 2; done; sleep 10  # the scheduler and TP workers too: the next phase reuses the GPUs
  local far=$(grep 'DFLASH far pages: packed' $log | tail -1 | grep -oE 'packed [0-9]+ of [0-9]+' || echo none)
  echo "$acc" > $OUT/$arm.accept; echo "$far" > $OUT/$arm.far
  echo "$arm: eval rc $erc, ${wall}s, accept $acc, tracebacks $(grep -c Traceback $log), far pages: $far"
  [ $erc -eq 0 ] && [ "$(grep -c Traceback $log)" = 0 ]
}
phase fastqadexact 73728 --tasks ruler2-64k --limit 24 || rc=1
phase fastqadexactpg8 73728 --tasks ruler2-64k --limit 24 || rc=1
phase fastqadu0.5pg8 40960 --tasks gpqa --limit 8 --thinking --temperature 1.0 --seed 0 --max-tokens 32768 || rc=1
python3 - "$OUT" <<'EOF' || rc=1
import glob, json, sys
out = sys.argv[1]
def load(arm, task):
    return {x["id"]: x for f in glob.glob(f"{out}/{arm}/{task}/s*.json") for x in json.load(open(f))["items"]}
off, on = load("fastqadexact", "ruler2-64k"), load("fastqadexactpg8", "ruler2-64k")
same = sum(1 for k in off if k in on and off[k]["text_tail"] == on[k]["text_tail"] and off[k]["completion_tokens"] == on[k]["completion_tokens"])
s0 = sum(x["score"] for x in off.values()) / max(len(off), 1); s8 = sum(x["score"] for x in on.values()) / max(len(on), 1)
g = load("fastqadu0.5pg8", "gpqa")
print(f"RULER 64K exact: items {len(off)} / {len(on)}, identical answers {same}, score off {s0:.1f} / pages {s8:.1f}")
print(f"GPQA s0.5 + pages: {len(g)} answers, accuracy {100 * sum(x['correct'] for x in g.values()) / max(len(g), 1):.0f}%, "
      f"longest {max((x['completion_tokens'] for x in g.values()), default=0)} tokens")
a0, a8 = (float(open(f"{out}/{a}.accept").read() or 0) for a in ("fastqadexact", "fastqadexactpg8"))
fired = [open(f"{out}/{a}.far").read().strip() for a in ("fastqadexactpg8", "fastqadu0.5pg8")]
print(f"RULER accept off {a0:.3f} -> pages {a8:.3f}; far pages fired: {fired}")
ok = len(off) == len(on) == 24 and abs(s0 - s8) <= 5 and len(g) == 8 and a8 > a0 and all(f.startswith("packed") for f in fired)
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
EOF
echo "[$(date -Is)] done, rc=$rc"; exit $rc
