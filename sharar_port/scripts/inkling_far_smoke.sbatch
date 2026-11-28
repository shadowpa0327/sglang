#!/usr/bin/env bash
# Gate for the Inkling far-page runs (submit them with --dependency=afterok on this job): Inkling-2-Mini with its DFlash2
# draft, one TP1 server per GPU.
#   round 1, side by side, RULER v2 64K, first 24 items, greedy, reasoning effort none:
#     GPU 0  exact, BF16 trunk, no sharing, far pages off (as the reused exact references ran)
#     GPU 1  the same with 8 far pages: exact verification is lossless, so the scores must agree and acceptance must rise
#   round 2, side by side, upstream Hibana's fast stack (FP8 trunk, sharing 4:12:48) with 8 far pages:
#     GPU 0  greedy K:M 2:0.5, RULER v2 64K, first 24 items (the greedy relaxed path)
#     GPU 1  sampled s = 0.25 gated 3:2.0, GPQA first 8, thinking xhigh at a 32K cap (the sampled path; pages fire once an
#            answer passes 10K tokens)
# Exits non-zero unless the math tests pass and every phase answers everything with no traceback, far pages fire in
# every pages phase and round 1's scores agree with pages raising acceptance. Prints each phase's wall time.
#SBATCH -J ik-far-smoke
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 2:00:00
#SBATCH --no-requeue
#SBATCH -o /ddn/scratch/cornell/cchang/sglang-inkling-far-pages/sharar_port/logs/inkling_far_smoke_%j.out
S=/ddn/scratch/cornell/cchang
export WT=$S/sglang-inkling-far-pages
LOGS=$WT/sharar_port/logs; mkdir -p $LOGS
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
RULER_EVAL=$S/sharar-eval-effort; GPQA_EVAL=$S/sharar-eval-ik
export SHARAR_RESULTS=$S/sharar_results
OUT=$WT/sharar_port/far_smoke_$SLURM_JOB_ID; mkdir -p $OUT
COMMIT=$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$COMMIT"
rc=0
(cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$WT/python $S/envs/sglang-main/bin/python $WT/sharar_port/scripts/test_far_pages.py) 2>&1 | grep -v -i warn | tail -2
[ ${PIPESTATUS[0]} -eq 0 ] || rc=1
serve() {  # serve <gpu> <port> <name> <pages> <relax or -> <moe or -> <trunk>: prints the server's pid
  local extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4"
  [ $4 -gt 0 ] && extra="$extra --speculative-draft-window-size 2048"
  (unset RELAX MOE TRUNK TRUNK_CHECK TWIST SGLANG_DFLASH_DRAFT_PAGES; export SPEC=DFLASH MAXRUN=8 CTX=131072
   [ $4 -gt 0 ] && export SGLANG_DFLASH_DRAFT_PAGES=$4; [ "$5" != - ] && export RELAX=$5; [ "$6" != - ] && export MOE=$6
   [ $7 = fp8 ] && export TRUNK=fp8
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2 $extra) > $LOGS/far_smoke_$3_$SLURM_JOB_ID.log 2>&1 &
  echo $!
}
ready() {  # ready <pid> <port> <name>
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$2/health)" = 200 ]; do
    kill -0 $1 2>/dev/null || { echo "$3: server died: $(grep -m2 -E 'Error|Traceback' $LOGS/far_smoke_$3_$SLURM_JOB_ID.log | cut -c1-240)"; return 1; }
    sleep 15; done
}
evaluate() {  # evaluate <port> <name> <harness> <args...>: runs in the background
  local port=$1 name=$2 harness=$3; shift 3
  (t0=$(date +%s); cd $harness && VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$port --plain \
     --model inkling-2-mini --label far-smoke-$name "$@" --concurrency 8 --engine "sglang inkling-far-pages@$COMMIT gb200 $name" \
     --out $OUT/$name > $LOGS/far_smoke_eval_${name}_$SLURM_JOB_ID.log 2>&1; echo "$? $(( $(date +%s) - t0 ))" > $OUT/$name.rc) &
}
summarize() {  # summarize <name>: acceptance and far-page activity from the server log
  local log=$LOGS/far_smoke_$1_$SLURM_JOB_ID.log
  grep -oE 'accept len: [0-9.]+' $log | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f", n ? s/n : 0}' > $OUT/$1.accept
  (grep 'DFLASH far pages: packed' $log | tail -1 | grep -oE 'packed [0-9]+ of [0-9]+' || echo none) > $OUT/$1.far
  grep -c Traceback $log > $OUT/$1.tb
  echo "$1: eval rc/seconds $(cat $OUT/$1.rc), accept $(cat $OUT/$1.accept), far pages $(cat $OUT/$1.far), tracebacks $(cat $OUT/$1.tb)"
}
RULER=(--tasks ruler2-64k --limit 24 --reasoning-effort none)
GPQA=(--tasks gpqa --limit 8 --thinking --reasoning-effort xhigh --temperature 1.0 --top-p 1 --top-k 0 --seed 0 --max-tokens 32768)
stop() {  # stop <pid...>: end the servers' process groups and wait until they are gone (the GPUs are reused next)
  for p in "$@"; do kill -TERM -- -$p 2>/dev/null; done
  for p in "$@"; do while pgrep -g $p > /dev/null; do sleep 2; done; done; sleep 10  # the whole group: scheduler too
}
round() {  # round <name0> <name1> <pid0> <pid1>
  ready $3 31800 $1 && ready $4 31801 $2 || return 1
}
p0=$(serve 0 31800 exact_off 0 - - bf16); p1=$(serve 1 31801 exact_pg8 8 - - bf16)
if round exact_off exact_pg8 $p0 $p1; then
  evaluate 31800 exact_off $RULER_EVAL "${RULER[@]}"; evaluate 31801 exact_pg8 $RULER_EVAL "${RULER[@]}"; wait $(jobs -p | grep -v -E "^($p0|$p1)$")
fi
stop $p0 $p1
summarize exact_off; summarize exact_pg8
p0=$(serve 0 31800 greedy_pg8 8 2:0.5:inf 4:12:48 fp8); p1=$(serve 1 31801 soft_pg8 8 3:2.0:0.25 4:12:48 fp8)
if round greedy_pg8 soft_pg8 $p0 $p1; then
  evaluate 31800 greedy_pg8 $RULER_EVAL "${RULER[@]}"; evaluate 31801 soft_pg8 $GPQA_EVAL "${GPQA[@]}"; wait $(jobs -p | grep -v -E "^($p0|$p1)$")
fi
stop $p0 $p1
summarize greedy_pg8; summarize soft_pg8
python3 - "$OUT" <<'EOF' || rc=1
import glob, json, os, sys
out = sys.argv[1]
def load(name, task):
    return {x["id"]: x for f in glob.glob(f"{out}/{name}/{task}/s*.json") for x in json.load(open(f))["items"]}
def read(name, ext, default="0"):
    p = f"{out}/{name}.{ext}"
    return open(p).read().strip() if os.path.exists(p) else default
off, on, gr, sp = load("exact_off", "ruler2-64k"), load("exact_pg8", "ruler2-64k"), load("greedy_pg8", "ruler2-64k"), load("soft_pg8", "gpqa")
score = lambda d: sum(x["score"] for x in d.values()) / max(len(d), 1)
same = sum(1 for k in off if k in on and off[k]["text_tail"] == on[k]["text_tail"] and off[k]["completion_tokens"] == on[k]["completion_tokens"])
print(f"RULER 64K exact: items {len(off)} / {len(on)}, identical answers {same}, score off {score(off):.1f} / pages {score(on):.1f}")
print(f"RULER 64K greedy 2:0.5 + pages (fast stack): items {len(gr)}, score {score(gr):.1f}")
print(f"GPQA gated s0.25 + pages (fast stack): {len(sp)} answers, accuracy {100 * sum(x['correct'] for x in sp.values()) / max(len(sp), 1):.0f}%, "
      f"longest {max((x['completion_tokens'] for x in sp.values()), default=0)} tokens")
a_off, a_on = float(read("exact_off", "accept") or 0), float(read("exact_pg8", "accept") or 0)
fired = {n: read(n, "far", "none") for n in ("exact_pg8", "greedy_pg8", "soft_pg8")}
tb = sum(int(read(n, "tb")) for n in ("exact_off", "exact_pg8", "greedy_pg8", "soft_pg8"))
print(f"RULER exact accept off {a_off:.3f} -> pages {a_on:.3f}; far pages: {fired}; tracebacks {tb}")
ok = (len(off) == len(on) == len(gr) == 24 and len(sp) == 8 and abs(score(off) - score(on)) <= 5 and a_on > a_off
      and tb == 0 and all(v.startswith("packed") for v in fired.values()))
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
EOF
echo "[$(date -Is)] done, rc=$rc"; exit $rc
