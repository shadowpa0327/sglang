#!/usr/bin/env bash
# Is sharar's FP8 trunk faster on Inkling-2-Mini at the sweeps' operating point? Two DSpark servers from this worktree, exact
# verification, 16 live requests: BF16 trunk (GPU 0) and TRUNK=fp8 (GPU 1). Each is measured alone, alternating (bf16, fp8,
# bf16, fp8): 32 requests, 16 at a time, temperature 0, reasoning effort medium, at most 4,096 tokens; output tokens per
# second of wall time, after a warm-up. Also each server's mean accept length.
#SBATCH -J ik-fp8-speed
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 1:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_fp8_speed_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
serve() {  # serve <gpu> <port> <trunk or ->
  (unset RELAX MOE TRUNK TRUNK_CHECK; export WT SPEC=DSPARK MAXRUN=16; [ "$3" != - ] && export TRUNK=$3
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2) > $LOGS/inkling_fp8_speed_server_g$1_$SLURM_JOB_ID.log 2>&1 &
  echo $!
}
p0=$(serve 0 31800 -); p1=$(serve 1 31801 fp8)
for port in 31800 31801; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    if ! kill -0 $p0 2>/dev/null || ! kill -0 $p1 2>/dev/null; then
      echo "a server died:"; grep -h -m4 -E "Error|error:|Traceback" $LOGS/inkling_fp8_speed_server_g[01]_$SLURM_JOB_ID.log | cut -c1-220
      kill -TERM -- -$p0 -$p1 2>/dev/null; exit 1
    fi
    sleep 15; done; done
echo "[$(date -Is)] both ready"; grep -h -m1 "^inkling_serve:" $LOGS/inkling_fp8_speed_server_g[01]_$SLURM_JOB_ID.log | cut -c1-200
$S/envs/sglang-main/bin/python -I - <<'EOF'
import concurrent.futures as cf, json, time, urllib.request
prompts = ["Prove that there are infinitely many primes, then give two different proofs.",
           "Find all real x with x^4 - 5x^2 + 4 = 0, showing the factorisation.",
           "Write a Python function for the longest increasing subsequence in O(n log n) and explain it.",
           "How many ways can 8 rooks be placed on a chessboard so that no two attack each other? Explain.",
           "Explain why the sum of the first n odd numbers is n^2, with a proof by induction.",
           "Design an LRU cache with O(1) get and put, and write it in Python.",
           "A bag has 3 red and 5 blue balls; two are drawn without replacement. Find P(both red) and P(one of each).",
           "Solve the recurrence T(n) = 2T(n/2) + n log n and justify the answer.",
           "Implement Dijkstra's algorithm with a binary heap in Python and state its complexity.",
           "What is the remainder of 7^2024 when divided by 13? Show the steps.",
           "Explain the Monty Hall problem and prove the answer with conditional probability.",
           "Write a function that checks whether a string has balanced brackets of three kinds.",
           "Find the area enclosed by y = x^2 and y = 2x + 3.",
           "Explain how a hash map handles collisions with open addressing, with code.",
           "How many integers from 1 to 1000 are divisible by 3, 5 or 7? Use inclusion-exclusion.",
           "Write merge sort in Python and prove it is stable."]
def ask(port, q, max_tokens=4096):
    body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "medium"}}
    c = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                   json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    return c["usage"]["completion_tokens"]
def batch(port, n=32, max_tokens=4096):
    t0 = time.time()
    with cf.ThreadPoolExecutor(16) as ex:
        toks = sum(ex.map(lambda i: ask(port, prompts[i % len(prompts)], max_tokens), range(n)))
    return toks, time.time() - t0
for port in (31800, 31801):
    batch(port, 16, 256)  # warm-up
rates = {"bf16": [], "fp8": []}
for rep in range(2):
    for port, name in ((31800, "bf16"), (31801, "fp8")):
        toks, dt = batch(port)
        rates[name].append(toks / dt)
        print(f"rep {rep} {name}: {toks} tokens in {dt:.1f}s = {toks / dt:.0f} tokens/s", flush=True)
b, f = sum(rates["bf16"]) / 2, sum(rates["fp8"]) / 2
print(f"mean: bf16 {b:.0f} tokens/s, fp8 {f:.0f} tokens/s, fp8 / bf16 = {f / b:.3f}")
EOF
for g in 0 1; do echo "accept len, gpu $g: $(grep -oE 'accept len: [0-9.]+' $LOGS/inkling_fp8_speed_server_g${g}_$SLURM_JOB_ID.log | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f over %d lines", n ? s/n : 0, n}')"; done
kill -TERM -- -$p0 -$p1 2>/dev/null; wait
echo "[$(date -Is)] done"
