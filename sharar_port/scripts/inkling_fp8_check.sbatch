#!/usr/bin/env bash
# Sharar's FP8 trunk on Inkling-2-Mini, before any sweep: two DSpark servers from this worktree, exact verification, 4 live
# requests: BF16 trunk (GPU 0) and SGLANG_SHARAR_TRUNK=fp8 with the attach-time check against BF16 (GPU 1). Prints the
# attach report, both servers' greedy answers to prompts with known answers, and a rough decode throughput of each (one
# server at a time). The FP8 server starting at all shows the FP8 projections survive CUDA-graph capture.
#SBATCH -J ik-fp8-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 1:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_fp8_check_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
OUT=$S/sharar_port/fp8_check_$SLURM_JOB_ID; mkdir -p $OUT
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
serve() {  # serve <gpu> <port> <trunk or ->
  (unset RELAX MOE TRUNK TRUNK_CHECK; export WT SPEC=DSPARK MAXRUN=4; [ "$3" != - ] && export TRUNK=$3 TRUNK_CHECK=1
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2) > $LOGS/inkling_fp8_check_server_g$1_$SLURM_JOB_ID.log 2>&1 &
  echo $!
}
p0=$(serve 0 31200 -); p1=$(serve 1 31201 fp8)
for port in 31200 31201; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    if ! kill -0 $p0 2>/dev/null || ! kill -0 $p1 2>/dev/null; then
      echo "a server died:"; grep -h -m4 -E "Error|error:|Traceback" $LOGS/inkling_fp8_check_server_g[01]_$SLURM_JOB_ID.log | cut -c1-220
      kill -TERM -- -$p0 -$p1 2>/dev/null; exit 1
    fi
    sleep 15; done; done
echo "[$(date -Is)] both ready"
grep -h -m1 "^inkling_serve:" $LOGS/inkling_fp8_check_server_g[01]_$SLURM_JOB_ID.log | cut -c1-240
grep -h -m1 "sharar FP8 trunk" $LOGS/inkling_fp8_check_server_g1_$SLURM_JOB_ID.log | cut -c1-260
$S/envs/sglang-main/bin/python -I - "$OUT" <<'EOF'
import concurrent.futures as cf, json, sys, time, urllib.request
out = sys.argv[1]
prompts = [("What is the derivative of x^3 * sin(x)? Give the final expression.", ["cos"]),
           ("A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed in km/h? Give the number.", ["80"]),
           ("If a fair die is rolled twice, what is the probability the sum is 8? Give a fraction.", ["5/36"]),
           ("What is 17 * 23? Give the number.", ["391"]),
           ("Name the chemical symbol for gold.", ["Au"]),
           ("How many prime numbers are there below 30? Give the number.", ["10"]),
           ("Write a Python function that returns the n-th Fibonacci number iteratively.", ["def "]),
           ("What is the capital of Australia?", ["Canberra"])]
def ask(port, q, max_tokens=768, effort="none"):
    body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": effort}}
    c = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                   json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200))
    m = c["choices"][0]["message"]
    return (m.get("content") or ""), c["usage"]["completion_tokens"]
res, ok = {}, {31200: 0, 31201: 0}
for port in (31200, 31201):
    res[port] = [ask(port, q)[0] for q, _ in prompts]
    ok[port] = sum(all(k in a for k in keys) for a, (_, keys) in zip(res[port], prompts))
json.dump({str(k): v for k, v in res.items()}, open(f"{out}/greedy.json", "w"), indent=1)
same = 0
for i, ((q, keys), a, b) in enumerate(zip(prompts, res[31200], res[31201])):
    k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
    same += a == b
    print(f"prompt {i}: bf16 {'ok' if all(x in a for x in keys) else 'MISS'} | fp8 {'ok' if all(x in b for x in keys) else 'MISS'} | "
          f"{'identical' if a == b else f'first difference at char {k} of {len(a)} / {len(b)}'}")
print(f"known answers: bf16 {ok[31200]}/{len(prompts)}, fp8 {ok[31201]}/{len(prompts)}; identical outputs {same}/{len(prompts)}")
q = "Explain, step by step, how quicksort works and analyse its average and worst-case running time."
for port, name in ((31200, "bf16"), (31201, "fp8")):
    t0 = time.time()
    with cf.ThreadPoolExecutor(4) as ex:
        toks = sum(n for _, n in ex.map(lambda _: ask(port, q, 2048), range(8)))
    print(f"throughput {name}: {toks} tokens in {time.time() - t0:.1f}s = {toks / (time.time() - t0):.0f} tokens/s (8 requests, 4 at a time, greedy)")
EOF
for g in 0 1; do echo "accept len, gpu $g: $(grep -oE 'accept len: [0-9.]+' $LOGS/inkling_fp8_check_server_g${g}_$SLURM_JOB_ID.log | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f over %d lines", n ? s/n : 0, n}')"; done
echo "errors: $(grep -c -E 'Traceback|Error' $LOGS/inkling_fp8_check_server_g[01]_$SLURM_JOB_ID.log | tr '\n' ' ')"
kill -TERM -- -$p0 -$p1 2>/dev/null; wait
echo "[$(date -Is)] done"
