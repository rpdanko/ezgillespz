#!/bin/bash
# Runs one benchmark suite of the ACCESS plan on the current machine (inside a Slurm job, or interactively).
#
#   hpc/run_suite.sh SUITE [PASS] [--only step1,step2] [--skip step3] [--list] [--smoke]
#
#   SUITE  A  correctness gate: pytest, GPU = CPU, reproducibility fingerprints vs the RTX 5060, validations
#          B  kernel throughput: ssa, net, cross, diag, cost, fast, index, compact variants, rule kernel
#          C  whole weighted-ensemble loop: we_bench (GPU and CPU), we_rule_bench, Voronoi timing, wecmp_ours
#          D  scaling sweep up to the GPU's memory, with the 1 s launch cap and without
#          E  long validations: we_rule_validate (192 runs), birth-death tails (128 runs), Voronoi distributions,
#             network-free checks (if rbe is installed)
#          F  CPU node: bngsim and our CPU kernels on every core, tools_bench (NFsim), fn_validate test 10,
#             the plain reference trajectories, WESTPA on the node (if installed)
#   PASS   a label for repeated runs of the same suite (1, 2, 3 ...; default 1)
#   --smoke  tiny sizes everywhere the scripts allow it: tests the plumbing in minutes, numbers are meaningless
#
# Results go to  $EZG_ROOT/results/hpc/$HPC_TAG/<SUITE><PASS>/  with env.json, nvidia-smi output, a GPU monitor log
# (clocks, power, temperature every 5 s), one log per step in logs/, and status.tsv (step, exit code, seconds).
# A step that finished (exit 0) is not run again when the suite is resubmitted: delete its .done_<step> file to redo it.
set -uo pipefail

SUITE="${1:-}"; shift || true
PASS="1"
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then PASS="$1"; shift; fi
ONLY=""; SKIP=""; LIST=0; SMOKE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --only) ONLY=",$2,"; shift 2 ;;
        --skip) SKIP=",$2,"; shift 2 ;;
        --list) LIST=1; shift ;;
        --smoke) SMOKE=1; shift ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
done
case "$SUITE" in A|B|C|D|E|F) ;; *) sed -n 2,22p "$0"; exit 2 ;; esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] || HERE="${EZG_ROOT:-$SLURM_SUBMIT_DIR}/hpc"
# shellcheck source=/dev/null
. "$HERE/env.sh"
cd "$EZG_ROOT" || exit 2

TAG="${HPC_TAG:-$(hostname -s)}"
OUT="$EZG_ROOT/results/hpc/$TAG/${SUITE}${PASS}"
[ "$SMOKE" = 1 ] && OUT="$OUT-smoke"
export EZGILLESPZ_RESULTS="$OUT" HPC_SUITE="$SUITE" HPC_PASS="$PASS"
mkdir -p "$OUT/logs"
MLS="${HPC_MAX_LAUNCH_SECONDS:-1}"
PY="python"
SM=""; QK=""
if [ "$SMOKE" = 1 ]; then SM="--smoke"; QK="--quick"; fi
STATUS="$OUT/status.tsv"
[ -f "$STATUS" ] || printf "step\texit\tseconds\tfinished\n" > "$STATUS"
FAILED=0

have() { python -c "import $1" >/dev/null 2>&1; }

step() {   # step NAME command...
    local name="$1"; shift
    if [ "$LIST" = 1 ]; then printf "  %-24s %s\n" "$name" "$*"; return 0; fi
    if [ -n "$ONLY" ] && [[ "$ONLY" != *",$name,"* ]]; then return 0; fi
    if [ -n "$SKIP" ] && [[ "$SKIP" == *",$name,"* ]]; then return 0; fi
    if [ -f "$OUT/.done_$name" ]; then echo "== $name: done earlier, skipped"; return 0; fi
    echo "== $name: $*"
    local t0=$SECONDS
    "$@" > "$OUT/logs/$name.log" 2>&1
    local rc=$?
    printf "%s\t%d\t%d\t%s\n" "$name" "$rc" "$((SECONDS - t0))" "$(date '+%F %T')" >> "$STATUS"
    if [ $rc -eq 0 ]; then
        touch "$OUT/.done_$name"; echo "   ok ($((SECONDS - t0)) s)"
    else
        FAILED=$((FAILED + 1)); echo "   FAILED (exit $rc, $((SECONDS - t0)) s): tail of logs/$name.log"
        tail -n 15 "$OUT/logs/$name.log" | sed 's/^/   | /'
    fi
    return 0
}

skip_note() { [ "$LIST" = 1 ] && printf "  %-24s (skipped: %s)\n" "$1" "$2" || echo "== $1: skipped, $2"; }

if [ "$LIST" != 1 ]; then
    echo "suite $SUITE pass $PASS on $TAG ($HPC_SITE, $EZG_ARCH), $NUMBA_NUM_THREADS threads -> $OUT"
    $PY benchmarks/env_report.py --out "$OUT/env.json" $([ "$SUITE" = F ] && echo --no-gpu) | sed 's/^/   /'
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1
        nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active \
            --format=csv -l 5 > "$OUT/gpu_monitor.csv" 2>/dev/null &
        MON=$!
        trap 'kill $MON 2>/dev/null' EXIT
    fi
    if [ "$SUITE" != F ]; then
        if ! $PY -c "import sys, ezgillespz as gg; b = gg.gpu_backend(); print('   GPU backend:', b); sys.exit(0 if b == 'cuda' else 1)"; then
            if [ "${NUMBA_ENABLE_CUDASIM:-0}" != 1 ]; then
                echo "!! No CUDA GPU visible to Numba: stopping. See env.json (gpu.numba_error) and nvidia-smi.txt."; exit 3
            fi
        fi
    fi
fi

case "$SUITE" in
A)
    step pytest_all        $PY -m pytest -q -rs
    step pytest_gpu        $PY -m pytest -q -rs tests/test_gpu.py tests/test_backend.py
    step example02         $PY examples/02_gpu_matches_cpu.py $([ "$SMOKE" = 1 ] && echo --walkers 8 --events 30)
    if [ -f "${EZG_REFERENCE:-}" ]; then
        step repro_hash    $PY benchmarks/repro_hash.py --devices cpu,gpu --reference "$EZG_REFERENCE" --out "$OUT/repro_hash.json"
    else
        step repro_hash    $PY benchmarks/repro_hash.py --devices cpu,gpu $SM --out "$OUT/repro_hash.json"
        [ "$LIST" = 1 ] || echo "   (no reference at ${EZG_REFERENCE:-?}: CPU = GPU is checked here; compare with the RTX 5060 later with --compare)"
    fi
    step fn_validate       $PY validation/fn_validate.py --device gpu $QK --out "$OUT/results_functions_gpu.txt"
    step we_validate       $PY validation/we_validate.py --device gpu $QK --out "$OUT/results_we_validate_gpu.txt"
    ;;
B)
    step ssa_bench         $PY benchmarks/ssa_bench.py --max-launch-seconds "$MLS" $SM
    step net_bench         $PY benchmarks/net_bench.py --max-launch-seconds "$MLS" $SM
    step cross_bench       $PY benchmarks/cross_bench.py --max-launch-seconds "$MLS" $SM
    step diag_bench        $PY benchmarks/diag_bench.py --max-launch-seconds "$MLS" $SM
    step cost_bench        $PY benchmarks/cost_bench.py --max-launch-seconds "$MLS" $SM
    step fast_bench        $PY benchmarks/fast_bench.py $SM
    step index_bench       $PY benchmarks/index_bench.py $SM
    step compact_variants  $PY benchmarks/compact_variants_bench.py $SM
    step compact_variants2 $PY benchmarks/compact_variants_bench.py --devices gpu \
                               --models rules:egfr:1,rules:fceri:100,rules:fceri:1,egfr_net,multisite_phos,fceri_ji_fn \
                               --gpu-variants base,all,core,sort+u+all,sort+u+core,sort+u+scan,sort+u+slots $SM \
                               --out "$OUT/results_compact_variants2.txt"
    step rule_gpu          $PY benchmarks/rule_gpu.py --devices gpu --steps FGHIJKLM \
                               --cases fceri:1,fceri:10,fceri:100,egfr:0.01,egfr:1,bcr:0.1 $SM --out "$OUT/results_rule_gpu2.txt"
    step rule_bench        $PY benchmarks/rule_bench.py $SM
    ;;
C)
    WIT=""; [ "$SMOKE" = 1 ] && WIT="--iterations 2 --bins 3 --per-bin 4"
    step we_bench_gpu      $PY benchmarks/we_bench.py --device gpu $WIT --out "$OUT/results_we_bench_gpu.json"
    step we_bench_cpu      $PY benchmarks/we_bench.py --device cpu $([ "$SMOKE" = 1 ] && echo "$WIT" || echo --iterations 10) --out "$OUT/results_we_bench_cpu.json"
    step we_rule_bench     $PY benchmarks/we_rule_bench.py $SM
    step voronoi_prep      $PY benchmarks/westpa_compare/wecmp_prep.py exmisa:1
    step voronoi_timing    $PY benchmarks/westpa_compare/voronoi_ours.py --device gpu --runs 1 \
                               --iters "$([ "$SMOKE" = 1 ] && echo 3 || echo 330)" --timing --out "$OUT/westpa_compare/ours_vor_timing_gpu.npz"
    step wecmp_ours_gpu    $PY benchmarks/westpa_compare/wecmp_ours.py "$OUT/westpa_compare/cases/exmisa_x1.npz" --device gpu \
                               --bins "$([ "$SMOKE" = 1 ] && echo 3 || echo 10,100,300)" $([ "$SMOKE" = 1 ] && echo "--warm 1 --iterations 1")
    ;;
D)
    step scaling_mls1      $PY benchmarks/scaling_bench.py --max-launch-seconds 1 $SM --out "$OUT/results_scaling_mls1.json"
    step scaling_mls0      $PY benchmarks/scaling_bench.py --max-launch-seconds 0 $SM --out "$OUT/results_scaling_mls0.json"
    ;;
E)
    R192=192; R128=128; R96=96; IT=30
    [ "$SMOKE" = 1 ] && { R192=2; R128=2; R96=2; IT=2; }
    step we_rule_validate  $PY validation/we_rule_validate.py --device gpu --runs "$R192" $([ "$SMOKE" = 1 ] && echo "--iterations 2 --reference 200")
    step we_validate_birth $PY validation/we_validate.py --device gpu --tests birth --engines species-centred --runs "$R128" $QK \
                               --out "$OUT/results_we_validate_birth_species.txt"
    step voronoi_prep      $PY benchmarks/westpa_compare/wecmp_prep.py exmisa:1
    step voronoi_runs      $PY benchmarks/westpa_compare/voronoi_ours.py --device gpu --runs "$R96" --iters "$IT" \
                               --out "$OUT/westpa_compare/ours_vor_gpu.npz"
    if have rbe; then
        step nf_ssa_check  $PY validation/nf/ssa_check.py --gpu --walkers "$([ "$SMOKE" = 1 ] && echo 64 || echo 16000)" \
                               --ref "$([ "$SMOKE" = 1 ] && echo 16 || echo 4000)"
        step nf_speed      $PY validation/nf/speed_bench.py --top "$([ "$SMOKE" = 1 ] && echo 2 || echo 100)"
    else
        skip_note nf_checks "the rule engine rbe is not installed (hpc/setup_env.sh --rbe-wheel ...)"
    fi
    ;;
F)
    step net_bench_cpu     $PY benchmarks/net_bench.py --no-gpu $SM
    step cross_bench_cpu   $PY benchmarks/cross_bench.py --no-gpu $SM
    step index_cpu         $PY benchmarks/index_bench.py --devices cpu $SM
    step rule_bench_cpu    $PY benchmarks/rule_bench.py --devices cpu $SM
    step we_bench_cpu      $PY benchmarks/we_bench.py --device cpu --iterations "$([ "$SMOKE" = 1 ] && echo 2 || echo 10)" \
                               $([ "$SMOKE" = 1 ] && echo "--bins 3 --per-bin 4") --out "$OUT/results_we_bench_cpu.json"
    step tools_bench       $PY benchmarks/tools_bench.py --no-gpu $SM
    step fn_validate_10    $PY validation/fn_validate.py --device cpu --tests 10 $QK --out "$OUT/results_functions10_cpu.txt"
    if have rebop; then step rebop_bench $PY benchmarks/rebop_bench.py $QK; else skip_note rebop_bench "rebop not installed"; fi
    # plain bngsim trajectories of the gene switch, the reference for the Voronoi and same-answer checks (RESULTS §16-17):
    # 240,000 trajectories in shards, one per core
    step voronoi_prep      $PY benchmarks/westpa_compare/wecmp_prep.py exmisa:1
    plain() {
        local n_total=$1 shards=$2 per seed d="$OUT/westpa_compare/plain"; mkdir -p "$d"
        per=$(( (n_total + shards - 1) / shards ))
        for i in $(seq 0 $((shards - 1))); do
            seed=$((1 + i * 1000000))
            $PY benchmarks/westpa_compare/plain_ab.py "$OUT/westpa_compare/cases/exmisa_x1.npz" "$per" "$seed" \
                "$d/plain_ab_$(printf %03d "$i").npy" 30 > "$d/plain_ab_$(printf %03d "$i").log" 2>&1 &
        done
        wait
        ls "$d"/plain_ab_*.npy | wc -l
    }
    if [ "$SMOKE" = 1 ]; then step plain_reference plain 8 2; else step plain_reference plain 240000 "$NUMBA_NUM_THREADS"; fi
    if have westpa; then
        W="$NUMBA_NUM_THREADS"
        for c in fceri:1 egfr:1; do step "wecmp_prep_${c/:/_}" $PY benchmarks/westpa_compare/wecmp_prep.py "$c"; done
        for c in fceri_x1 egfr_x1 exmisa_x1; do
            step "westpa_$c"   $PY benchmarks/westpa_compare/wecmp_run.py --run "$OUT/westpa_compare/runs/${c}_node" --prop bngsim \
                                   --case "$OUT/westpa_compare/cases/$c.npz" --bins 10 --per-bin 100 \
                                   --iters "$([ "$SMOKE" = 1 ] && echo 1 || echo 4)" --workers "$W"
        done
        step ours_rule_cpu     $PY benchmarks/we_rule_bench.py --devices cpu --cases fceri:1,egfr:1 --bins 10 $SM \
                                   --out "$OUT/results_we_rule_cpu_node.txt"
        step ours_exmisa_cpu   $PY benchmarks/westpa_compare/wecmp_ours.py "$OUT/westpa_compare/cases/exmisa_x1.npz" --device cpu --bins 10
    else
        skip_note westpa "WESTPA not installed (hpc/setup_env.sh --extras westpa)"
    fi
    ;;
esac

[ "$LIST" = 1 ] && exit 0
echo
echo "suite $SUITE pass $PASS finished: $FAILED step(s) failed. Status: $STATUS"
column -t -s $'\t' "$STATUS" 2>/dev/null | sed 's/^/   /' || cat "$STATUS"
exit $(( FAILED > 0 ? 1 : 0 ))
