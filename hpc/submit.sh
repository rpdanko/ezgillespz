#!/bin/bash
# Submit suites of the ACCESS plan on one system. Run from the repository folder on a login node.
#
#   hpc/submit.sh SITE SUITES [--passes N] [--spacing HOURS] [--smoke] [--dry-run] [--time HH:MM:SS] [-- sbatch args]
#
#   SITE     anvil_gpu (A100) | anvil_ai (H100) | deltaai (GH200) | expanse_gpu (V100) | anvil_cpu (CPU node, suite F)
#   SUITES   letters, e.g. A or ABCD (see hpc/run_suite.sh). With A and others together, the others wait for A to
#            succeed (the correctness gate): nothing is timed on a machine that does not reproduce the CPU.
#   --passes N      submit N passes of each timed suite (B, C, D); pass k starts (k-1)*spacing hours later, so the
#                   passes land on different nodes and different days (default 1 pass, spacing 24 h)
#   --smoke         tiny sizes and a 1-hour limit: checks the whole pipeline on a new system for a few SUs
#   --dry-run       print the sbatch commands only
#
# Examples
#   hpc/submit.sh anvil_gpu A --smoke             the first thing to run on a new system
#   hpc/submit.sh anvil_gpu ABCD --passes 3       the full Phase 1 on the A100s
#   hpc/submit.sh anvil_gpu E                     long validations (once)
#   hpc/submit.sh anvil_cpu F                     CPU-node baselines
set -euo pipefail

usage() { sed -n 2,19p "$0"; exit 2; }
[ $# -ge 2 ] || usage
SITE="$1"; SUITES="$2"; shift 2
PASSES=1; SPACING=24; SMOKE=0; DRY=0; TIME=""; EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --passes) PASSES="$2"; shift 2 ;;
        --spacing) SPACING="$2"; shift 2 ;;
        --smoke) SMOKE=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --time) TIME="$2"; shift 2 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "unknown option $1"; usage ;;
    esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EZG_ROOT="$(dirname "$HERE")"
# shellcheck source=/dev/null
. "$HERE/sites.env"
cd "$EZG_ROOT"

case "$SITE" in
    anvil_gpu)   ACCOUNT="$ANVIL_GPU_ACCOUNT" ;;
    anvil_ai)    ACCOUNT="$ANVIL_AI_ACCOUNT" ;;
    anvil_cpu)   ACCOUNT="$ANVIL_CPU_ACCOUNT" ;;
    deltaai)     ACCOUNT="$DELTAAI_ACCOUNT" ;;
    expanse_gpu) ACCOUNT="$EXPANSE_ACCOUNT" ;;
    *) echo "unknown site $SITE"; usage ;;
esac
SCRIPT="hpc/slurm/$SITE.sbatch"
[ -f "$SCRIPT" ] || { echo "missing $SCRIPT"; exit 2; }
if [ -z "$ACCOUNT" ] && [ "$DRY" = 0 ]; then
    echo "Set the account for $SITE in hpc/sites.env first."; exit 2
fi
if [ "$SITE" = anvil_cpu ] && [[ "$SUITES" =~ [ABCDE] ]]; then
    echo "anvil_cpu has no GPU: only suite F runs there."; exit 2
fi
if [ "$SITE" != anvil_cpu ] && [[ "$SUITES" == *F* ]]; then
    echo "Suite F is the CPU-node suite: submit it with anvil_cpu."; exit 2
fi

limit_for() {   # walltime per suite (all sites allow 48 h)
    if [ -n "$TIME" ]; then echo "$TIME"; return; fi
    if [ "$SMOKE" = 1 ]; then echo "01:00:00"; return; fi
    case "$1" in A) echo 03:00:00 ;; B) echo 08:00:00 ;; C) echo 06:00:00 ;; D) echo 06:00:00 ;;
                 E) echo 36:00:00 ;; F) echo 36:00:00 ;; esac
}

LOG="$EZG_ROOT/results/hpc/submitted.log"; mkdir -p "$(dirname "$LOG")"
A_JOB=""
submit() {   # submit SUITE PASS [dependency] [begin]
    local s="$1" p="$2" dep="${3:-}" begin="${4:-}" args=()
    args=(--parsable -A "$ACCOUNT" --time "$(limit_for "$s")" --job-name "ezg-$SITE-$s$p")
    [ -n "$dep" ] && args+=(--dependency "afterok:$dep")
    [ -n "$begin" ] && args+=(--begin "$begin")
    args+=("${EXTRA[@]}" "$SCRIPT" "$s" "$p")
    [ "$SMOKE" = 1 ] && args+=(--smoke)
    if [ "$DRY" = 1 ]; then
        echo "sbatch ${args[*]}" >&2; echo "DRYRUN"
        return
    fi
    local id; id="$(sbatch "${args[@]}")"
    printf "%s\t%s\t%s%s\t%s\n" "$(date '+%F %T')" "$SITE" "$s" "$p" "$id" >> "$LOG"
    echo "submitted $SITE suite $s pass $p: job $id${dep:+ (after $dep)}${begin:+ (from $begin)}" >&2
    echo "$id"
}

if [[ "$SUITES" == *A* ]]; then
    A_JOB="$(submit A 1 | tail -n 1)"
fi
for s in $(echo "$SUITES" | grep -o . ); do
    [ "$s" = A ] && continue
    case "$s" in B|C|D) n="$PASSES" ;; *) n=1 ;; esac
    for p in $(seq 1 "$n"); do
        begin=""
        [ "$p" -gt 1 ] && begin="now+$(( (p - 1) * SPACING ))hours"
        submit "$s" "$p" "$A_JOB" "$begin" > /dev/null
    done
done
[ "$DRY" = 1 ] || echo "Logged in $LOG. Watch with: squeue -u \$USER ; results in results/hpc/" >&2
