#!/bin/bash
set -euo pipefail
cd "${JOB_HOME:?set JOB_HOME to an isolated run directory}"
umask 077
exec 9>admin/job.lock
flock -n 9 || exit 73
source admin/env
py="${PYTHON_BIN:-python3}"
stage=setup
trap 's=$?; echo "$s $stage $(date -Is)" > admin/exit.status' EXIT
printf '%s\n' "$$" > admin/job.pid
choose_gpus() {
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0>=24000 {print $3+0, -($2+0), $1+0}' | sort -n -k1,1 -k2,2 -k3,3 | awk '{print $3}'
}
stage=ingest
while ! test -f admin/upload.ok; do sleep 4; done
stage=preprocessing
if ! test -f data/processed/.preprocessing_complete.json; then
    ACTION=prep "$py" -u admin/entry.py >>admin/prep.log 2>&1
fi
stage=geometry
mapfile -t cards < <(choose_gpus)
test "${#cards[@]}" -gt 0
first=${cards[0]}
second=${cards[1]:-$first}
if ! test -f admin/check.ok; then
    ACTION=check CUDA_VISIBLE_DEVICES=$first "$py" -u admin/entry.py >admin/check.log 2>&1
    touch admin/check.ok
fi
stage=timing
if [[ ! -f admin/decision.json ]]; then
    if [[ $first == "$second" ]]; then
        ACTION=probe PROBE_TASKS=oasis,ctct,nlst,mrct CUDA_VISIBLE_DEVICES=$first "$py" -u admin/entry.py >admin/timing0.log 2>&1
        export PROFILE_GPUS=$first
    else
        ACTION=probe PROBE_TASKS=oasis,ctct CUDA_VISIBLE_DEVICES=$first "$py" -u admin/entry.py >admin/timing0.log 2>&1 &
        a=$!
        ACTION=probe PROBE_TASKS=nlst,mrct CUDA_VISIBLE_DEVICES=$second "$py" -u admin/entry.py >admin/timing1.log 2>&1 &
        b=$!
        wait "$a" && wait "$b" || { wait "$b" || true; exit 1; }
        export PROFILE_GPUS="$first,$second"
    fi
    ACTION=select "$py" -u admin/entry.py >admin/selection.log 2>&1
fi
stage=training
run=runs/20261122_01
mapfile -t cards < <(choose_gpus)
first=${cards[0]}
echo "$first" > admin/train_gpu
if ! test -e "$run/.complete"; then
    ACTION=train CUDA_VISIBLE_DEVICES=$first "$py" -u admin/entry.py >"$run/stdout.log" 2>"$run/stderr.log" &
    pid=$!
    echo "$pid" > "$run/run.pid"
    wait "$pid"
fi
stage=verification
mapfile -t cards < <(choose_gpus)
ACTION=verify CUDA_VISIBLE_DEVICES=${cards[0]} "$py" -u admin/entry.py >admin/verify.log 2>&1
stage=verified
