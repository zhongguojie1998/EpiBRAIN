#!/bin/bash
# Start, stop or check UTR saturation workers on the lab GPU machines.
#
#   bash Analysis/21_utr_saturation/run_lab.sh start    # one detached worker per GPU in WORKERS
#   bash Analysis/21_utr_saturation/run_lab.sh stop     # SIGTERM all workers of RUN_DIR
#   bash Analysis/21_utr_saturation/run_lab.sh status   # 02_status.py
#
# Workers run under nohup/setsid and survive logout. Worker ids are <host>-gpu<N>;
# `start` again with the same WORKERS list resumes each worker's own shards and
# skips workers that are still running. Create the plan first (00_prepare_plan.py).
set -euo pipefail

WORKDIR=/share/vault/Users/gz2294/BICAN
PYTHON=/share/vault/Users/gz2294/miniconda3/envs/BICAN/bin/python
RUN_DIR=Res/utr_saturation
BATCH_SIZE=2
EXTRA_ARGS=""            # passed to every worker, e.g. "--allow_tf32"
WORKERS=(                # host:GPU ids
    "shannon:0,1,2,3"
    "euler:0,1,2,3"
    "neumann:0,1,2,3"
    "turing:0,1,2,3"
)

start_on_host() {
    # Args: host gpus workdir python run_dir batch_size extra_args
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" "bash -s" -- "$@" <<'REMOTE'
        HOST=$1; GPUS=$2; WORKDIR=$3; PYTHON=$4; RUN_DIR=$5; BATCH_SIZE=$6; EXTRA_ARGS=$7
        cd "$WORKDIR"
        mkdir -p "$RUN_DIR/logs"
        for g in ${GPUS//,/ }; do
            ID="${HOST}-gpu${g}"
            if pgrep -f -- "--worker_id ${ID} " > /dev/null; then
                echo "[$HOST] $ID already running"
                continue
            fi
            # shellcheck disable=SC2086
            nohup setsid "$PYTHON" Analysis/21_utr_saturation/01_run_saturation.py \
                --run_dir "$RUN_DIR" --device "cuda:${g}" --worker_id "$ID" \
                --batch_size "$BATCH_SIZE" $EXTRA_ARGS \
                >> "$RUN_DIR/logs/${ID}.log" 2>&1 < /dev/null &
            echo "[$HOST] started $ID (pid $!, log $RUN_DIR/logs/${ID}.log)"
        done
REMOTE
}

stop_on_host() {
    # [0] keeps the pattern from matching this ssh command line itself
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" \
        "pkill -f -- '[0]1_run_saturation.py --run_dir $2 ' && echo '[$1] stopped' || echo '[$1] no workers'"
}

case "${1:-}" in
    start)
        if [ ! -f "$WORKDIR/$RUN_DIR/plan.h5" ]; then
            echo "Missing $WORKDIR/$RUN_DIR/plan.h5; run 00_prepare_plan.py first" >&2
            exit 1
        fi
        for spec in "${WORKERS[@]}"; do
            start_on_host "${spec%%:*}" "${spec#*:}" "$WORKDIR" "$PYTHON" "$RUN_DIR" "$BATCH_SIZE" "$EXTRA_ARGS" \
                || echo "[${spec%%:*}] launch failed" >&2
        done
        ;;
    stop)
        for spec in "${WORKERS[@]}"; do
            stop_on_host "${spec%%:*}" "$RUN_DIR" || echo "[${spec%%:*}] unreachable" >&2
        done
        ;;
    status)
        cd "$WORKDIR" && "$PYTHON" Analysis/21_utr_saturation/02_status.py --run_dir "$RUN_DIR"
        ;;
    *)
        echo "Usage: $0 {start|stop|status}" >&2
        exit 1
        ;;
esac
