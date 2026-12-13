#!/bin/sh
# POSIX helper script for running ArchZKP builds and CTest on the course Slurm cluster.
# Enforces compute-node execution (never compiles on llm-head) and the 8-GPU user quota.
set -eu

MODE="cpu"
GPUS="0"
SRC_DIR=""
CTEST_REGEX=""
TIME_LIMIT="00:25:00"
CUDA_OPT=""
DRY_RUN="0"
MAX_GPU_QUOTA="8"

usage() {
    cat <<'EOF'
Usage: scripts/cluster_run.sh [OPTIONS]

Options:
  --mode=cpu|gpu         Execution mode (default: cpu)
  --gpus=N               Number of GPUs for --mode=gpu (must satisfy 1 <= N <= 8)
  --src=PATH             Source directory (default: repo root containing this script)
  --ctest-regex=REGEX    Optional CTest -R filter regex
  --time=HH:MM:SS        Slurm wall-time limit (default: 00:25:00)
  --cuda=ON|OFF          Override -DARCHZKP_ENABLE_CUDA (default: OFF for cpu, ON for gpu)
  --dry-run              Print the srun command without executing it
  -h, --help             Show this help message
EOF
}

for arg in "$@"; do
    case "$arg" in
        --mode=*)
            MODE="${arg#*=}"
            ;;
        --gpus=*)
            GPUS="${arg#*=}"
            ;;
        --src=*)
            SRC_DIR="${arg#*=}"
            ;;
        --ctest-regex=*)
            CTEST_REGEX="${arg#*=}"
            ;;
        --time=*)
            TIME_LIMIT="${arg#*=}"
            ;;
        --cuda=*)
            CUDA_OPT="${arg#*=}"
            ;;
        --dry-run)
            DRY_RUN="1"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "$SRC_DIR" ]; then
    SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
    SRC_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
fi

if [ ! -f "$SRC_DIR/CMakeLists.txt" ]; then
    echo "ERROR: CMakeLists.txt not found in source dir: $SRC_DIR" >&2
    exit 1
fi

case "$MODE" in
    cpu)
        if [ "$GPUS" != "0" ]; then
            echo "ERROR: --mode=cpu must use 0 GPUs (got --gpus=$GPUS)" >&2
            exit 2
        fi
        if [ -z "$CUDA_OPT" ]; then
            CUDA_OPT="OFF"
        fi
        CPUS="32"
        MEM="64G"
        ;;
    gpu)
        case "$GPUS" in
            ''|*[!0-9]*)
                echo "ERROR: --gpus must be an integer in [1, $MAX_GPU_QUOTA], got '$GPUS'" >&2
                exit 2
                ;;
        esac
        if [ "$GPUS" -lt 1 ] || [ "$GPUS" -gt "$MAX_GPU_QUOTA" ]; then
            echo "ERROR: --mode=gpu requires 1 <= N <= $MAX_GPU_QUOTA (got N=$GPUS)" >&2
            exit 2
        fi
        if [ -z "$CUDA_OPT" ]; then
            CUDA_OPT="ON"
        fi
        CPUS="16"
        MEM="64G"
        ;;
    *)
        echo "ERROR: --mode must be 'cpu' or 'gpu' (got '$MODE')" >&2
        exit 2
        ;;
esac

check_gpu_quota() {
    req_gpus="$1"
    cur_user="${USER:-$(id -un)}"
    if ! command -v squeue >/dev/null 2>&1; then
        echo "ERROR: squeue not found in PATH; cannot verify 8-GPU quota" >&2
        exit 1
    fi
    active_gpus=$(squeue -u "$cur_user" -h -o "%b" 2>/dev/null | awk '
        BEGIN { sum = 0 }
        {
            # Match formats like gres/gpu:1, gpu:2, gres/gpu:h100:4
            line = $0
            while (match(line, /gpu(:[A-Za-z0-9_.-]+)?:[0-9]+/)) {
                tok = substr(line, RSTART, RLENGTH)
                n = split(tok, parts, ":")
                sum += parts[n] + 0
                line = substr(line, RSTART + RLENGTH)
            }
        }
        END { print sum + 0 }
    ')
    total_gpus=$((active_gpus + req_gpus))
    if [ "$total_gpus" -gt "$MAX_GPU_QUOTA" ]; then
        echo "ERROR: GPU quota exceeded for user $cur_user: active=$active_gpus + requested=$req_gpus = $total_gpus > $MAX_GPU_QUOTA" >&2
        exit 1
    fi
    echo "[cluster_run] GPU quota check OK for $cur_user: active=$active_gpus, requested=$req_gpus, total=$total_gpus/$MAX_GPU_QUOTA"
}

if [ "$MODE" = "gpu" ] && [ "$DRY_RUN" = "0" ]; then
    check_gpu_quota "$GPUS"
fi

# Build and test payload executed strictly on the allocated compute node in fast local /tmp
REMOTE_CMD='
set -eu
SRC_DIR="$1"
CUDA_OPT="$2"
CTEST_REGEX="$3"
JOB_TAG="${SLURM_JOB_ID:-$$}"
BUILD_DIR="/tmp/archzkp-build-${JOB_TAG}"
cleanup() {
    rm -rf "$BUILD_DIR"
}
trap cleanup EXIT

echo "[cluster_run] Node=$(hostname) JobID=${SLURM_JOB_ID:-none} BuildDir=${BUILD_DIR}"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DARCHZKP_ENABLE_CUDA="$CUDA_OPT" \
    -DARCHZKP_BUILD_TESTS=ON
cmake --build "$BUILD_DIR" -j "$(nproc)"
if [ -n "$CTEST_REGEX" ]; then
    ctest --test-dir "$BUILD_DIR" --output-on-failure -R "$CTEST_REGEX"
else
    ctest --test-dir "$BUILD_DIR" --output-on-failure
fi
'

if [ "$MODE" = "cpu" ]; then
    if [ "$DRY_RUN" = "1" ]; then
        echo "srun --partition=gpu --qos=normal --cpus-per-task=$CPUS --mem=$MEM --time=$TIME_LIMIT sh -c '<build+ctest>' -- '$SRC_DIR' '$CUDA_OPT' '$CTEST_REGEX'"
        exit 0
    fi
    exec srun \
        --partition=gpu \
        --qos=normal \
        --cpus-per-task="$CPUS" \
        --mem="$MEM" \
        --time="$TIME_LIMIT" \
        sh -c "$REMOTE_CMD" -- "$SRC_DIR" "$CUDA_OPT" "$CTEST_REGEX"
else
    if [ "$DRY_RUN" = "1" ]; then
        echo "srun --partition=gpu --qos=normal --cpus-per-task=$CPUS --mem=$MEM --gres=gpu:$GPUS --time=$TIME_LIMIT sh -c '<build+ctest>' -- '$SRC_DIR' '$CUDA_OPT' '$CTEST_REGEX'"
        exit 0
    fi
    exec srun \
        --partition=gpu \
        --qos=normal \
        --cpus-per-task="$CPUS" \
        --mem="$MEM" \
        --gres="gpu:$GPUS" \
        --time="$TIME_LIMIT" \
        sh -c "$REMOTE_CMD" -- "$SRC_DIR" "$CUDA_OPT" "$CTEST_REGEX"
fi
