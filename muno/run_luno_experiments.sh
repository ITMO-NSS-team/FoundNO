#!/usr/bin/env bash
# Серия LUNO-экспериментов (muno/uncertainty/run_luno_ggn_calibrate.py) подряд.
# Упавший прогон не останавливает серию: запускается следующий, в конце --
# сводка и ненулевой код выхода, если что-то упало.
#
# Запуск из любой папки:
#   bash muno/run_luno_experiments.sh                 # все прогоны
#   bash muno/run_luno_experiments.sh --device 1      # доп. аргументы -> в каждый прогон
#   ONLY=h100 bash muno/run_luno_experiments.sh       # только прогоны, в имени которых есть "h100"
# Фоном (как остальные GPU-задачи):
#   setsid nohup bash muno/run_luno_experiments.sh > luno_series.log 2>&1 &

set -u
cd "$(dirname "$0")/.."

PY=${PY:-python3}
SCRIPT=muno/uncertainty/run_luno_ggn_calibrate.py
# Post-hoc UQ (UQNO / NPPC) — отдельный скрипт, те же ядра и конфиги-пути.
POSTHOC_SCRIPT=muno/uncertainty/run_posthoc_uq.py
CONFIGS=experiments/scripts/configs
LOG_DIR=${LOG_DIR:-logs/luno_series_$(date +%Y%m%d_%H%M%S)}
ONLY=${ONLY:-}
EXTRA_ARGS=("$@")

# --- ядра ---------------------------------------------------------------
H100=weights/pretrain/h100_results_pdebench_thewell_alexandra
H100_ARGS=(
    --core-checkpoint "$H100/core"
    --lift-checkpoint-dir "$H100/checkpoints/lift"
    --proj-checkpoint-dir "$H100/checkpoints/proj"
    --in-normalizers "$H100/normalizers_in"
    --out-normalizers "$H100/normalizers_out"
)

# --- серия: имя | yaml | аргументы ядра ------------------------------------
NAMES=()
FAILED=()
DONE=()
SKIPPED=()

run() {
    local name=$1 config=$2
    shift 2
    if [[ -n "$ONLY" && "$name" != *"$ONLY"* ]]; then
        SKIPPED+=("$name")
        return
    fi
    NAMES+=("$name")
    local log="$LOG_DIR/$name.log"
    echo "=================================================================="
    echo "[$(date '+%F %T')] START $name  (config: $config, log: $log)"
    echo "=================================================================="
    local t0=$SECONDS
    "$PY" "$SCRIPT" --config "$config" "$@" "${EXTRA_ARGS[@]}" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    local dt=$(( SECONDS - t0 ))
    local took
    took=$(printf '%dh%02dm' $((dt / 3600)) $((dt % 3600 / 60)))
    if [[ $rc -eq 0 ]]; then
        DONE+=("$name ($took)")
        echo "[$(date '+%F %T')] OK   $name за $took"
    else
        FAILED+=("$name (код $rc, $took)")
        echo "[$(date '+%F %T')] FAIL $name: код $rc за $took -- перехожу к следующему"
    fi
}

mkdir -p "$LOG_DIR"

# --- post-hoc UQ (UQNO / NPPC): имя | yaml | метод | аргументы ядра ----------
# Метод по умолчанию берётся из uq.method конфига; здесь явно для наглядности.
run_posthoc() {
    local name=$1 config=$2 method=$3
    shift 3
    if [[ -n "$ONLY" && "$name" != *"$ONLY"* ]]; then
        SKIPPED+=("$name")
        return
    fi
    NAMES+=("$name")
    local log="$LOG_DIR/$name.log"
    echo "=================================================================="
    echo "[$(date '+%F %T')] START $name  (config: $config, method: $method, log: $log)"
    echo "=================================================================="
    local t0=$SECONDS
    "$PY" "$POSTHOC_SCRIPT" --config "$config" --method "$method" "$@" "${EXTRA_ARGS[@]}" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    local dt=$(( SECONDS - t0 ))
    local took
    took=$(printf '%dh%02dm' $((dt / 3600)) $((dt % 3600 / 60)))
    if [[ $rc -eq 0 ]]; then
        DONE+=("$name ($took)")
        echo "[$(date '+%F %T')] OK   $name за $took"
    else
        FAILED+=("$name (код $rc, $took)")
        echo "[$(date '+%F %T')] FAIL $name: код $rc за $took -- перехожу к следующему"
    fi
}

#run h100_kfac "$CONFIGS/luno_turbo_inf_kfac.yaml" "${H100_ARGS[@]}"
# run h100_iso  "$CONFIGS/luno_turbo_inf_iso.yaml"  "${H100_ARGS[@]}"
#run h100_lifting "$CONFIGS/luno_turbo_inf.yaml"  "${H100_ARGS[@]}"

# --- post-hoc UQ: расскомментируйте нужные прогоны ---------------------------
run_posthoc uqno_lifting  "$CONFIGS/uqno_turbo_inf.yaml"  uqno  "${H100_ARGS[@]}"
run_posthoc nppc_lifting  "$CONFIGS/nppc_turbo_inf.yaml"  nppc  "${H100_ARGS[@]}"
# run_posthoc uqno_smoke    "$CONFIGS/uqno_smoke.yaml"      uqno  "${H100_ARGS[@]}"
# run_posthoc nppc_smoke    "$CONFIGS/nppc_smoke.yaml"      nppc  "${H100_ARGS[@]}"

echo
echo "================================ ИТОГ ================================"
echo "Логи: $LOG_DIR"
for s in "${DONE[@]+"${DONE[@]}"}";       do echo "  OK    $s"; done
for s in "${FAILED[@]+"${FAILED[@]}"}";   do echo "  FAIL  $s"; done
for s in "${SKIPPED[@]+"${SKIPPED[@]}"}"; do echo "  skip  $s (ONLY=$ONLY)"; done
echo "Внимание: задачи внутри прогона падают по отдельности, не роняя прогон --"
echo "смотрите 'Упали (...)' в конце каждого лога."
[[ ${#FAILED[@]} -eq 0 ]]
