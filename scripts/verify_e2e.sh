#!/usr/bin/env bash
# Оба сценария рассчитаны на запуск из корня чистого клона.
set -euo pipefail
unset PYTHONPATH MTS_DURATION_CHECKPOINT MTS_RENDER_ONLY MTS_SELECTION
mode="${1:-}"
[[ "$mode" == demo || "$mode" == full ]] || { echo "Ожидается demo или full"; exit 2; }
: "${AUDIT:?}"
[[ "$AUDIT" == /* && -f scripts/check_e2e.py ]]
mkdir -p "$AUDIT"
python -m scripts.check_e2e begin "$AUDIT"
# По умолчанию нужен чистый клон. До коммита можно сверить снимок в отдельной копии.
if [[ -n "${MTS_INPUT_TREE:-}" ]]; then
    test "$(git write-tree)" = "$MTS_INPUT_TREE"
    git diff --exit-code --quiet
    test -z "$(git ls-files --others --exclude-standard)"
elif [[ -n "$(git status --porcelain)" ]]; then
    echo "Для проверки нужна чистая рабочая копия. Создайте новый клон по инструкции README.md." >&2
    exit 1
fi
export MTS_MODE=replay IPYTHONDIR="$AUDIT/ipython" MPLCONFIGDIR="$AUDIT/mpl" JUPYTER_RUNTIME_DIR="$AUDIT/runtime"
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$IPYTHONDIR" "$MPLCONFIGDIR" "$JUPYTER_RUNTIME_DIR"
git rev-parse HEAD | tee "$AUDIT/revision.txt"
git lfs fsck
python -m pip check
run_tests() {
    local suite="$1" dir="$2"
    shift 2
    (cd "$dir" && python "$@") 2>&1 | tee "$AUDIT/$suite.log"
    python -m scripts.check_e2e log "$AUDIT/$suite.log"
}
suite() {
    run_tests "$1" "$2" -m unittest discover -s tests -p "test_${3:-$1}.py" -v -k test
}
books() (
    cd "$1"
    local file
    shift
    mkdir -p executed
    for file in "$@"; do
        python -m nbconvert --execute --to notebook --ExecutePreprocessor.kernel_name=mts \
            --ExecutePreprocessor.timeout=-1 --output-dir="$PWD/executed" "$file"
    done
)
check_import() (
    cd "$1"
    python -c 'from pathlib import Path
from importlib import import_module
import sys
for name in sys.argv[1:]:
    path = Path(import_module("src." + name).__file__).resolve()
    assert path.parent == Path.cwd() / "src", path
    print(path)' "${@:2}"
)
behavior_tests() {
    local name
    for name in session_prediction next_station user_behavior_predictor; do
        run_tests "$1$name" user_behavior "tests/test_$name.py"
    done
}
deliver() {
    python -m scripts.stage_dashboard --audit "$AUDIT"
}
check_import . tower_load clustering
check_import dashboard tower_load
python scripts/prepare_integration.py demo
if [[ "$mode" == full ]]; then
    : "${ZIP:?}"
    [[ "$ZIP" == /* && -f "$ZIP" ]]
    export MTS_SELECTION="$PWD/config/selection.json"
    # Ядро привязано к активному Python только на время этого запуска.
    export JUPYTER_PATH="$AUDIT/share/jupyter"
    python -m ipykernel install --prefix "$AUDIT" --name mts
    check_import user_behavior session_prediction next_station
    check_import . outage_bundle
    mkdir -p user_behavior/data/raw
    cp "$ZIP" user_behavior/data/raw/Shanghai-Telcome-Six-Months-DataSet.zip
    python scripts/prepare_integration.py raw
    (cd user_behavior && books . notebooks/0[1-4]_*.ipynb notebooks/08_*.ipynb)
    behavior_tests before-
    mkdir -p "$AUDIT/first/predictions"
    cp user_behavior/reports/user_behavior_final_summary.json "$AUDIT/first/"
    cp user_behavior/reports/predictions/*_test_predictions.parquet "$AUDIT/first/predictions/"
    mv user_behavior/executed/08_model_evaluation.ipynb user_behavior/executed/first_08_model_evaluation.ipynb
    (cd user_behavior && books . notebooks/0[5-8]_*.ipynb)
    behavior_tests ""
    python -m scripts.check_e2e compare "$AUDIT"
    (cd user_behavior && python -c 'from pathlib import Path
from src.evaluation import export_dashboard
export_dashboard(Path("reports"), Path("reports/predictions/dashboard"))')
    for test in event_keys duration_experiment station_experiment dashboard_sample; do
        suite "$test" user_behavior
    done
    python scripts/prepare_integration.py shared
    books . notebooks/tower_load_{eda,features}.ipynb
    python scripts/prepare_integration.py history
    suite before-tower . tower_load
    books . notebooks/tower_load_modeling.ipynb
    suite tower . tower_load
    python src/inspect_clustering_data.py
    python src/build_user_features.py
    run_tests before-clustering . tests/test_clustering.py
    for file in train_clustering compare_clustering clustering; do python "src/$file.py"; done
    run_tests clustering . tests/test_clustering.py
    books . notebooks/outage_{eda,detection,features}.ipynb
    python -m src.train_outage --selection "$MTS_SELECTION" --output-dir "$AUDIT/outage"
    books . notebooks/outage_{model,alerts}.ipynb
    python -m src.outage_bundle --bundle "$AUDIT/outage" --refresh
    for version in reference candidate; do
        out="$AUDIT/june"
        if [[ "$version" == reference ]]; then out="$AUDIT/june-reference"; fi
        (cd dashboard && python -m src.check_june --input ../user_behavior/data/interim \
            --mode "$version" --output "$out")
    done
    deliver
    python -m src.outage_bundle
    suite outage . 'outage*'
    python -m scripts.check_e2e before "$AUDIT"
    deliver
    python -m scripts.check_e2e after "$AUDIT"
    for test in validation_windows candidate_selection load_evaluation freeze_models e2e; do
        suite "$test" .
    done
    suite june dashboard
    suite anomaly_rules dashboard
else
    suite tower . tower_load
fi
suite integration . integration_data
suite dashboard dashboard 'dashboard*'
suite behavior_inference dashboard
# На занятом порту не проверяем и не останавливаем чужой сервер.
port="${MTS_PORT:-8501}"
url="http://127.0.0.1:$port"
python -c 'import socket, sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))' "$port"
python -m streamlit run dashboard/anomaly_dashboard.py --server.address=127.0.0.1 \
    --server.headless=true --server.port="$port" > "$AUDIT/streamlit.log" 2>&1 &
server=$!
stop_server() {
    kill "$server" 2>/dev/null || true
    wait "$server" || true
}
trap stop_server EXIT
for i in {1..60}; do
    kill -0 "$server"
    if curl --max-time 2 -fs "$url/_stcore/health" > "$AUDIT/health"; then break; fi
    sleep 1
done
test "$(cat "$AUDIT/health")" = ok
curl -fsS -o /dev/null -w '%{http_code}\n' "$url/" | tee "$AUDIT/http"
test "$(cat "$AUDIT/http")" = 200
kill -0 "$server"
python -m scripts.check_e2e "$mode" "$AUDIT"
