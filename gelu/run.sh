#!/usr/bin/env bash
set -e

CANN_HOME=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}
RUN_MODE=${ASC_RUN_MODE:-sim}
ARCH=${ASC_ARCH:-dav-2201}
BUILD_DIR=${BUILD_DIR:-build-sim}

source "${CANN_HOME}/set_env.sh"

cmake -G Ninja \
    -S . \
    -B "${BUILD_DIR}" \
    -DCMAKE_ASC_ARCHITECTURES="${ARCH}" \
    -DCMAKE_ASC_RUN_MODE="${RUN_MODE}" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}"

mkdir -p "${BUILD_DIR}/logs"
export CAMODEL_LOG_PATH="$PWD/${BUILD_DIR}/logs"

"./${BUILD_DIR}/gelu"

python3 errors.py gelu_errors.csv plots_errors

python3 graphs.py gelu_metrics.csv plots
