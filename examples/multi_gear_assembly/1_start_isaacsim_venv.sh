#!/usr/bin/env bash
set -e

unset PYTHONPATH
unset AMENT_PREFIX_PATH

export ROS_DISTRO=humble
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_NAME=$(basename "${SCRIPT_DIR}")
ROOT_DIR="${SCRIPT_DIR}/../../"

cd "${ROOT_DIR}"

source .venv/bin/activate

uv run simulation/sim_main.py --experiment_name="${EXPERIMENT_NAME}" --enable_cameras
