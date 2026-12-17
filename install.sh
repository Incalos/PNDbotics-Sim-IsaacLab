#!/usr/bin/env bash
set -euo pipefail

if ! grep -qiE 'ubuntu|debian' /etc/os-release 2>/dev/null; then
    echo "ERROR: This script only supports Ubuntu/Debian systems." >&2
    exit 1
fi

CUDA_VERSION=""
if command -v nvidia-smi &>/dev/null; then
    CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
fi

if [ -z "$CUDA_VERSION" ] && [ -f /usr/local/cuda/version.txt ]; then
    CUDA_VERSION=$(cat /usr/local/cuda/version.txt 2>/dev/null | grep -oP '[\d.]+' || true)
fi

if [ -z "$CUDA_VERSION" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    CUDA_VERSION=$(/usr/local/cuda/bin/nvcc --version 2>/dev/null | grep -oP 'release \K[\d.]+' || true)
fi

if [ -z "$CUDA_VERSION" ]; then
    echo "ERROR: CUDA not found. Please install CUDA 12.8 or higher." >&2
    exit 1
fi

CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
CUDA_MINOR=$(echo "$CUDA_VERSION" | cut -d. -f2)

if [ "$CUDA_MAJOR" -lt 12 ] || { [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -lt 8 ]; }; then
    echo "ERROR: CUDA version $CUDA_VERSION detected. CUDA 12.8 or higher is required." >&2
    exit 1
fi

echo "System check passed: Ubuntu/Debian with CUDA $CUDA_VERSION"

PROJECT_ROOT="$(pwd)"
DEPENDENCIES_DIR="${PROJECT_ROOT}/dependencies"

echo "==> [1/7] Checking and installing uv package manager..."
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv &>/dev/null; then
        echo "ERROR: uv installation failed or not in PATH." >&2
        exit 1
    fi
else
    echo "    uv is already installed: $(uv --version)"
fi

echo "==> [2/7] Checking system dependencies for PyTurboJPEG and aiortc..."
REQUIRED_PACKAGES=(
    libturbojpeg0-dev
    libssl-dev
    libffi-dev
    python3-dev
    ffmpeg
    libavdevice-dev
    libavfilter-dev
    libavformat-dev
    libavcodec-dev
    libswresample-dev
    libswscale-dev
    libavutil-dev
)

MISSING_PACKAGES=()
for pkg in "${REQUIRED_PACKAGES[@]}"; do
    if ! dpkg -s "$pkg" &>/dev/null; then
        MISSING_PACKAGES+=("$pkg")
    fi
done

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
    echo "    Installing missing packages: ${MISSING_PACKAGES[*]}"
    sudo apt-get update -qq
    sudo apt-get install -y -qq "${MISSING_PACKAGES[@]}"
else
    echo "    All system dependencies for PyTurboJPEG and aiortc are already installed."
fi

echo "==> [3/7] Installing project dependencies from uv.lock..."
cd "${PROJECT_ROOT}"
if [ -f "uv.lock" ]; then
    uv sync --locked
    source .venv/bin/activate
else
    echo "WARNING: uv.lock not found in ${PROJECT_ROOT}. Skipping dependency sync."
fi

echo "==> [4/7] Setting up dependencies directory and building Eclipse Cyclone DDS..."
mkdir -p "${DEPENDENCIES_DIR}"
cd "${DEPENDENCIES_DIR}"

if [ ! -d "cyclonedds" ]; then
    git clone https://github.com/eclipse-cyclonedds/cyclonedds.git
fi

cd cyclonedds
mkdir -p build install
cd build
cmake .. -DCMAKE_INSTALL_PREFIX=../install
cmake --build . --target install

export CYCLONEDDS_HOME="${DEPENDENCIES_DIR}/cyclonedds/install"

echo "==> [5/7] Cloning and configuring pnd_sdk_python..."
cd "${DEPENDENCIES_DIR}"

if [ ! -d "pnd_sdk_python" ]; then
    git clone https://github.com/pndbotics/pnd_sdk_python.git
fi

cd pnd_sdk_python

python3 <<'PATCH_SCRIPT'
import pathlib, re
setup_py = pathlib.Path("setup.py")
content = setup_py.read_text()
content = re.sub(r'(python_requires\s*=\s*)["\'][^"\']+["\']', r'\1"==3.11"', content)
content = re.sub(r'(["\'])cyclonedds==[^"\']+(["\'])', r'\1cyclonedds\2', content)
setup_py.write_text(content)
PATCH_SCRIPT

uv pip install -e .

echo "==> [6/7] Generating SSL certificates for simulation/utils..."
UTILS_DIR="${PROJECT_ROOT}/simulation/utils"
CERTS_DIR="${UTILS_DIR}/certificates"
mkdir -p "${CERTS_DIR}"
cd "${CERTS_DIR}"

if [ ! -f "key.pem" ] || [ ! -f "cert.pem" ]; then
    openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
        -keyout key.pem -out cert.pem \
        -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost"
else
    echo "    SSL certificates already exist in: ${CERTS_DIR}"
fi

echo "==> [7/7] Setup complete!"
echo "    Project root:       ${PROJECT_ROOT}"
echo "    Dependencies dir:   ${DEPENDENCIES_DIR}"
echo "    CYCLONEDDS_HOME:    ${CYCLONEDDS_HOME}"
echo "    Certificates dir:   ${CERTS_DIR}"