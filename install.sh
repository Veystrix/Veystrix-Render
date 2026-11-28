#!/usr/bin/env bash
set -euo pipefail

VERSION="0.1.0"
TARBALL_URL="https://github.com/Veystrix/Veystrix-Render/archive/refs/tags/v${VERSION}.tar.gz"
INSTALL_ROOT="${HOME}/.veystrix-render"
VENV_DIR="${INSTALL_ROOT}/venv"
BIN_DIR="${VEYSTRIX_RENDER_BIN_DIR:-${HOME}/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "${OS}" != "Darwin" || "${ARCH}" != "arm64" ]]; then
  echo "Error: Veystrix-Render requires macOS on Apple Silicon (Darwin arm64). Detected: ${OS} ${ARCH}" >&2
  exit 1
fi

find_python() {
  for cand in python3.12 python3.13 python3.11 python3; do
    if command -v "${cand}" >/dev/null 2>&1; then
      if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
        command -v "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

mkdir -p "${INSTALL_ROOT}" "${BIN_DIR}"

if command -v uv >/dev/null 2>&1; then
  echo "Creating virtual environment at ${VENV_DIR} with uv..."
  if PYTHON_BIN="$(find_python)"; then
    uv venv --python "${PYTHON_BIN}" "${VENV_DIR}"
  else
    uv venv --python 3.12 "${VENV_DIR}"
  fi
  echo "Installing Veystrix-Render v${VERSION}..."
  uv pip install --python "${VENV_DIR}/bin/python" "${TARBALL_URL}"
else
  PYTHON_BIN="$(find_python)" || {
    echo "Error: Python 3.11+ (e.g. python3.12, python3.13, or python3.11) or uv is required." >&2
    exit 1
  }
  echo "Creating virtual environment at ${VENV_DIR} with ${PYTHON_BIN}..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip
  echo "Installing Veystrix-Render v${VERSION}..."
  "${VENV_DIR}/bin/pip" install "${TARBALL_URL}"
fi

ln -sf "${VENV_DIR}/bin/veystrix-render" "${BIN_DIR}/veystrix-render"

echo ""
echo "Installed veystrix-render v${VERSION} to ${BIN_DIR}/veystrix-render"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "Note: Add ${BIN_DIR} to your PATH, e.g.:"
  echo "  export PATH=\"${BIN_DIR}:\$PATH\""
fi
echo ""
echo "Next steps:"
echo "  veystrix-render doctor"
echo "  veystrix-render download"
echo "  veystrix-render web"
