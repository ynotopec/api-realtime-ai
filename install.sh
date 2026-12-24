#!/bin/bash
set -e

pythonVersion=python3

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
pythonDir=~/"venv/$(basename "${DIR}")"
cd "$DIR"

echo "[INSTALL] Setting up virtualenv in ${pythonDir}"
mkdir -p "${pythonDir}"
${pythonVersion} -m venv "${pythonDir}"

# Install dependencies
"${pythonDir}/bin/python" -m pip cache purge
"${pythonDir}/bin/python" -m pip install -U pip wheel 'setuptools<81'
"${pythonDir}/bin/python" -m pip install -U -r requirements.txt
