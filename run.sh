#!/bin/bash

serverAddress=$1
portNumber=$2

pythonVersion=python3

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
pythonDir=~/"venv/$(basename "${DIR}")"
cd "$DIR"

deactivate 2>/dev/null

# Install dependencies only if the virtualenv is missing or incomplete
if [ ! -x "${pythonDir}/bin/python" ] || \
   ! "${pythonDir}/bin/python" -c 'import fastapi, uvicorn, requests, numpy, webrtcvad, websockets' 2>/dev/null; then
  "${DIR}/install.sh" || exit 1
fi
source "${pythonDir}"/bin/activate

export HF_HUB_DISABLE_TELEMETRY=1
if [ ! -z "${serverAddress}" ] ;then
  export GRADIO_SERVER_NAME="${serverAddress}"
  export SERVER_NAME="${serverAddress}"
fi
if [ ! -z "${portNumber}" ] ;then
  export GRADIO_SERVER_PORT="${portNumber}"
  export SERVER_PORT="${portNumber}"
  export BACK_PORT=$((SERVER_PORT + 1))
fi
export CUDA_LAUNCH_BLOCKING=1

# Charger les variables d'environnement depuis .env
if [ -f ".env" ]; then
#  export $(grep -v '^#' .env | xargs)
  set -a
  source .env
  set +a
else
  echo ".env file not found!"
  exit 1
fi

${pythonVersion} app.py $([ ! -z "${serverAddress}" ] && echo --host ${serverAddress}) $([ ! -z "${portNumber}" ] && echo --port ${portNumber})
#${pythonVersion} -m streamlit run app.py --browser.gatherUsageStats false $([ ! -z "${serverAddress}" ] && echo --server.address ${serverAddress}) $([ ! -z "${portNumber}" ] && echo --server.port ${portNumber})
#${pythonVersion} -m uvicorn app:app --reload $([ ! -z "${serverAddress}" ] && echo --host ${serverAddress}) $([ ! -z "${portNumber}" ] && echo --port ${portNumber})
#${pythonVersion} back.py
