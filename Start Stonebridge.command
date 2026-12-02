#!/bin/zsh
set -e
cd -- "${0:A:h}"

if [[ "$(curl -fsS --max-time 1 http://127.0.0.1:8585/health 2>/dev/null)" == "stonebridge-semantic-search" ]]; then
    open http://127.0.0.1:8585/
elif [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python app.py --open
else
    export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"
    exec uv run --locked python app.py --open
fi
