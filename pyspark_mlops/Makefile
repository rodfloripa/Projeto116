
REPO ?= rodfloripa/Projeto116
GH_ENV ?= databricks-prod

# --- gh-mlops-setup ---
REPO ?= rodfloripa/Projeto116
GH_ENV ?= databricks-prod
SHELL := /bin/bash
.ONESHELL:

ENV_MLOPS ?= .env.mlops
GH_NACL_VENV ?= /tmp/gh_nacl_venv

.PHONY: gh-mlops-setup
gh-mlops-setup:
	set -euo pipefail
	test -f "$(ENV_MLOPS)" || { echo "Crie $(ENV_MLOPS) antes de rodar."; exit 1; }
	set -a
	source "./$(ENV_MLOPS)"
	set +a
	if [ ! -x "$(GH_NACL_VENV)/bin/python" ] || ! "$(GH_NACL_VENV)/bin/python" -c "import nacl" 2>/dev/null; then
		rm -rf "$(GH_NACL_VENV)"
		python3 -m venv "$(GH_NACL_VENV)"
		"$(GH_NACL_VENV)/bin/pip" install -q pynacl
	fi
	"$(GH_NACL_VENV)/bin/python" scripts/gh_actions_setup.py \
		--repo "$${REPO:-rodfloripa/Projeto116}" \
		--env "$${GH_ENV:-databricks-prod}" \
		--scope "$${GH_SCOPE:-env}" \
		--script-path "$$DATABRICKS_SCRIPT_PATH" \
		--db-host "$$DATABRICKS_HOST" \
		--db-token "$$DATABRICKS_TOKEN" \
		--model-name "$${DATABRICKS_MODEL_NAME:-workspace.default.titanic_champion}" \
		--endpoint-name "$${DATABRICKS_ENDPOINT_NAME:-titanic-classifier-endpoint}" \
		--config-path "$${DATABRICKS_CONFIG_PATH:-config.yaml}" \
		--warehouse-id "$${DATABRICKS_WAREHOUSE_ID:-}"
