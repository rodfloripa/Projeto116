import json
import os
import sys
import urllib.request
import urllib.parse

host = os.environ.get("DATABRICKS_HOST", "").rstrip("/")
token = os.environ.get("DATABRICKS_TOKEN", "")

if not host or not token:
    print("DATABRICKS_HOST ou DATABRICKS_TOKEN ausente.")
    sys.exit(0)

headers = {"Authorization": f"Bearer {token}"}

def api_get(path: str):
    req = urllib.request.Request(f"{host}{path}", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")

job_id = ""
for cand in ("job.json", "pyspark_mlops/job.json"):
    if os.path.exists(cand):
        try:
            job_id = str(json.load(open(cand, encoding="utf-8")).get("job_id", ""))
            if job_id:
                break
        except Exception:
            pass

query = f"/api/2.1/jobs/runs/list?job_id={urllib.parse.quote(job_id)}&limit=1" if job_id else "/api/2.1/jobs/runs/list?limit=1"

try:
    status, body = api_get(query)
    print(f"RUNS_LIST HTTP={status}")
    data = json.loads(body)
except Exception as exc:
    print(f"Falha ao listar runs: {exc}")
    sys.exit(0)

runs = data.get("runs", [])
if not runs:
    print("Nenhum run encontrado.")
    sys.exit(0)

run_id = runs[0].get("run_id")
print(f"PARENT_RUN_ID={run_id}")

try:
    status, detail_body = api_get(f"/api/2.1/jobs/runs/get?run_id={run_id}")
    print(f"RUN_GET HTTP={status}")
    detail = json.loads(detail_body)
except Exception as exc:
    print(f"Falha ao buscar detalhes do run: {exc}")
    sys.exit(0)

target_task_run_id = None
for t in detail.get("tasks", []):
    st = t.get("state", {})
    key = t.get("task_key")
    t_run_id = t.get("run_id")
    print(f"TASK {key} run_id={t_run_id} result={st.get('result_state')} | {st.get('state_message', '')}")
    if key == "train_gate_deploy" and t_run_id:
        target_task_run_id = t_run_id

if target_task_run_id:
    try:
        status, out_body = api_get(f"/api/2.1/jobs/runs/get-output?run_id={target_task_run_id}")
        print(f"GET_OUTPUT HTTP={status}")
        print(json.dumps(json.loads(out_body), indent=2, ensure_ascii=False))
    except Exception as exc:
        print(f"Falha ao buscar get-output: {exc}")
