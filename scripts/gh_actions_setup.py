import argparse
import base64
import getpass
import json
import os
import urllib.error
import urllib.request

from nacl import encoding, public


def gh_req(method: str, url: str, token: str, payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        return e.code, body


def encrypt_secret(public_key_b64: str, secret_value: str) -> str:
    pk = public.PublicKey(public_key_b64.encode("utf-8"), encoding.Base64Encoder())
    sealed = public.SealedBox(pk).encrypt(secret_value.encode("utf-8"))
    return base64.b64encode(sealed).decode("utf-8")


def scope_base(repo: str, env: str | None) -> str:
    if env:
        return f"https://api.github.com/repos/{repo}/environments/{env}"
    return f"https://api.github.com/repos/{repo}/actions"


def upsert_variable(repo: str, env: str | None, token: str, name: str, value: str):
    base = scope_base(repo, env)
    status, _ = gh_req("GET", f"{base}/variables/{name}", token)
    if status == 200:
        st, out = gh_req("PATCH", f"{base}/variables/{name}", token, {"name": name, "value": value})
    else:
        st, out = gh_req("POST", f"{base}/variables", token, {"name": name, "value": value})
    if st not in (200, 201, 204):
        raise RuntimeError(f"Falha var {name} ({st}): {out}")
    print(f"[OK] var {name} (env={env or 'repo'}) -> HTTP {st}")


def upsert_secret(repo: str, env: str | None, token: str, name: str, value: str):
    base = scope_base(repo, env)
    st, key_data = gh_req("GET", f"{base}/secrets/public-key", token)
    if st != 200:
        raise RuntimeError(f"Falha public-key ({st}): {key_data}")
    encrypted = encrypt_secret(key_data["key"], value)
    payload = {"encrypted_value": encrypted, "key_id": key_data["key_id"]}
    st2, out2 = gh_req("PUT", f"{base}/secrets/{name}", token, payload)
    if st2 not in (201, 204):
        raise RuntimeError(f"Falha secret {name} ({st2}): {out2}")
    print(f"[OK] secret {name} (env={env or 'repo'}) -> HTTP {st2}")


def verify_scope(repo: str, env: str | None, token: str):
    base = scope_base(repo, env)
    label = f"env:{env}" if env else "repo"
    st_v, dv = gh_req("GET", f"{base}/variables", token)
    st_s, ds = gh_req("GET", f"{base}/secrets", token)
    print(f"=== Verify {label} ===")
    if st_v == 200:
        for v in dv.get("variables", []):
            print(f"  var {v['name']}={v['value']}")
    else:
        print(f"  vars HTTP {st_v}: {dv}")
    if st_s == 200:
        for s in ds.get("secrets", []):
            print(f"  sec {s['name']}")
    else:
        print(f"  secrets HTTP {st_s}: {ds}")


def prompt_required(label: str, secret: bool = False) -> str:
    while True:
        val = (getpass.getpass(f"{label}: ") if secret else input(f"{label}: ")).strip()
        if val:
            return val
        print("Valor obrigatorio.")


def prompt_default(label: str, default: str) -> str:
    val = input(f"{label} [{default}]: ").strip()
    return val or default


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="rodfloripa/Projeto116")
    p.add_argument("--env", default="databricks-prod")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--scope", choices=["env", "repo", "both"], default="env")
    p.add_argument("--script-path", default="")
    p.add_argument("--db-host", default="")
    p.add_argument("--db-token", default="")
    p.add_argument("--model-name", default="workspace.default.titanic_champion")
    p.add_argument("--endpoint-name", default="titanic-classifier-endpoint")
    p.add_argument("--config-path", default="config.yaml")
    p.add_argument("--warehouse-id", default="")
    args = p.parse_args()

    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if args.interactive:
        if not gh_token:
            gh_token = prompt_required("GITHUB_TOKEN (PAT)", secret=True)
        script_path = prompt_required("DATABRICKS_SCRIPT_PATH (ex: /Workspace/.../pipeline_spark.py)")
        db_host = prompt_required("DATABRICKS_HOST (ex: https://dbc-xxxx.cloud.databricks.com)")
        db_token = prompt_required("DATABRICKS_TOKEN", secret=True)
        model_name = prompt_default("DATABRICKS_MODEL_NAME", args.model_name)
        endpoint_name = prompt_default("DATABRICKS_ENDPOINT_NAME", args.endpoint_name)
        config_path = prompt_default("DATABRICKS_CONFIG_PATH", args.config_path)
        warehouse_id = input("DATABRICKS_WAREHOUSE_ID (opcional, Enter p/ vazio): ").strip()
        scope = prompt_default("Escopo [env/repo/both]", args.scope)
    else:
        script_path = args.script_path.strip()
        db_host = args.db_host.strip()
        db_token = args.db_token.strip()
        model_name = args.model_name.strip()
        endpoint_name = args.endpoint_name.strip()
        config_path = args.config_path.strip()
        warehouse_id = args.warehouse_id.strip()
        scope = args.scope

    if not gh_token:
        raise RuntimeError("Defina GITHUB_TOKEN no ambiente ou use --interactive.")
    if not script_path or not db_host or not db_token:
        raise RuntimeError("DATABRICKS_SCRIPT_PATH, DATABRICKS_HOST e DATABRICKS_TOKEN sao obrigatorios.")

    scopes = []
    if scope in ("env", "both"):
        scopes.append(args.env)
    if scope in ("repo", "both"):
        scopes.append(None)

    for env in scopes:
        upsert_variable(args.repo, env, gh_token, "DATABRICKS_SCRIPT_PATH", script_path)
        upsert_variable(args.repo, env, gh_token, "DATABRICKS_MODEL_NAME", model_name)
        upsert_variable(args.repo, env, gh_token, "DATABRICKS_ENDPOINT_NAME", endpoint_name)
        upsert_variable(args.repo, env, gh_token, "DATABRICKS_CONFIG_PATH", config_path)
        if warehouse_id:
            upsert_variable(args.repo, env, gh_token, "DATABRICKS_WAREHOUSE_ID", warehouse_id)
        upsert_secret(args.repo, env, gh_token, "DATABRICKS_HOST", db_host)
        upsert_secret(args.repo, env, gh_token, "DATABRICKS_TOKEN", db_token)
        verify_scope(args.repo, env, gh_token)


if __name__ == "__main__":
    main()
