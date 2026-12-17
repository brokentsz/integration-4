"""Tiny MLflow REST helper for the acceptance script (stdlib only, runs on the host).

    python scripts/mlflow_q.py runs house-price         # parent/child/final run overview
    python scripts/mlflow_q.py artifacts <run_id>
    python scripts/mlflow_q.py inputs <run_id>
    python scripts/mlflow_q.py alias house-price prod   # -> version
    python scripts/mlflow_q.py set-alias house-price prod 3
    python scripts/mlflow_q.py versions house-price
    python scripts/mlflow_q.py monitoring
"""

import json
import os
import sys
import urllib.parse
import urllib.request

BASE = os.getenv("MLFLOW_URL", "http://localhost:5000")


def call(method: str, endpoint: str, body: dict | None = None, **params) -> dict:
    url = f"{BASE}/api/2.0/mlflow/{endpoint}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def experiment_id(name: str) -> str:
    return call("GET", "experiments/get-by-name", experiment_name=name)["experiment"]["experiment_id"]


def search(exp: str) -> list[dict]:
    out, token = [], None
    while True:
        body = {"experiment_ids": [experiment_id(exp)], "max_results": 1000}
        if token:
            body["page_token"] = token
        r = call("POST", "runs/search", body)
        out += r.get("runs", [])
        token = r.get("next_page_token")
        if not token:
            return out


def tags(run: dict) -> dict:
    return {t["key"]: t["value"] for t in run["data"].get("tags", [])}


def metrics(run: dict) -> dict:
    return {m["key"]: m["value"] for m in run["data"].get("metrics", [])}


def main(cmd: str, *args: str) -> None:
    if cmd == "runs":
        runs = search(args[0])
        parents = [r for r in runs if tags(r).get("mlflow.runName", "").startswith("xgboost-optuna")]
        for p in parents:
            pid = p["info"]["run_id"]
            children = [r for r in runs if tags(r).get("mlflow.parentRunId") == pid]
            print(f"parent run {tags(p)['mlflow.runName']} {pid}: {len(children)} nested child runs, "
                  f"best_cv_r2={metrics(p).get('best_cv_r2'):.4f}")
        for r in runs:
            name = tags(r).get("mlflow.runName", "")
            if name in ("xgboost-final", "ridge-baseline"):
                m = metrics(r)
                print(f"{name:15s} {r['info']['run_id']} R2={m['test_r2']:.4f} MAE={m['test_mae']:.0f} "
                      f"RMSE={m['test_rmse']:.0f} MAPE={100 * m['test_mape']:.2f}%")
    elif cmd == "final-run":
        runs = [r for r in search(args[0]) if tags(r).get("mlflow.runName") == "xgboost-final"]
        print(runs[0]["info"]["run_id"])   # newest first
    elif cmd == "artifacts":
        def walk(path=""):
            r = call("GET", "artifacts/list", run_id=args[0], path=path)
            for f in r.get("files", []):
                if f.get("is_dir"):
                    yield from walk(f["path"])
                else:
                    yield f["path"], f.get("file_size")
        for p, size in walk():
            print(f"  {p} ({size} B)")
    elif cmd == "inputs":
        run = call("GET", "runs/get", run_id=args[0])["run"]
        for di in run.get("inputs", {}).get("dataset_inputs", []):
            d = di["dataset"]
            ctx = {t["key"]: t["value"] for t in di.get("tags", [])}
            print(f"  dataset name={d['name']} digest={d['digest']} context={ctx.get('mlflow.data.context')} "
                  f"source_type={d.get('source_type')}")
    elif cmd == "alias":
        print(call("GET", "registered-models/alias", name=args[0], alias=args[1])["model_version"]["version"])
    elif cmd == "set-alias":
        call("POST", "registered-models/alias", {"name": args[0], "alias": args[1], "version": args[2]})
        print(f"@{args[1]} -> v{args[2]}")
    elif cmd == "versions":
        r = call("GET", "registered-models/get", name=args[0])["registered_model"]
        aliases = {}
        for a in r.get("aliases", []):
            aliases.setdefault(a["version"], []).append("@" + a["alias"])
        for v in sorted(call("GET", "model-versions/search", filter=f"name='{args[0]}'")["model_versions"],
                        key=lambda v: int(v["version"])):
            run = call("GET", "runs/get", run_id=v["run_id"])["run"]
            print(f"  v{v['version']} run={v['run_id']} ({tags(run).get('mlflow.runName')}) "
                  f"{' '.join(aliases.get(v['version'], []))}")
    elif cmd == "last-run":
        print(search(args[0])[0]["info"]["run_id"])
    elif cmd == "monitoring":
        for r in search("monitoring")[:3]:
            t, m = tags(r), metrics(r)
            print(f"  {t.get('mlflow.runName')} {r['info']['run_id']} status={t.get('status')} "
                  f"drift_detected={t.get('drift_detected')} model_version={t.get('model_version')} "
                  f"metrics={ {k: round(v, 4) for k, v in sorted(m.items())} }")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
