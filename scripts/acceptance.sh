#!/usr/bin/env bash
# Practice 4 acceptance tests T1-T19 (+ R3.4 replacement and R3.5 rollback).
# Usage (repository root, fresh state):
#   docker compose down -v && bash scripts/acceptance.sh 2>&1 | tee acceptance.log
set -u
export MSYS_NO_PATHCONV=1
P="docker compose"
API=localhost:8000
Q="python scripts/mlflow_q.py"
ORDER='{"client_name":"John Smith","gr_liv_area":1800,"total_bsmt_sf":1000,"garage_area":500,"year_built":2005,"overall_qual":7,"ms_zoning":"RL"}'
hr(){ echo; echo "===== $*  [$(date +%H:%M:%S)]"; }
J(){ python -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
H(){ echo "Authorization: Bearer $TOKEN"; }
fget(){ $P exec -T forecast-api python -c "import urllib.request as u,sys; print(u.urlopen('http://localhost:8001$1').read().decode())"; }
fpredict(){ $P exec -T forecast-api python -c "import urllib.request as u,json; r=u.Request('http://localhost:8001/predict', data=json.dumps($1).encode(), headers={'Content-Type':'application/json'}); print(u.urlopen(r).read().decode())"; }
P1='{"gr_liv_area":1800,"total_bsmt_sf":1000,"garage_area":500,"year_built":2005,"overall_qual":7,"ms_zoning":"RL"}'
P2='{"gr_liv_area":2500,"total_bsmt_sf":1500,"garage_area":700,"year_built":2008,"overall_qual":9,"ms_zoning":"RL"}'
wait_health(){ for i in $(seq 1 60); do $P exec -T forecast-api python -c "import urllib.request as u; u.urlopen('http://localhost:8001/health')" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
wait_order(){ for i in $(seq 1 20); do s=$(curl -s $API/orders/$1 -H "$(H)" | J 'd["status"]'); [ "$s" != "pending" ] && break; sleep 1; done; }

hr "T1 docker compose config"
CFG=$($P --profile train config --format json)
echo "$CFG" | python -c '
import json,sys; d=json.load(sys.stdin); s=d["services"]
print("mlflow image:", s["mlflow"].get("image"), "| build:", s["mlflow"]["build"]["context"].split("\\")[-1].split("/")[-1], "(FROM ghcr.io/mlflow/mlflow:v3.1.0)")
print("mlartifacts mounted into:", [n for n,v in s.items() for m in v.get("volumes",[]) if m.get("source")=="mlartifacts"])
print("trainer profiles:", s["trainer"].get("profiles"))
for n in ("forecast-api","redis","orders-worker","postgres"): print(f"{n} ports:", s[n].get("ports"))
print("published:", {n: [p["published"]+"->"+str(p["target"]) for p in v["ports"]] for n,v in s.items() if v.get("ports")})'
echo "plaintext db_password in config: $(echo "$CFG" | grep -c "$(cat secrets/db_password)")"

hr "T2 docker compose up -d (trainer must not start)"
$P up -d --build 2>&1 | grep -E "Started|Healthy|Error" | sort -u | tail -8
sleep 5; $P ps -a --format '{{.Service}} | {{.Status}}'
echo "(forecast-api exits on a fresh system: no model registered yet -> see T17 / README startup order)"

hr "T3 docker compose run --rm trainer"
$P run --rm trainer 2>&1 | grep -E "trainer:|Trial .* finished" | tee trainer.log | grep -E "trainer:|Trial (0|19) "
$Q runs house-price
$Q versions house-price

hr "start forecast-api after training"
$P up -d forecast-api 2>&1 | tail -1; wait_health && echo "forecast-api healthy"
FINAL=$($Q final-run house-price)

hr "T4 artifacts of the final run $FINAL"
$Q artifacts $FINAL
echo "model (MLflow 3 stores it as a LoggedModel linked to the run; runs:/<id>/model resolves to it):"
$P exec -T forecast-api python -c "
import mlflow
mi = mlflow.models.get_model_info('runs:/$FINAL/model')
print('  model_uri:', mi.model_uri, '| flavors:', list(mi.flavors))
print('  signature inputs :', mi.signature.inputs.to_dict())
print('  signature outputs:', mi.signature.outputs.to_dict())
print('  files:', sorted(f.path for f in mlflow.artifacts.list_artifacts(mi.model_uri)))"

hr "T5 dataset input of the final run"
$Q inputs $FINAL

hr "T6 GET /health (inside the network) vs registry alias"
fget /health
echo "registry: models:/house-price@prod -> v$($Q alias house-price prod)"

hr "T7 forecast port from the host"
curl -s -m 3 localhost:8001/health; echo "curl exit=$? (7 = connection refused)"

hr "T8 GET /model/data-stats vs artifact data_stats.json of the @prod run"
$P exec -T forecast-api python -c "
import json, urllib.request as u, mlflow
from mlflow import MlflowClient
api = json.loads(u.urlopen('http://localhost:8001/model/data-stats').read())
mv = MlflowClient().get_model_version_by_alias('house-price', 'prod')
art = json.load(open(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path='data_stats.json')))
print('HTTP 200, keys:', list(api)); print('n_rows', api['n_rows'], '| target skew before/after:', api['target']['skew_before'], api['target']['skew_after_log1p'])
print('identical to artifact of run', mv.run_id, ':', api == art)"

U="user$RANDOM"
curl -s -o /dev/null -X POST $API/auth/register -H 'Content-Type: application/json' -d "{\"username\":\"$U\",\"password\":\"S3cret-pass\"}"
TOKEN=$(curl -s -X POST $API/auth/login -d "username=$U&password=S3cret-pass" | J 'd["access_token"]')

hr "T9 POST /orders with a valid token"
R=$(curl -s -w '\n%{http_code}' -X POST $API/orders -H "$(H)" -H 'Content-Type: application/json' -d "$ORDER")
echo "$R" | tail -1; echo "$R" | head -1 | J '{k: d[k] for k in ("id","status","predicted_price","model_version")}'
OID=$(echo "$R" | head -1 | J 'd["id"]')

hr "T10 after the worker processes the order"
wait_order $OID
HV=$(fget /health | J 'd["model_version"]')
echo "order: $(curl -s $API/orders/$OID -H "$(H)" | J 'd["status"], d["predicted_price"], d["model_version"]'), /health version: $HV"
echo "DB: $($P exec -T postgres psql -U orders -d orders -tAc "select id, status, round(predicted_price::numeric,2), model_version from orders where id=$OID")"

hr "T11 GET /orders/{id} and GET /orders include model_version"
curl -s $API/orders/$OID -H "$(H)" | J '"model_version" in d, d["model_version"]'
curl -s "$API/orders?limit=1" -H "$(H)" | J '"model_version" in d[0]'

hr "T12 PATCH /orders/$OID with property parameters"
curl -s -w ' [%{http_code}]\n' -X PATCH $API/orders/$OID -H "$(H)" -H 'Content-Type: application/json' -d '{"gr_liv_area":2500,"overall_qual":9}' | cut -c1-400
wait_order $OID; echo "after worker: $(curl -s $API/orders/$OID -H "$(H)" | J 'd["status"], d["predicted_price"], d["model_version"]')"

hr "T13 POST /orders/batch (10 items)"
ITEMS=$(python -c "import json; print(json.dumps([dict(json.loads('$ORDER'), gr_liv_area=1000+150*i) for i in range(10)]))")
curl -s -w '\n%{http_code}\n' -X POST $API/orders/batch -H "$(H)" -H 'Content-Type: application/json' -d "$ITEMS" | python -c "
import json,sys; lines=sys.stdin.read().split(chr(10)); d=json.loads(lines[0]); print(lines[1], 'total', d['total'], 'priced', d['priced']); [print(' ', r) for r in d['results'][:3]]"

hr "T14 GET /orders without a token"
curl -s -i $API/orders | grep -iE '^HTTP|www-authenticate'

hr "T15 restart forecast-api (no rebuild)"
IMG1=$(docker inspect --format '{{.Image}}' $($P ps -q forecast-api))
$P restart forecast-api >/dev/null 2>&1; wait_health
IMG2=$(docker inspect --format '{{.Image}}' $($P ps -q forecast-api))
echo "image unchanged: $([ "$IMG1" = "$IMG2" ] && echo yes) ; /health: $(fget /health)"
R=$(curl -s -X POST $API/orders -H "$(H)" -H 'Content-Type: application/json' -d "$ORDER"); O2=$(echo "$R" | J 'd["id"]'); wait_order $O2
echo "new order $O2: $(curl -s $API/orders/$O2 -H "$(H)" | J 'd["status"], d["predicted_price"], d["model_version"]')"

hr "R3.4 model replacement without rebuilding the forecast image: retrain -> register -> alias -> restart"
$P run --rm trainer 2>&1 | grep -E "trainer: (registered|done|final)"
$Q versions house-price
$P restart forecast-api >/dev/null 2>&1; wait_health
IMG3=$(docker inspect --format '{{.Image}}' $($P ps -q forecast-api))
echo "image unchanged: $([ "$IMG1" = "$IMG3" ] && echo yes) ; /health: $(fget /health)"

hr "T16 / R3.5 rollback experiment"
PROD=$($Q alias house-price prod); BASE=$($Q alias house-price baseline)
echo "t0 $(date +%T) @prod=v$PROD  /health=$(fget /health | J 'd["model_version"]')"
echo "    predict P1: $(fpredict "$P1" | J 'd["predicted_price"], d["model_version"]')   P2: $(fpredict "$P2" | J 'd["predicted_price"]')"
echo "t1 $(date +%T) promote second version: $($Q set-alias house-price prod $BASE)"; $P restart forecast-api >/dev/null 2>&1; wait_health
echo "t2 $(date +%T) after restart /health=$(fget /health | J 'd["model_version"]')"
echo "    predict P1: $(fpredict "$P1" | J 'd["predicted_price"], d["model_version"]')   P2: $(fpredict "$P2" | J 'd["predicted_price"]')"
R=$(curl -s -X POST $API/orders -H "$(H)" -H 'Content-Type: application/json' -d "$ORDER"); O3=$(echo "$R" | J 'd["id"]'); wait_order $O3
echo "    order $O3 priced by: $(curl -s $API/orders/$O3 -H "$(H)" | J 'd["predicted_price"], d["model_version"]')"
echo "t3 $(date +%T) rollback: $($Q set-alias house-price prod $PROD)"; $P restart forecast-api >/dev/null 2>&1; wait_health
echo "t4 $(date +%T) after restart /health=$(fget /health | J 'd["model_version"]')"
echo "    predict P1: $(fpredict "$P1" | J 'd["predicted_price"], d["model_version"]')   P2: $(fpredict "$P2" | J 'd["predicted_price"]')"
echo "    data-stats follows the version: n_rows=$(fget /model/data-stats | J 'd["n_rows"]')"

hr "T17 MODEL_ALIAS=nonexistent -> fail-fast"
$P run --rm --no-deps -e MODEL_ALIAS=nonexistent forecast-api 2>&1 | grep -E "FATAL|Error|exit" | head -3
echo "exit code: ${PIPESTATUS[0]}"

hr "T18 forecast image content and .env"
docker run --rm --entrypoint sh $(docker inspect --format '{{.Config.Image}}' $($P ps -q forecast-api)) -c 'echo "/app:"; ls /app; echo "/app/app:"; ls /app/app; echo "csv files: $(find / -name "*.csv" -path "*ames*" 2>/dev/null | wc -l)"; echo "train.py: $(find /app -name "train*.py" -not -path "*/.venv/*" | wc -l)"; echo "model.pkl: $(find / -name model.pkl 2>/dev/null | wc -l)"'
echo "MODEL_VERSION in .env: $(grep -c '^MODEL_VERSION' .env)  | MODEL_NAME/ALIAS: $(grep -E '^MODEL_(NAME|ALIAS)' .env | tr '\n' ' ')"

hr "T19 bonus: drift monitoring job"
$P exec -T orders-worker python -m app.enqueue drift
sleep 25
$P logs orders-worker --since 40s 2>&1 | grep -E "drift" | grep -v "enqueued" | tail -3
$Q monitoring
MON=$($Q last-run monitoring)
$Q artifacts $MON
