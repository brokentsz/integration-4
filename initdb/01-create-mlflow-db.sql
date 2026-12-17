-- Executed by the postgres entrypoint ONLY when the data volume is empty
-- (first initialisation). For an already initialised volume run manually:
--   docker compose exec postgres psql -U orders -d orders -c "CREATE DATABASE mlflow;"
CREATE DATABASE mlflow;
