# training_service

Training only (no serving code). Dataset: `data/ames_train.csv` — Kaggle
"House Prices" `train.csv` reduced to GrLivArea, TotalBsmtSF, GarageArea,
YearBuilt, OverallQual, MSZoning, SalePrice (1460 rows).

```bash
docker compose run --rm trainer             # N_TRIALS=20 by default
docker compose run --rm -e N_TRIALS=30 trainer
```
