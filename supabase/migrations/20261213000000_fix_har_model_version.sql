-- HAR forecasts were logged with the XGBoost version label ("xgboost-<snapshot>") because the daily
-- job stamped one version on every row. The forecasts themselves are correct; only the label is fixed,
-- so predictions in the live record are not rewritten.
update public.forecasts
set model_version = 'har-' || substring(model_version from length('xgboost-') + 1)
where model = 'har' and model_version like 'xgboost-%';
