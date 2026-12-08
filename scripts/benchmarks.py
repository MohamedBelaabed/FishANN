"""Statistical and machine-learning benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.gam.api import GLMGam, BSplines
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from workflow import load_data, random_split, FEATURES, mlp, metrics, raw

CORE = ['Mois', 'SST', 'Chla', 'No3', 'O2', 'Po4', 'Secchi', 'Density', 'Alk', 'Wind']
SPATIAL = ['Latitude', 'Longitude']


def validate_settings(cfg):
    for name in ('DecisionTree', 'RandomForest', 'SVR'):
        if not isinstance(cfg[name], dict):
            raise ValueError(f'{name} must contain confirmed estimator settings.')
    powers = cfg['var_powers']
    if not powers or not all(1.1 <= v <= 1.7 for v in powers):
        raise ValueError('Variance power must lie in [1.1, 1.7].')
    for key in ('glm_response', 'gam_response'):
        if cfg[key] not in ('raw', 'log1p'):
            raise ValueError(f'{key} must be raw or log1p.')
    if not isinstance(cfg['glm_features'], list) or not cfg['glm_features']:
        raise ValueError('GLM feature list is missing.')
    if cfg['glm_scaler'] not in ('robust', 'standard', 'none'):
        raise ValueError('Invalid GLM scaling method.')
    for key in ('glm_intercept', 'gam_intercept', 'tweedie_eql'):
        if not isinstance(cfg[key], bool):
            raise ValueError(f'{key} must be a confirmed boolean.')
    alpha = np.asarray(cfg['gam_alpha'], dtype=float)
    if alpha.shape not in ((), (2,)) or not np.all(np.isfinite(alpha) & (alpha >= 0)):
        raise ValueError('gam_alpha must be a nonnegative scalar or pair.')


def linear_design(train, test, columns, scaling, intercept):
    x, z = train[columns].to_numpy(), test[columns].to_numpy()
    if scaling != 'none':
        scaler = (RobustScaler() if scaling == 'robust' else StandardScaler()).fit(x)
        x, z = scaler.transform(x), scaler.transform(z)
    if intercept:
        x = sm.add_constant(x, has_constant='add')
        z = sm.add_constant(z, has_constant='add')
    return x, z


def select_tweedie(name, fit_model, powers, out):
    fits, audit = [], []
    for power in powers:
        model = fit_model(power)
        aic = float(model.aic)
        converged = bool(model.converged)
        audit.append({'var_power': power, 'AIC': aic, 'Converged': converged})
        fits.append((power, model, aic, converged))
    pd.DataFrame(audit).to_csv(out / f'{name}_aic.csv', index=False)
    if not all(np.isfinite(aic) and converged for _, _, aic, converged in fits):
        raise RuntimeError(f'{name}: nonfinite AIC or nonconvergence. Check the original likelihood and fitting settings.')
    power, model, _, _ = min(fits, key=lambda item: item[2])
    return power, model



def evaluate_tweedie(test, prediction, response):
    prediction = np.asarray(prediction)
    if response == 'raw':
        pred_raw = np.clip(prediction, 0, None)
        pred_log = np.log1p(pred_raw)
    else:
        pred_log = prediction
        pred_raw = raw(pred_log)
    return metrics(test.SA, pred_raw, pred_log)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    parser.add_argument('--sep', default=',')
    parser.add_argument('--decimal', default='.')
    parser.add_argument('--out', type=Path, default=Path('outputs/benchmarks'))
    parser.add_argument('--settings', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.settings.read_text(encoding='utf-8'))
    validate_settings(cfg)
    df = load_data(args.data, args.sep, args.decimal)

    args.out.mkdir(parents=True, exist_ok=True)
    train_idx, test_idx = random_split(df)
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    summary = []

    # 1. Machine-learning benchmarks on the log1p(SA) modelling target.
    estimators = {
        'DecisionTree': make_pipeline(StandardScaler(), DecisionTreeRegressor(**cfg['DecisionTree'])),
        'RandomForest': make_pipeline(StandardScaler(), RandomForestRegressor(**cfg['RandomForest'])),
        'SVR': make_pipeline(StandardScaler(), SVR(**cfg['SVR'])),
        'MLP': mlp(),
    }
    for name, estimator in estimators.items():
        estimator.fit(train[FEATURES], train.SA_log)
        pred_log = np.asarray(estimator.predict(test[FEATURES]), dtype=float)
        pred_raw = raw(pred_log)
        summary.append({
            'Model': name,
            'Family': 'ML',
            'Selected_var_power': np.nan,
            'AIC': np.nan,
            **metrics(test.SA, pred_raw, pred_log),
        })
        print(f'ML {name}: evaluated on {len(test)} held-out rows.', flush=True)

    # 2. Tweedie GLM.
    glm_x, glm_z = linear_design(
        train, test, cfg['glm_features'],
        cfg['glm_scaler'], cfg['glm_intercept'],
    )
    glm_y = train.SA.to_numpy() if cfg['glm_response'] == 'raw' else train.SA_log.to_numpy()

    def tweedie_family(power):
        return sm.families.Tweedie(
            link=sm.families.links.Log(),
            var_power=power,
            eql=cfg['tweedie_eql'],
        )


    def fit_glm(power):
        return sm.GLM(glm_y, glm_x, family=tweedie_family(power)).fit()

    glm_power, glm_result = select_tweedie('tweedie_glm', fit_glm, cfg['var_powers'], args.out)
    glm_pred = glm_result.predict(glm_z)
    summary.append({
        'Model': 'Tweedie_GLM', 'Family': 'Tweedie',
        'Selected_var_power': glm_power, 'AIC': float(glm_result.aic),
        **evaluate_tweedie(test, glm_pred, cfg['glm_response']),
    })
    print(f'Tweedie GLM: selected var_power={glm_power}.', flush=True)

    # 3. Tweedie GAM.
    gam_x, gam_z = linear_design(train, test, CORE, 'robust', cfg['gam_intercept'])
    spatial_scaler = RobustScaler().fit(train[SPATIAL].to_numpy())
    gam_spatial_train = spatial_scaler.transform(train[SPATIAL].to_numpy())
    gam_spatial_test = spatial_scaler.transform(test[SPATIAL].to_numpy())
    gam_spatial_test = np.clip(
        gam_spatial_test,
        gam_spatial_train.min(axis=0), gam_spatial_train.max(axis=0),
    )
    smoother = BSplines(
        gam_spatial_train,
        df=[10, 10], degree=[3, 3],
        variable_names=SPATIAL,
    )
    gam_y = train.SA.to_numpy() if cfg['gam_response'] == 'raw' else train.SA_log.to_numpy()

    def fit_gam(power):
        return GLMGam(
            gam_y, exog=gam_x,
            smoother=smoother,
            alpha=cfg['gam_alpha'],
            family=tweedie_family(power),
        ).fit()

    gam_power, gam_result = select_tweedie('tweedie_gam', fit_gam, cfg['var_powers'], args.out)
    gam_pred = gam_result.predict(exog=gam_z, exog_smooth=gam_spatial_test)
    summary.append({
        'Model': 'Tweedie_GAM', 'Family': 'Tweedie',
        'Selected_var_power': gam_power, 'AIC': float(gam_result.aic),
        **evaluate_tweedie(test, gam_pred, cfg['gam_response']),
    })
    print(f'Tweedie GAM: selected var_power={gam_power}.', flush=True)

    output = pd.DataFrame(summary)
