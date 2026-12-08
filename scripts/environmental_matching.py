"""Monthly environmental matching and inverse distance weighting (IDW).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from workflow import ENV


def read_table(path, sep, decimal):
    frame = pd.read_csv(path, sep=sep, decimal=decimal)
    frame.columns = frame.columns.str.strip()
    if 'Green algae' in frame and 'Grenn algae' in frame:
        raise ValueError(f'{path}: ambiguous algae columns')
    return frame.rename(columns={'Green algae': 'Grenn algae'})


def validate(frame, columns, label, allow_missing=False):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'{label}: missing columns {sorted(missing)}')
    frame = frame.copy()
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors='raise')
        frame[col] = frame[col].replace([np.inf, -np.inf], np.nan)
    if not allow_missing and frame[columns].isna().any().any():
        raise ValueError(f'{label}: missing or nonfinite required values')
    for col, low, high in [('Latitude', -90, 90), ('Longitude', -180, 180)]:
        if col in columns and not frame[col].dropna().between(low, high).all():
            raise ValueError(f'{label}: invalid {col}; use signed decimal degrees')
    if 'Annee' in columns and not frame.Annee.dropna().isin(range(2015, 2021)).all():
        raise ValueError(f'{label}: expected years 2015–2020')
    if 'Mois' in columns and not frame.Mois.dropna().isin(range(1, 13)).all():
        raise ValueError(f'{label}: expected integer months 1–12')
    return frame


def coordinates(frame, distance):
    xy = frame[['Longitude', 'Latitude']].to_numpy(float)
    if distance == 'degrees':
        return xy
    lon, lat = np.radians(xy).T
    return np.c_[np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]


def idw(source, target, var, k, power, distance):
    source = source.dropna(subset=['Latitude', 'Longitude', var])
    if len(source) < k:
        raise ValueError(f'{var}: fewer than {k} valid grid cells')
    d, i = cKDTree(coordinates(source, distance)).query(
        coordinates(target, distance), k=k
    )
    d = np.asarray(d).reshape(len(target), k)
    i = np.asarray(i).reshape(len(target), k)
    if distance == 'great_circle':
        d = 2 * 6371 * np.arcsin(np.clip(d / 2, 0, 1))
    vals = source[var].to_numpy(float)[i]
    zero = d == 0
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(zero, 0, d ** (-power))
        pred = (w * vals).sum(axis=1) / w.sum(axis=1)
    has = zero.any(axis=1)
    pred[has] = (vals[has] * zero[has]).sum(axis=1) / zero[has].sum(axis=1)
    if not np.isfinite(pred).all():
        raise ValueError(f'{var}: nonfinite interpolation result')
    return pred


def grid_path(directory, variable):
    path = directory / f'{variable}.csv'
    if variable == 'Grenn algae':
        alternative = directory / 'Green algae.csv'
        if path.exists() and alternative.exists():
            raise ValueError('Both algae grid filenames exist; choose one')
        if alternative.exists():
            return alternative
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('edsu', type=Path)
    parser.add_argument('grid_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--neighbors', type=int, required=True)
    parser.add_argument('--power', type=float, required=True)
    parser.add_argument('--distance', choices=['degrees', 'great_circle'], required=True)
    parser.add_argument('--sep', default=',')
    parser.add_argument('--decimal', default='.')
    args = parser.parse_args()
    if args.neighbors < 1 or not np.isfinite(args.power) or args.power <= 0:
        raise ValueError('Positive finite IDW settings required')
    if args.output.resolve() == args.edsu.resolve():
        raise ValueError('Output must not overwrite the original EDSU file')
    if any(args.output.resolve() == grid_path(args.grid_dir, v).resolve() for v in ENV):
        raise ValueError('Output must not overwrite an environmental grid')
    df = validate(read_table(args.edsu, args.sep, args.decimal),
                  ['Latitude', 'Longitude', 'Annee', 'Mois'], 'EDSU')
    if df.empty or 'Sardine' not in df:
        raise ValueError('Expected nonempty EDSU input with Sardine column')
    existing = set(ENV) & set(df.columns)
    if existing:
        raise ValueError(f'EDSU input already contains environmental columns: {sorted(existing)}')
    for var in ENV:
        path = grid_path(args.grid_dir, var)
        columns = ['Latitude', 'Longitude', var]
        if var != 'Bathy':
            columns += ['Annee', 'Mois']
        grid = validate(read_table(path, args.sep, args.decimal), columns,
                        str(path), allow_missing=True)
        df[var] = np.nan
        if var == 'Bathy':
            df[var] = idw(grid, df, var, args.neighbors, args.power, args.distance)
        else:
            for (year, month), idx in df.groupby(['Annee', 'Mois']).groups.items():
                g = grid[(grid.Annee == year) & (grid.Mois == month)]
                if g.empty:
                    print(f'{var}: no grid for {year}-{month:02.0f}; retained as missing')
                    continue
                df.loc[idx, var] = idw(g, df.loc[idx], var, args.neighbors,
                                       args.power, args.distance)
        print(f'{var}: {df[var].notna().sum()} / {len(df)} matched')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f'Merged dataset saved locally: {args.output}')


if __name__ == '__main__':
    main()
