"""Descriptive analysis of sardine acoustic density.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {
    'Annee': 'Year', 'Année': 'Year', 'Mois': 'Month',
    'Bathy': 'Bathymetry', 'Ara': 'Aragonite', 'Cal': 'Calcite',
    'Chla': 'Chl-a', 'chl': 'Chl-a', 'Dino': 'Dinoflagellates',
    'Grenn algae': 'Green algae', 'Hapto': 'Haptophytes',
    'Micro': 'Microphyto', 'Nano': 'Nanophyto', 'No3': 'NO₃',
    'O2': 'O₂', 'Phyc': 'Phytoplankton C', 'Pico': 'Picophyto',
    'Po4': 'PO₄', 'Nppv': 'NPPV', 'Prochlo': 'Prochlorophytes',
    'Prokar': 'Prokaryotes', 'SH': 'SSH', 'So_mean': 'Salinity',
    'SM': 'Susp. matter', 'Spco2': 'spCO₂', 'Ue': 'Ekman U',
    'Ve': 'Ekman V', 'Ugos': 'Geo. U', 'Vgos': 'Geo. V',
    'Uo': 'Current U', 'Vo': 'Current V', 'Sardine': 'Sardine density',
    'SA': 'Sardine density',
}


def density_distribution(df, out):
    """Plot the acoustic density distribution after filtering the response variable."""
    valid = pd.to_numeric(df['Sardine'], errors='coerce')
    valid = valid.replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[valid >= 0]
    sa = valid[valid <= 100_000]
    if sa.empty:
        raise ValueError('No valid acoustic-density observations.')
    log_sa = np.log1p(sa)
    positive = sa[sa > 0]
    counts = [int((sa == 0).sum()), len(positive)]
    percentages = np.asarray(counts) / len(sa) * 100
    summary = {
        'input_rows': len(df), 'valid_nonnegative_before_threshold': len(valid),
        'excluded_above_100000': int((valid > 100_000).sum()),
        'excluded_above_100000_pct': 100 * (valid > 100_000).mean(),
        'retained_rows': len(sa), 'zero_count': counts[0],
        'positive_count': counts[1], 'zero_pct': percentages[0],
        'positive_pct': percentages[1], 'median_raw': sa.median(),
        'skewness_raw': sa.skew(), 'skewness_log1p': log_sa.skew(),
    }
    pd.DataFrame([summary]).to_csv(out / 'descriptive_statistics.csv', index=False)
    print(pd.Series(summary).to_string())
    with plt.rc_context({'font.family': 'serif', 'font.size': 12,
                         'axes.labelsize': 13, 'axes.titlesize': 14,
                         'figure.dpi': 300, 'savefig.dpi': 600}):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        a, b, c, d = axes.ravel()
        for ax, values, xlabel, title in [
            (a, sa, 'SA (m²·nmi⁻²)', 'Raw sardine acoustic density'),
            (b, log_sa, 'log1p(SA)', 'Log-transformed sardine acoustic density'),
            (d, np.log1p(positive), 'log1p(SA), SA > 0', 'Positive sardine density values only'),
        ]:
            ax.hist(values, bins=80, edgecolor='black', linewidth=0.4)
            ax.set(xlabel=xlabel, ylabel='Frequency', title=title)
        a.set_yscale('log')
        c.bar(['SA = 0', 'SA > 0'], counts, edgecolor='black', linewidth=0.6)
        c.set(ylabel='Number of observations', title='Zero inflation structure')
        c.set_ylim(0, max(counts) * 1.16)
        for i, (count, pct) in enumerate(zip(counts, percentages)):
            c.text(i, count + max(counts) * 0.015, f'{count:,}\n({pct:.1f}%)',
                   ha='center', va='bottom', fontsize=11)
        for ax, letter in zip(axes.ravel(), 'ABCD'):
            ax.text(0.02, 0.98, letter, transform=ax.transAxes,
                    fontsize=18, fontweight='bold', va='top', ha='left')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        fig.tight_layout()
        for ext in ('png', 'tif'):
            fig.savefig(out / f'Figure_SA_4panels.{ext}', dpi=600, bbox_inches='tight')
        plt.close(fig)


def descriptive_correlation(df, out):
    """Original full-input, numeric-column Pearson correlation"""
    numeric = df.select_dtypes(include=[np.number]).drop(
        columns=['ID', 'id', 'Unnamed: 0'], errors='ignore')
    numeric = numeric.rename(columns=LABELS)
    if numeric.columns.duplicated().any():
        raise ValueError('Duplicate correlation labels; review input column names.')
    if numeric.shape[1] < 2:
        raise ValueError('At least two numeric columns are required.')
    corr = numeric.corr(method='pearson')
    corr.to_csv(out / 'descriptive_correlation_matrix.csv')
    mask = np.triu(np.ones(corr.shape, dtype=bool))
    values = np.ma.masked_invalid(np.ma.array(corr.to_numpy(), mask=mask))
    n = len(corr)
    size = max(10, n * 0.45)
    with plt.rc_context({'font.family': 'serif', 'font.size': 11}):
        fig, ax = plt.subplots(figsize=(size, size), dpi=300)
        cmap = plt.get_cmap('coolwarm').copy()
        cmap.set_bad('white')
        im = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect='equal')
        ax.set_xticks(range(n), corr.columns, rotation=45, ha='right', fontsize=9)
        ax.set_yticks(range(n), corr.index, fontsize=9)
        ax.set_title('Correlation Matrix of Environmental Variables and Sardine Density',
                     pad=16, weight='bold')
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=0.82, aspect=30, pad=0.02,
                     label='Pearson correlation coefficient (r)')
        fig.tight_layout()
        for ext in ('png', 'pdf', 'tiff'):
            fig.savefig(out / f'correlation_matrix.{ext}', dpi=600, bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--sep', default=',')
    parser.add_argument('--decimal', default='.')
    parser.add_argument('--out', type=Path, default=Path('outputs/descriptive'))
    args = parser.parse_args()
    df = pd.read_csv(args.data, sep=args.sep, decimal=args.decimal, encoding='utf-8')
    if 'Sardine' not in df.columns:
        raise ValueError("Expected a 'Sardine' response column.")
    args.out.mkdir(parents=True, exist_ok=True)