"""Global, Hybrid and Hurdle MLP modelling and blocked validation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score)

SEED = 42
N_CLUSTERS = 4
LORO_N_INIT = 20
YEARS = tuple(range(2015, 2020))
ENV = ['Bathy','Alk','Ara','Cal','Chla','Density','Diatoms','Dino','Fe','Grenn algae','Hapto','Micro','Nano','No3','O2','pH','Phyc','Pico','Po4','Nppv','Prochlo','Prokar','SST','Secchi','SH','Si','So_mean','Spco2','SM','Ue','Ugos','Uo','Ve','Vgos','Vo','Wind']
FEATURES = ['Latitude','Longitude','Mois'] + ENV + ['month_sin','month_cos']
CLUSTER = ['Latitude','Longitude','Bathy']


def load_data(path, sep=',', decimal='.'):
    df = pd.read_csv(path, sep=sep, decimal=decimal)
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after stripping whitespace")
    if 'Green algae' in df and 'Grenn algae' in df:
        raise ValueError('Ambiguous algae headers')
    df = df.rename(columns={'Green algae':'Grenn algae'})
    required = ['Sardine','Annee'] + FEATURES[:-2]
    missing = set(required)-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df[required].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan)
    n = len(df)
    df = df.dropna().copy()
    n_complete = len(df)
    df = df[df.Sardine.between(0,100000)].copy()
    if df.empty:
        raise ValueError("No valid observations remain after preprocessing")
    if not df.Annee.isin(YEARS).all() or not df.Mois.isin(range(1,13)).all():
        raise ValueError('Expected years 2015–2020 and integer months 1–12')
    df['SA'] = df.Sardine
    df['SA_log'] = np.log1p(df.SA)
    df['Presence'] = (df.SA>0).astype(int)
    month_fraction = (df.Mois % 12) / 12.0
    df['month_sin'] = np.sin(2 * np.pi * month_fraction)
    df['month_cos'] = np.cos(2 * np.pi * month_fraction)
    print(f'Rows retained: {len(df)} / {n}')
    print(f'Incomplete/nonfinite rows removed: {n - n_complete}')
    print(f'Out-of-range NASC rows removed after complete-case filtering: {n_complete - len(df)}')
    return df.reset_index(drop=True)


def mlp(classifier=False):
    cls = MLPClassifier if classifier else MLPRegressor
    return Pipeline([('scaler',StandardScaler()),('model',cls(hidden_layer_sizes=(64,32),activation='relu',solver='adam',max_iter=400,random_state=SEED))])


def raw(x): return np.clip(np.expm1(x),0,None)


def random_split(df):
    return train_test_split(np.arange(len(df)),test_size=.20,random_state=SEED)


def splits(df, schemes=('Random', 'LOYO', 'LORO', 'RepeatedCV')):
    if 'Random' in schemes:
        a, b = random_split(df)
        yield 'Random', '80_20', a, b
    if 'RepeatedCV' in schemes:
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
        for k, (a, b) in enumerate(
                cv.split(np.zeros(len(df)), df.Presence.to_numpy()), start=1):
            repetition = (k - 1) // 5 + 1
            fold = (k - 1) % 5 + 1
            yield 'RepeatedCV', f'rep{repetition:02d}_fold{fold}', a, b
    if 'LOYO' in schemes:
        if set(df.Annee.unique()) != set(YEARS):
            raise ValueError('LOYO requires observations from all six study years')
        for year in YEARS:
            yield ('LOYO', str(year), np.flatnonzero(df.Annee != year),
                   np.flatnonzero(df.Annee == year))
    if 'LORO' in schemes:
        # Fixed, response-independent grouping on full spatial covariates.
        km = KMeans(n_clusters=N_CLUSTERS, random_state=SEED,
                    n_init=LORO_N_INIT)
        km.fit(df[CLUSTER])
        groups = km.predict(df[CLUSTER])
        if len(np.unique(groups)) != N_CLUSTERS:
            raise ValueError('LORO requires four nonempty regions')
        for region in sorted(np.unique(groups)):
            yield ('LORO', str(region), np.flatnonzero(groups != region),
                   np.flatnonzero(groups == region))


def hybrid(train,test):
    if len(train) < 10:
        raise ValueError('Insufficient training rows for Hybrid clustering')
    km = KMeans(n_clusters=N_CLUSTERS, random_state=SEED,
                n_init='auto').fit(train[CLUSTER])
    def encode(d):
        x=d[FEATURES].copy()
        r=km.predict(d[CLUSTER])
        for k in range(N_CLUSTERS): x[f'reg_{k}']=(r==k).astype(int)
        return x.reindex(columns=sorted(x.columns)),r
    x_train, train_regions = encode(train)
x_test, test_regions = encode(test)

y_train = train.SA_log.to_numpy()

global_model = mlp().fit(x_train, y_train)

global_pred_train = global_model.predict(x_train)
global_pred_test = global_model.predict(x_test)
    rt,re=gt.copy(),ge.copy()
    out=ge.copy()
    for k in range(N_CLUSTERS):
        i,j=a==k,b==k
        if i.sum()>=300:
            m=mlp().fit(x.loc[i],y[i]); rt[i]=m.predict(x.loc[i])
            if j.any(): re[j]=m.predict(z.loc[j])
        if not j.any(): continue
        if i.sum()<50: out[j]=.30*ge[j]+.70*re[j]
        else:
            blend=LinearRegression().fit(np.c_[gt[i],rt[i]],y[i])
            out[j]=blend.predict(np.c_[ge[j],re[j]])
    out[out==0]=ge[out==0]
    return out

def hurdle(train,test,features):
    if train.Presence.nunique()!=2 or train.Presence.sum()<50:
        raise ValueError('Hurdle requires two classes and at least 50 positive training rows (source safeguard)')
    c=mlp(True).fit(train[features],train.Presence)
    pos=train.SA>0
    r=mlp().fit(train.loc[pos,features],train.loc[pos,'SA_log'])
    p=c.predict_proba(test[features])[:,1]
    log=r.predict(test[features]); density=raw(log)
    return p,log,density,r

def metrics(y,yp,log_pred):
    y, yp, log_pred = map(lambda x: np.asarray(x, dtype=float), (y, yp, log_pred))
    if not all(np.isfinite(x).all() for x in (y, yp, log_pred)):
        raise ValueError('Nonfinite response or predictions: check back-transformation')
    yl=np.log1p(y)
    def trio(a,b):
        return (r2_score(a,b) if len(a)>1 else np.nan,mean_absolute_error(a,b),np.sqrt(mean_squared_error(a,b)))
    return dict(zip(['R2_log','MAE_log','RMSE_log','R2_raw','MAE_raw','RMSE_raw'],trio(yl,log_pred)+trio(y,yp)), R2_log1p_from_raw=trio(yl,np.log1p(yp))[0], RMSLE=trio(yl,np.log1p(yp))[2])

def classification(y,p):
    b=p>=.5
    return dict(Accuracy=accuracy_score(y,b),Precision=precision_score(y,b,zero_division=0),Recall=recall_score(y,b,zero_division=0),F1=f1_score(y,b,zero_division=0),ROC_AUC=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,PR_AUC=average_precision_score(y,p) if len(np.unique(y))==2 else np.nan)

def evaluate(df,out,schemes):
    out = Path(out)
    reg,cl,positive=[],[],[]
    for scheme,fold,a,b in splits(df, schemes):
        if scheme != 'Random' and (len(a) < 500 or len(b) < 50):
            raise ValueError(f'{scheme} {fold}: fewer than 500 training or 50 test rows; historical safeguard, no silent skipping')
        if np.intersect1d(a, b).size or len(a) + len(b) != len(df):
            raise RuntimeError(f'Invalid partition: {scheme} {fold}')
        train,test=df.iloc[a],df.iloc[b]
        print(scheme,fold,len(a),len(b),flush=True)
        for name,features in [('WITH_COORD',FEATURES),('NO_COORD',[f for f in FEATURES if f not in ['Latitude','Longitude']])]:
            meta=dict(Scheme=scheme,Fold=fold,FeatureSet=name,N_train=len(a),N_test=len(b))
            log=mlp().fit(train[features],train.SA_log).predict(test[features])
            preds={'Global_MLP':(raw(log),log)}
            if name=='WITH_COORD':
                h=hybrid(train,test); preds['Hybrid_MLP']=(raw(h),h)
            p,l,d,_=hurdle(train,test,features)
            soft=p*d; hard=np.where(p>=.5,d,0.)
            preds.update(Hurdle_MLP_soft=(soft,np.log1p(soft)),Hurdle_MLP_hard=(hard,np.log1p(hard)))
            for model,(pred,lp) in preds.items(): reg.append(dict(meta,Model=model,**metrics(test.SA,pred,lp)))
            cl.append(dict(meta,Model='Hurdle_classifier',**classification(test.Presence,p)))
            pos=test.SA.to_numpy()>0
            if pos.any(): positive.append(dict(meta,Model='Hurdle_positive',N_positive=int(pos.sum()),**metrics(test.SA.to_numpy()[pos],d[pos],l[pos])))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('regression',reg),('classification',cl),('positive_only',positive)]:
        table=pd.DataFrame(rows); table.to_csv(out/f'{name}_folds.csv',index=False)
        if len(table):
            cols=[c for c in table.select_dtypes('number') if c not in ['N_train','N_test','N_positive']]
            table.groupby(['Scheme','FeatureSet','Model'])[cols].agg(['mean','std']).to_csv(out/f'{name}_summary.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data'); p.add_argument('--sep',default=','); p.add_argument('--decimal',default='.')
    p.add_argument('--out',type=Path,default=Path('outputs/models')); p.add_argument('--schemes',nargs='+',choices=['Random','LOYO','LORO','RepeatedCV'],default=['Random','LOYO','LORO','RepeatedCV'])
    a=p.parse_args(); np.random.seed(SEED); evaluate(load_data(a.data,a.sep,a.decimal),a.out,a.schemes)

if __name__=='__main__': main()

