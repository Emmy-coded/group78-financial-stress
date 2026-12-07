"""AI-assisted capstone implementation. Review and disclose before any submission."""
import argparse, json, os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedGroupKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, log_loss, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, accuracy_score, balanced_accuracy_score, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay)
from sklearn.calibration import CalibrationDisplay
from sklearn.isotonic import IsotonicRegression
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
SEED=42
STATIC=['arpu','age','gender','region','smartphone','segment','earning_pattern','x_90_d_activity_rate']
CHANNELS=['paybill','merchantpay','transfer_from_bank','mm_send','received','deposit','withdraw']

def load(track,root):
    climate=track=='climate'
    d=pd.read_csv(root/'data'/('climate_train.csv' if climate else 'fin_stress_train.csv'))
    target='is_climate_sensitive' if climate else 'liquidity_stress_next_30d'
    assert set(d[target].unique())=={0,1} and not d.isna().any().any()
    assert not d.duplicated().any() and not d.ID.duplicated().any()
    if climate:
        assert d.age.between(0,120).all() and d.precipitation.ge(0).all()
        assert (d.min_temperature<=d.avg_temperature).all() and (d.avg_temperature<=d.max_temperature).all()
        assert d.latitude.between(-90,90).all() and d.longitude.between(-180,180).all()
        d['deathdate']=pd.to_datetime(d.deathdate,format='%Y-%m-%d')
        d['age_group']=pd.cut(d.age,[-1,0,4,14,24,44,64,120],labels=['0','1-4','5-14','15-24','25-44','45-64','65+'])
        d['month']=d.deathdate.dt.month; d['year']=d.deathdate.dt.year
        g=d.location.to_numpy()
        X=d.drop(columns=['ID','location','deathdate','age_group',target]).copy()
        X['month_sin']=np.sin(2*np.pi*X.month/12); X['month_cos']=np.cos(2*np.pi*X.month/12)
        X=X.drop(columns='month'); X['temperature_range']=X.max_temperature-X.min_temperature
        split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
    else:
        g=d.groupby(STATIC,sort=False,dropna=False).ngroup().to_numpy()
        assert len(np.unique(g))==10000 and (pd.Series(g).value_counts()==4).all()
        X=d.drop(columns=['ID',target]).copy(); extra={}
        bal=X[[f'm{i}_daily_avg_bal' for i in range(6,0,-1)]]
        extra['balance_change']=bal.iloc[:,-1]-bal.iloc[:,0]
        extra['balance_relative_change']=extra['balance_change']/(bal.iloc[:,0].abs()+1)
        extra['balance_sd']=bal.std(axis=1); extra['balance_mean']=bal.mean(axis=1)
        extra['balance_slope']=bal.to_numpy()@np.arange(-2.5,3,1)/17.5
        for ch in CHANNELS:
            for field in ['volume','total_value']:
                v=X[[f'm{i}_{ch}_{field}' for i in range(6,0,-1)]]
                extra[f'{ch}_{field}_change']=v.iloc[:,-1]-v.iloc[:,0]
                extra[f'{ch}_{field}_relative']=extra[f'{ch}_{field}_change']/(v.iloc[:,0].abs()+1)
                extra[f'{ch}_{field}_mean']=v.mean(axis=1)
        for i in [1,6]:
            dep=X[f'm{i}_deposit_total_value']; wd=X[f'm{i}_withdraw_total_value']
            extra[f'm{i}_withdraw_deposit_ratio']=wd/(dep.abs()+1)
            extra[f'm{i}_deposit_minus_withdraw']=dep-wd
            extra[f'm{i}_active_channels']=(X[[f'm{i}_{c}_volume' for c in CHANNELS]]>0).sum(axis=1)
        X=pd.concat([X,pd.DataFrame(extra,index=X.index)],axis=1)
        split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    y=d[target].to_numpy(); dev,test=next(split.split(X,y,g))
    assert not set(g[dev])&set(g[test]); assert np.isfinite(X.select_dtypes('number')).all().all()
    return d,X,y,g,dev,test,target

def savefig(out,name):
    plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close()

def eda(d,dev,target,track,out):
    a=d.iloc[dev].copy()
    a[target].value_counts().sort_index().plot.bar(color=['#64748b','#137c80']); plt.title('Development records by class'); plt.ylabel('Records'); savefig(out,'target_distribution')
    if track=='climate':
        a.age.plot.hist(bins=25,color='#137c80'); plt.xlabel('Age (years)'); plt.title('Age distribution'); savefig(out,'age_distribution')
        variables=['age_group','gender','zone','month','year']
        a[['min_temperature','avg_temperature','max_temperature']].plot.box(); plt.ylabel('Temperature (source units)'); savefig(out,'temperature_distribution')
        a.precipitation.plot.hist(bins=30); plt.xlabel('Precipitation (source units)'); savefig(out,'precipitation_distribution')
    else:
        a['age_group']=pd.cut(a.age,[-np.inf,24,34,44,54,64,np.inf]); variables=['region','segment','earning_pattern','smartphone','gender','age_group']
        means=a.groupby(target)[[f'm{i}_daily_avg_bal' for i in range(6,0,-1)]].mean().T
        means.index=['M6','M5','M4','M3','M2','M1']; means.to_csv(out/'eda_balance_trajectory.csv'); means.plot(marker='o'); plt.ylabel('Mean balance (source units)'); plt.title('Balance trajectory by class'); savefig(out,'balance_trajectory')
        for field in ['volume','total_value']:
            changes=pd.DataFrame({c:a.groupby(target)[f'm1_{c}_{field}'].mean()-a.groupby(target)[f'm6_{c}_{field}'].mean() for c in CHANNELS}).T
            changes.to_csv(out/f'eda_channel_{field}.csv'); changes.plot.barh(); plt.xlabel('Mean M1 minus M6'); plt.title('Channel change: '+field); savefig(out,'channel_change_'+field)
    for c in variables:
        table=a.groupby(c,observed=True)[target].agg(['size','mean']); table.to_csv(out/f'eda_{c}.csv')
        table['mean'].plot.bar(color='#137c80'); plt.ylim(0,1); plt.ylabel('Positive class proportion'); plt.title('Positive class by '+c); savefig(out,'rate_'+c)

def scores(y,p):
    q=(p>=.5).astype(int)
    return dict(roc_auc=roc_auc_score(y,p),log_loss=log_loss(y,p,labels=[0,1]),pr_auc=average_precision_score(y,p),brier=brier_score_loss(y,p),f1=f1_score(y,q,zero_division=0),precision=precision_score(y,q,zero_division=0),recall=recall_score(y,q,zero_division=0),accuracy=accuracy_score(y,q),balanced_accuracy=balanced_accuracy_score(y,q))

def calibrate(kind,p,y):
    if kind=='raw': return lambda v:v
    if kind=='sigmoid':
        def logit(v):
            v=np.clip(v,1e-6,1-1e-6); return np.log(v/(1-v)).reshape(-1,1)
        model=LogisticRegression(C=100,random_state=SEED).fit(logit(p),y)
        return lambda v:model.predict_proba(logit(v))[:,1]
    model=IsotonicRegression(out_of_bounds='clip').fit(p,y)
    return lambda v:np.clip(model.predict(v),1e-6,1-1e-6)

def modeling(X,y,g,dev,test,track,out):
    climate=track=='climate'; cat=X.select_dtypes(exclude='number').columns.tolist(); num=X.select_dtypes('number').columns.tolist()
    prep=ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],verbose_feature_names_out=False)
    models={'dummy':DummyClassifier(strategy='prior'),'logistic':LogisticRegression(max_iter=500,random_state=SEED),'random_forest':RandomForestClassifier(n_estimators=50,max_depth=9,min_samples_leaf=5,n_jobs=2,random_state=SEED),'lightgbm':LGBMClassifier(n_estimators=100,num_leaves=15,learning_rate=.07,verbosity=-1,n_jobs=2,random_state=SEED),'catboost':CatBoostClassifier(iterations=100,depth=5,learning_rate=.08,verbose=False,thread_count=2,random_seed=SEED,allow_writing_files=False)}
    if not climate: models['xgboost']=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.08,tree_method='hist',n_jobs=2,random_state=SEED,eval_metric='logloss')
    if climate: fit=dev; cal=None; cv=GroupKFold(5)
    else:
        f,c=next(StratifiedGroupKFold(5,shuffle=True,random_state=SEED+1).split(X.iloc[dev],y[dev],g[dev])); fit,cal=dev[f],dev[c]
        assert not set(g[fit])&set(g[cal]); cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    folds=list(cv.split(X.iloc[fit],y[fit],g[fit])); audit=[]
    for k,(tr,va) in enumerate(folds,1):
        assert not set(g[fit[tr]])&set(g[fit[va]]); assert len(np.unique(y[fit[va]]))==2
        audit.append({'fold':k,'training_rows':len(tr),'validation_rows':len(va),'training_groups':len(set(g[fit[tr]])),'validation_groups':len(set(g[fit[va]])),'overlap':0})
    pd.DataFrame(audit).to_csv(out/'fold_audit.csv',index=False)
    rows=[]
    for name,est in models.items():
        print('Cross-validating',track,name,flush=True)
        for k,(tr,va) in enumerate(folds,1):
            pipe=make_pipeline(clone(prep),clone(est)); pipe.fit(X.iloc[fit[tr]],y[fit[tr]])
            p=pipe[1].predict_proba(pipe[0].transform(X.iloc[fit[va]]))[:,1]; rows.append(dict(model=name,fold=k,**scores(y[fit[va]],p)))
    foldscores=pd.DataFrame(rows); foldscores.to_csv(out/'cv_folds.csv',index=False)
    means=foldscores.groupby('model').mean(numeric_only=True).drop(columns='fold'); means.to_csv(out/'cv_mean.csv')
    winner=means.roc_auc.idxmax() if climate else means.log_loss.idxmin()
    means[['roc_auc','f1']].plot.bar(); plt.ylim(0,1); plt.title('Grouped CV comparison'); savefig(out,'model_comparison')
    pipe=make_pipeline(clone(prep),clone(models[winner])); pipe.fit(X.iloc[fit],y[fit]); method='raw'; transform=lambda p:p
    if cal is not None:
        cp=pipe[1].predict_proba(pipe[0].transform(X.iloc[cal]))[:,1]; cy=y[cal]; cg=g[cal]; cr=[]
        for kind in ['raw','sigmoid','isotonic']:
            for k,(tr,va) in enumerate(StratifiedGroupKFold(4,shuffle=True,random_state=SEED+2).split(cp,cy,cg),1):
                assert not set(cg[tr])&set(cg[va]); pred=calibrate(kind,cp[tr],cy[tr])(cp[va]); cr.append(dict(method=kind,fold=k,**scores(cy[va],pred)))
        cm=pd.DataFrame(cr).groupby('method').mean(numeric_only=True).drop(columns='fold'); cm.to_csv(out/'calibration_cv.csv'); method=cm.log_loss.idxmin(); transform=calibrate(method,cp,cy)
    raw=pipe[1].predict_proba(pipe[0].transform(X.iloc[test]))[:,1]; p=transform(raw); result=dict(model=winner,calibration=method,**scores(y[test],p)); pd.DataFrame([result]).to_csv(out/'test_metrics.csv',index=False)
    splitrows=[]
    for name,ix in [('development',dev),('model_fit',fit),('calibration',cal),('test',test)]:
        if ix is not None: splitrows.append(dict(split=name,rows=len(ix),groups=len(set(g[ix])),positive_rate=float(y[ix].mean())))
    pd.DataFrame(splitrows).to_csv(out/'split_audit.csv',index=False)
    pd.DataFrame(confusion_matrix(y[test],p>=.5),index=['actual_0','actual_1'],columns=['pred_0','pred_1']).to_csv(out/'confusion_matrix.csv')
    RocCurveDisplay.from_predictions(y[test],p); savefig(out,'roc_curve'); PrecisionRecallDisplay.from_predictions(y[test],p); savefig(out,'precision_recall_curve'); ConfusionMatrixDisplay.from_predictions(y[test],p>=.5); savefig(out,'confusion_matrix')
    if not climate:
        fig,ax=plt.subplots(); CalibrationDisplay.from_predictions(y[test],raw,n_bins=10,name='Raw',ax=ax); CalibrationDisplay.from_predictions(y[test],p,n_bins=10,name=method,ax=ax); savefig(out,'calibration_curve')
        pd.DataFrame([{'version':'raw',**scores(y[test],raw)},{'version':method,**scores(y[test],p)}]).to_csv(out/'test_calibration_comparison.csv',index=False)
    try:
        import shap
        sample=X.iloc[fit].sample(min(200,len(fit)),random_state=SEED); z=pipe[0].transform(sample); names=pipe[0].get_feature_names_out(); est=pipe[1]
        if winner=='logistic': sv=shap.LinearExplainer(est,z)(z)
        elif winner=='dummy': raise ValueError('Dummy has no feature attribution')
        else: sv=shap.TreeExplainer(est)(z)
        if sv.values.ndim==3: sv=sv[:,:,1]
        sv.feature_names=list(names)
        pd.Series(np.abs(sv.values).mean(axis=0),index=names,name='mean_abs_shap').sort_values(ascending=False).to_csv(out/'shap_importance.csv')
        shap.plots.bar(sv,max_display=12,show=False); savefig(out,'shap_bar'); shap.plots.beeswarm(sv,max_display=12,show=False); savefig(out,'shap_beeswarm'); shap.plots.waterfall(sv[0],max_display=10,show=False); savefig(out,'shap_example')
    except Exception as exc: (out/'shap_error.txt').write_text(str(exc),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--track',choices=['climate','financial'],required=True); parser.add_argument('--stage',choices=['eda','model','all'],default='all'); parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); args=parser.parse_args()
    out=args.root/'outputs'; out.mkdir(parents=True,exist_ok=True)
    d,X,y,g,dev,test,target=load(args.track,args.root)
    audit={'rows':len(d),'columns':13 if args.track=='climate' else 184,'missing':int(d.isna().sum().sum()),'duplicates':int(d.duplicated().sum()),'groups':len(set(g)),'positives':int(y.sum()),'features':X.shape[1],'development_test_group_overlap':len(set(g[dev])&set(g[test]))}
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8'); print(audit,flush=True)
    if args.stage in ['eda','all']: eda(d,dev,target,args.track,out)
    if args.stage in ['model','all']: modeling(X,y,g,dev,test,args.track,out)
if __name__=='__main__': main()
