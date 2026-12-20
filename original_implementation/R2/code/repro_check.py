import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from orig import P
from casper_core import CasperSelector
from sklearn.model_selection import RepeatedStratifiedKFold
for ds, fn in [('diabet','diabetdata3_READY_FOR_RS.xlsx'),('cyron','cyrondata3_READY_FOR_RS.xlsx')]:
    df, t = P._load_dataset(fn); feats=[c for c in df.columns if c!=t]; y=df[t].values.astype(int)
    cv = RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=42)
    ref = pd.read_excel(f'../../casper_t_pipeline/gamma_pfi_matchk_fix/main_study/results/per_dataset/{ds}_TopologicalResults.xlsx', sheet_name='Epsilon_Q1_Log')
    for fold,(tr,te) in enumerate(cv.split(df[feats],y),1):
        if fold>3: break
        Xtr=df[feats].iloc[tr].reset_index(drop=True); ytr=y[tr]
        disc=P.AutoJenksDiscretizer(random_state=42).fit(Xtr); Xd=disc.transform(Xtr)
        v1=P.V1Selector(t,random_state=42).fit(pd.concat([Xd,pd.Series(ytr,name=t)],axis=1))
        sel_o,_,_=P._tstat_select(v1.ranking_,'Delta_Gamma','SEM_Gamma',1.5)
        cs=CasperSelector().fit(Xd.values,ytr)
        r=v1.ranking_.set_index('Feature').loc[feats]
        print(ds,fold,'eps',v1.eps_star,cs.eps_star_,'(paper',ref.V1_eps_star[fold-1],')',
              'maxdiff mu',np.abs(r.Delta_Gamma.values-cs.mu_).max(),'sem',np.abs(r.SEM_Gamma.values-cs.sem_).max(),
              'K',len(sel_o),len(cs.support_idx_),'same set',set(sel_o)==set(np.array(feats)[cs.support_idx_]))
