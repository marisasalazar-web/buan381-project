# independent check of the ridge/lasso tuning (sklearn), same partition and folds as the page
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/buan381-project/scripts')
from reg_reference_draft import shuffled
from sklearn.linear_model import Ridge, Lasso
h=pd.read_csv('/home/claude/buan381-project/data/hospital_clean.csv'); n=len(h); seed,K=381,5
p=shuffled(n,seed); nt=round(n*.7); tr=np.array(sorted(p[:nt])); ho=np.array(sorted(p[nt:]))
ps=shuffled(nt,seed+1); fold=np.zeros(nt,int)
for k,pos in enumerate(ps): fold[pos]=k%K
y=h.time_in_hospital.values.astype(float); x=h.num_medications.values.astype(float)
num=['num_medications','num_lab_procedures','num_procedures','number_diagnoses','number_inpatient']
XL=np.column_stack([h[num].values,(h.age_group=='40-59'),(h.age_group=='60-79'),(h.age_group=='80+'),(h.gender=='Male'),(h.admission_type=='Emergency/Urgent')]).astype(float)
XP=np.column_stack([x,x**2,x**3,x**4])
lams=np.concatenate([[0],10**(-4+5*np.arange(60)/59)])
def fitpred(X,a,b,lam,meth):
    mu=X[a].mean(0); sd=X[a].std(0,ddof=1); Z=(X[a]-mu)/sd; yb=y[a].mean()
    if lam==0: w=np.linalg.lstsq(Z,y[a]-yb,rcond=None)[0]
    elif meth=='ridge': w=Ridge(alpha=len(a)*lam,fit_intercept=False).fit(Z,y[a]-yb).coef_
    else: w=Lasso(alpha=lam/2,fit_intercept=False,tol=1e-12,max_iter=200000).fit(Z,y[a]-yb).coef_
    return yb+((X[b]-mu)/sd)@w
for name,X in [('poly4',XP),('linear',XL)]:
    for meth in ['ridge','lasso']:
        cv=[]
        for lam in lams:
            sse=0
            for q in range(K): a=tr[fold!=q]; b=tr[fold==q]; sse+=((fitpred(X,a,b,lam,meth)-y[b])**2).sum()
            cv.append(np.sqrt(sse/nt))
        best=int(np.argmin(cv)); r=lambda l:np.sqrt(np.mean((fitpred(X,tr,ho,l,meth)-y[ho])**2))
        print(name,meth,'tuned lambda',lams[best],'cv',round(cv[best],6),'holdout before',round(r(0),6),'after',round(r(lams[best]),6))
