# independent Python reference for the classification benchmark (seed of the replication script)
import json, sys, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
sys.path.insert(0,'/home/claude/buan381-project/scripts')
from reg_reference_draft import shuffled
def run(seed=381,share=0.7,K=5,kk=15,path='/home/claude/buan381-project/data/cdc_clean.csv'):
    d=pd.read_csv(path); n=len(d)
    p=shuffled(n,seed); nt=round(n*share); tr=np.array(sorted(p[:nt])); ho=np.array(sorted(p[nt:]))
    ps=shuffled(nt,seed+1); fold=np.zeros(nt,int)
    for k,pos in enumerate(ps): fold[pos]=k%K
    names=['BMI','Age','GenHlth','PhysHlth','MentHlth','HighChol','PhysActivity','Smoker','Sex','Income','Education']
    X=d[names].values.astype(float); y=d.HighBP.values.astype(float)
    A=lambda r: np.column_stack([np.ones(len(r)),X[r]])
    def lpm(idx): b=np.linalg.lstsq(A(idx),y[idx],rcond=None)[0]; return b,(lambda r:A(r)@b)
    def glm(idx,kind):
        # independent: direct maximum likelihood by BFGS on standardized columns, then back-transformed
        Z=A(idx); mu_=Z[:,1:].mean(0); sd_=Z[:,1:].std(0,ddof=1); Zs=np.column_stack([np.ones(len(idx)),(Z[:,1:]-mu_)/sd_]); yy=y[idx]
        cdf=(lambda e:1/(1+np.exp(-e))) if kind=='logit' else norm.cdf
        logcdf=(lambda e:-np.logaddexp(0,-e)) if kind=='logit' else norm.logcdf
        nll=lambda b:-(yy*logcdf(Zs@b)+(1-yy)*logcdf(-(Zs@b))).sum()
        r=minimize(nll,np.zeros(Zs.shape[1]),method='BFGS',options={'gtol':1e-9,'maxiter':500}); bs=r.x
        b=np.concatenate([[bs[0]-(bs[1:]*mu_/sd_).sum()],bs[1:]/sd_])
        return b,(lambda rr:cdf(A(rr)@b)),2*r.fun
    def fitp(name,idx):
        if name=='lpm': return lpm(idx)[1],lpm(idx)[0],None
        if name in('logit','probit'): b,f,dev=glm(idx,name); return f,b,dev
        mu_=X[idx].mean(0); sd_=X[idx].std(0,ddof=1)
        m=KNeighborsClassifier(n_neighbors=kk).fit((X[idx]-mu_)/sd_,y[idx])
        return (lambda rr:m.predict_proba((X[rr]-mu_)/sd_)[:,1]),None,None
    out={}
    for name in ['lpm','logit','probit','knn']:
        f,b,dev=fitp(name,tr); ptr=f(tr); pho=f(ho)
        oof=np.zeros(nt)
        for q in range(K):
            a=tr[fold!=q]; bb=tr[fold==q]; oof[fold==q]=fitp(name,a)[0](bb)
        acc=lambda pr,yy:float(np.mean((pr>=0.5)==(yy==1)))
        cm=lambda pr,yy:dict(tp=int(((pr>=.5)&(yy==1)).sum()),fp=int(((pr>=.5)&(yy==0)).sum()),tn=int(((pr<.5)&(yy==0)).sum()),fn=int(((pr<.5)&(yy==1)).sum()))
        out[name]=dict(beta=None if b is None else b.tolist(),dev=dev,ins=[acc(ptr,y[tr]),roc_auc_score(y[tr],ptr)],cv=[acc(oof,y[tr]),roc_auc_score(y[tr],oof)],hold=[acc(pho,y[ho]),roc_auc_score(y[ho],pho)],conf=cm(pho,y[ho]),pho=pho[:600].tolist(),oof=oof.tolist(),out_of_range=int(((ptr<0)|(ptr>1)).sum()))
    return out,tr,ho
if __name__=='__main__':
    o,tr,ho=run(); J=json.load(open(sys.argv[1]))
    for r in J['rows']:
        q=o[r['id']]
        print(r['id'])
        if q['beta'] is not None: print('  max |beta diff|',max(abs(a-b) for a,b in zip(q['beta'],r['beta'])),' rel',max(abs(a-b)/(abs(b)+1e-9) for a,b in zip(q['beta'],r['beta'])))
        if q['dev'] is not None: print('  deviance py',q['dev'],'js',r['dev'])
        print('  max |p diff| holdout',np.abs(np.array(q['pho'])-np.array(r['pho'])).max(),' oof',np.abs(np.array(q['oof'])-np.array(r['poof'])).max())
        for key in['ins','cv','hold']: print('  ',key,'acc diff',abs(q[key][0]-r[key]['acc']),'auc diff',abs(q[key][1]-r[key]['auc']))
        print('  conf py',q['conf'],'js',{k:r['conf'][k] for k in('tp','fp','tn','fn')})
    print('lpm out of range py',o['lpm']['out_of_range'],'js',J['lpm']['train'])
    print('train ids equal',list(tr)==J['train'],list(ho)==J['hold'])
