# independent numpy reference for the regression benchmark (also the seed of the replication script)
import json, numpy as np, pandas as pd, sys
M=0xFFFFFFFF
def imul(a,b): return (a*b)&M
def mulberry32(a):
    a&=M
    def nxt():
        nonlocal a
        a=(a+0x6D2B79F5)&M
        t=imul(a^(a>>15),1|a); t=((t+imul(t^(t>>7),61|t))&M)^t
        return ((t^(t>>14))&M)/4294967296
    return nxt
def shuffled(n,seed):
    r=mulberry32(seed); a=list(range(n))
    for i in range(n-1,0,-1):
        j=int(r()*(i+1)); a[i],a[j]=a[j],a[i]
    return a
def run(seed=381,share=0.7,K=5,nk=3,kk=15,path='/home/claude/buan381-project/data/hospital_clean.csv'):
    h=pd.read_csv(path); n=len(h)
    p=shuffled(n,seed); nt=round(n*share); tr=np.array(sorted(p[:nt])); ho=np.array(sorted(p[nt:]))
    ps=shuffled(nt,seed+1); fold=np.zeros(nt,int)
    for k,pos in enumerate(ps): fold[pos]=k%K
    y=h.time_in_hospital.values.astype(float); x=h.num_medications.values.astype(float)
    num=['num_medications','num_lab_procedures','num_procedures','number_diagnoses','number_inpatient']
    X=np.column_stack([h[num].values,(h.age_group=='40-59'),(h.age_group=='60-79'),(h.age_group=='80+'),(h.gender=='Male'),(h.admission_type=='Emergency/Urgent')]).astype(float)
    rm=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
    ols=lambda D,t: np.linalg.lstsq(D,t,rcond=None)[0]
    polyD=lambda v,d: np.column_stack([v**j for j in range(d+1)])
    def nsD(v,kn):
        Mk=len(kn); B=lambda v:np.column_stack([np.ones_like(v),v,v**2,v**3]+[np.maximum(0,v-k)**3 for k in kn])
        C=np.zeros((4,4+Mk)); C[0,2]=1; C[1,3]=1; C[2,4:]=1; C[3,4:]=kn
        N=np.linalg.svd(C)[2][4:].T
        return B(v)@N,(lambda w:B(w)@N)
    def fit(name,idx):
        if name.startswith('poly'):
            d=int(name[4]); b=ols(polyD(x[idx],d),y[idx]); return (lambda r:polyD(x[r],d)@b)
        if name=='spline':
            kn=np.concatenate([[x[idx].min()],np.quantile(x[idx],[j/(nk+1) for j in range(1,nk+1)]),[x[idx].max()]]); D,f=nsD(x[idx],kn); b=ols(D,y[idx]); return (lambda r:f(x[r])@b)
        if name=='lin':
            b=ols(np.column_stack([np.ones(len(idx)),X[idx]]),y[idx]); return (lambda r:np.column_stack([np.ones(len(r)),X[r]])@b)
        mu=X[idx].mean(0); sd=X[idx].std(0,ddof=1); sd[sd==0]=1; Z=(X[idx]-mu)/sd; yt=y[idx]
        def pred(r):
            out=[]
            for q in (X[r]-mu)/sd:
                d=np.round(((Z-q)**2).sum(1),9); o=np.argsort(d,kind='stable')[:kk]; out.append(yt[o].mean())
            return np.array(out)
        return pred
    res={}
    for nm in ['poly1','poly2','poly3','poly4','spline','lin','knn']:
        f=fit(nm,tr); sse=0.0
        for k in range(K):
            a=tr[fold!=k]; v=tr[fold==k]; sse+=float(np.sum((fit(nm,a)(v)-y[v])**2))
        res[nm]=(rm(f(tr),y[tr]),float(np.sqrt(sse/len(tr))),rm(f(ho),y[ho]))
    return res
if __name__=='__main__':
    js=json.load(open('/tmp/claude-0/-home-claude/6398414b-5605-5399-86e9-ef6ff3cd7356/scratchpad/js_out.json')); res=run()
    mx=0
    for e in js['errs']:
        d=max(abs(a-b)/abs(b) for a,b in zip(e[2:5],res[e[0]])); mx=max(mx,d); print(f'{e[0]:7s}',[round(v,6) for v in e[2:5]],[round(v,6) for v in res[e[0]]],f'{d:.1e}')
    print('max relative difference, all 21 errors:',mx)
