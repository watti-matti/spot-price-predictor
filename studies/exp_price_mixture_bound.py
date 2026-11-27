"""Step 3.2 bound check: FI = sum_k pi_k * P_k over the coupling states {SE1, EE, OWN}.

P_SE1 / P_EE are actual (ORACLE), held, or the day-level forecast plus the held hourly
shape; P_OWN is the v2.21 recipe forecast; pi from exp_coupling_state.py --dump (forecast,
climatology) or the realised state (ORACLE). Measurement only.

Run: python studies/exp_price_mixture_bound.py DIR_WITH_coupling_probs.parquet
"""
import sys; sys.path.insert(0,"studies")
import numpy as np, pandas as pd
import exp_weather_free_l1 as W
S=sys.argv[1]
df=W.load_frame(W.REPO/"data_store"); idx=df.index
C=pd.read_parquet(f"{S}/coupling_probs.parquet")
R=pd.read_parquet("studies/results/exp_weather_free_l1_nf_rows.parquet")
B="WN+gate_cap_s9_dtl_b3_nwc|P"
R=R[["o","t","act",B]].merge(C,on=["o","t"])
loc=idx.tz_convert("Europe/Helsinki"); dcode=pd.factorize(loc.strftime("%Y-%m-%d"))[0]
dstr=pd.Index(pd.unique(loc.strftime("%Y-%m-%d")))
se1,ee=df.se1.values,df.ee.values
t,o=R.t.values,R.o.values
src=np.minimum(dcode[t]-1,dcode[o])            # latest published day
# same local hour on the latest published day (held hourly profile)
first=np.r_[0,np.flatnonzero(np.diff(dcode))+1]; 
def held(v):
    off=t-first[dcode[t]]; pos=first[src]+np.minimum(off,23)
    return v[pos]
def daymean(v):
    ok=np.isfinite(v); s=np.bincount(dcode[ok],weights=v[ok],minlength=dcode.max()+1); c=np.bincount(dcode[ok],minlength=dcode.max()+1)
    return np.where(c>=20,s/np.maximum(c,1),np.nan)
dm={"se1":daymean(se1),"ee":daymean(ee)}
NF=pd.read_parquet("studies/results/exp_neighbour_price_model_from2023_rows.parquet")
fc={}
for z,Z in (("se1","SE1"),("ee","EE")):
    m=NF[NF.zone==Z]; fc[z]=dict(zip(zip(dstr.get_indexer(m.d0_date),dstr.get_indexer(m.D_date)),m.lvl))
def fcast(z,v):
    h=held(v); lv=np.array([dm[z][d] if d<=do else fc[z].get((do,d),np.nan) for d,do in zip(dcode[t],dcode[o])])
    return np.where(np.isfinite(lv), h - dm[z][src] + lv, h)
P={"own":R[B].values}
pr={"fc":R[["p_full_SE1","p_full_EE","p_full_OWN"]].values,
    "clim":R[["p_climatology_SE1","p_climatology_EE","p_climatology_OWN"]].values,
    "oracle":np.eye(3)[R.y.values]}
nb={"actual":(se1[t],ee[t]),"held":(held(se1),held(ee)),"dayfc+shape":(fcast("se1",se1),fcast("ee",ee))}
arms={"FI recipe":P["own"]}
for nk,(a,b) in nb.items():
    for pk,p in pr.items():
        if nk!="actual" and pk=="oracle": pass
        arms[f"{nk:11s} x pi_{pk}"]=p[:,0]*a+p[:,1]*b+p[:,2]*P["own"]
ts=idx[t]; mo=ts.month
seg={"all":np.ones(len(R),bool),"winter":np.isin(mo,[11,12,1,2]),"top10":(R.act>=123.5).values,"Nov26":(ts>=pd.Timestamp("2026-11-01",tz="UTC")),
     "lead1":(R.lead==1).values,"lead2-3":R.lead.isin([2,3]).values,"lead4-7":(R.lead>=4).values}
print(f"{'arm':30s} "+" ".join(f"{k:>14s}" for k in seg))
base={k:np.nanmean(np.abs(P['own']-R.act.values)[m]) for k,m in seg.items()}
for a,v in arms.items():
    e=np.abs(v-R.act.values)
    print(f"{a:30s} "+" ".join(f"{np.nanmean(e[m]):6.2f} {100*(np.nanmean(e[m])/base[k]-1):+6.1f}%" for k,m in seg.items()))
