"""Score nuclear-deficit inputs within sections defined by the UMM schedule
as known at the forecast origin (studies/results/step1_umm_nuclear.md).

usage: python studies/umm_sections.py STORE ROWS FITS [FROM TO]
"""
import sys, importlib.util
import numpy as np, pandas as pd
from pathlib import Path
S=sys.argv[1]; rows=sys.argv[2]
sys.path.insert(0,"."); from src import umm_history as um
spec=importlib.util.spec_from_file_location('w','studies/exp_weather_free_l1.py'); w=importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
df=w.load_frame(Path(S)); idx=df.index
R=pd.read_parquet(rows)
lo,hi=(sys.argv[4],sys.argv[5]) if len(sys.argv)>5 else ("2000-01-01","2100-01-01")
ts=idx[R.t.values]; R=R[(ts>=lo)&(ts<hi)].reset_index(drop=True)
print(f"window {lo} .. {hi}: {len(R):,} hours, {R.o.nunique()} origins")
U=pd.read_parquet("data_store/market_umm_nuclear.parquet"); U=U[U.area=="FI"]
uh=np.zeros(len(R)); u0=np.zeros(len(R)); typ=np.zeros(len(R))
for o,ix in R.groupby("o").indices.items():
    k=um.as_known_at(U,idx[o]); t=R.t.values[ix]
    uh[ix]=np.minimum(um.unavailable_mw(k,idx[t],"FI"),4400)/1000
    u0[ix]=min(um.unavailable_mw(k,idx[[o]],"FI")[0],4400)/1000
    # planned (1) vs unplanned (2) share at the target hours
    kp=k[k.unavailability_type==1]
    typ[ix]=np.minimum(um.unavailable_mw(kp,idx[t],"FI"),4400)/1000
R["uh"],R["u0"],R["uplan"]=uh,u0,typ
nuc=pd.Series(df.nuclear_mw.values*4372.0,index=idx); lvl=nuc.rolling(25,center=True,min_periods=12).max()
D=((lvl.rolling("180D",min_periods=720).max()-lvl).clip(lower=0)/1000).values
R["real"]=D[R.t.values]

def hac(d,L=7):
    d=d-d.mean(); n=len(d); g=[(d[k:]*d[:n-k]).sum()/n for k in range(L+1)]
    return np.sqrt((g[0]+2*sum((1-k/(L+1))*g[k] for k in range(1,L+1)))/n)
du=R.uh-R.u0
secs=[("ALL hours",R.uh>-1),("schedule shows reduced output (u >= 0.3 GW)",R.uh>=0.3),
      ("  of which a big outage (u >= 0.8 GW)",R.uh>=0.8),
      ("  of which planned (maintenance, u_plan >= 0.3)",R.uplan>=0.3),
      ("schedule changes over horizon (|du| >= 0.3 GW)",du.abs()>=0.3),
      ("  outage starts after origin (du >= +0.3)",du>=0.3),
      ("  outage ends after origin (du <= -0.3)",du<=-0.3),
      ("no announced reduction (u < 0.05)",R.uh<0.05),
      ("[outcome-defined] realised deficit >= 1 GW",R.real>=1.0)]
for F in sys.argv[3].split(","):
    print(f"\n=== {F}   (MAE EUR/MWh; change vs held deficit P; DM t on per-origin sums)")
    print(f"{'section':50s} {'hours':>6s} {'orig':>4s} {'P':>6s}  {'Q sched':>16s}  {'R returns':>16s}  {'O perfect':>16s}")
    for nm,m in secs:
        r=R[m.values]; eP=(r[F+"|P"]-r.act).abs(); line=f"{nm:50s} {len(r):6d} {r.o.nunique():4d} {eP.mean():6.2f}"
        for k in "QRO":
            e=(r[F+"|"+k]-r.act).abs(); dd=(eP-e).groupby(r.o).sum().values
            t=dd.mean()/hac(dd) if len(dd)>10 else np.nan
            line+=f"  {100*(1-e.mean()/eP.mean()):+6.2f}% t{t:+5.2f}"
        print(line)
