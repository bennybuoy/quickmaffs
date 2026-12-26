"""Cross-language checks against installed R. Run with PYTHONPATH=. and R_LIBS_USER set."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.modules["scipy"] = None
import numpy as np
import quickmaffs as qm


R = """
library(quickmaffs)
read <- function(name, g) matrix(readBin(name,"double",g*48),g,byrow=TRUE)
save <- function(name, x) writeBin(as.double(as.matrix(x)),paste0(name,".out"))
y <- read("y",16)
k <- read("k",16)
m <- as.data.frame(t(read("m",5)))
names(m) <- c("arm","id","time","status","age")
x <- cbind(1,m$arm)
de <- quickmaffs_de(read("counts",32),m,~arm,"arm",clusters=m$id)
save("de",de[,c("lfc_log2","se_comp_log2","se_total_log2","t_stat","df_eff",
                "p_comp","q_comp","p_scale","q_scale","gamma_star")])
for (mode in c("cox","finegray")) {
    m$status <- read("m",5)[4,]
    if(mode=="cox") m$status[m$status==2] <- 0
    fit <- quickmaffs_survival(y,m,"time","status","id","age",mode)
    save(mode,fit[,c("beta","loglik","se","p_raw","p_el_spa","t_stat","df_eff","q_bh")])
}
for (method in c("ql_bb","ql_cm")) {
    cl <- if(method=="ql_cm") rep(1:8,each=2)
    s <- quickmaffs_splicing(k,k*0+50,m,~arm,"arm",cl,"id",method)
    save(method,s[,c("delta_psi","dev_null","dev_full","df_eff","t_stat","p_raw","q_bh")])
}
br <- read("br",16)
save("bridge",quickmaffs_bridge_tmt(br,x,c(0,1),m$id,seq_len(48)%%4==0))
save("slope",quickmaffs_glmm(y,x,c(0,1),m$id,Z=x))
save("crossed",quickmaffs_glmm(y,x,c(0,1),m$id,batch_id=(0:47)%%3,topology="crossed"))
save("nested",quickmaffs_glmm(y,x,c(0,1),m$id,batch_id=m$id%/%3,topology="nested"))
z <- cbind(1,rep(c(-1.5,-.5,.5,1.5),12))
save("crossed_slope",quickmaffs_glmm(y,x,c(0,1),m$id,Z=z,batch_id=(0:47)%%3,topology="crossed"))
save("nested_slope",quickmaffs_glmm(y,x,c(0,1),m$id,Z=z,batch_id=m$id%/%3,topology="nested"))
save("q3",quickmaffs_glmm(y,x,c(0,1),m$id,Z=cbind(z,z[,2]^2)))
y[y< -1] <- NA_real_
save("tobit",quickmaffs_glmm(y,x,c(0,1),m$id,limit=-1))
save("dpc",quickmaffs_glmm(y,x,c(0,1),m$id,dpc=c(2,1,1)))
"""


def audit(root):
    rng = np.random.default_rng(236)
    n = 48
    ids = np.arange(n)//4
    arm = np.arange(n)%2
    x = np.column_stack((np.ones(n), arm))
    y = rng.normal(size=(16,n)) + rng.normal(size=(16,12))[:, ids]
    counts = rng.poisson(50, (32,n)).astype(float)
    k = rng.binomial(50,.4,(16,n)).astype(float)
    k[1::2] = 50-k[::2]
    time = rng.integers(1,35,n)
    status = rng.integers(0,3,n)
    age = rng.normal(size=n)
    m = np.array([arm,ids,time,status,age])
    br = y.copy()
    ref = np.arange(n)%4 == 3
    br[:,ref & (ids<3)] = np.nan
    for key, a in dict(y=y, counts=counts, k=k, m=m, br=br).items():
        a.tofile(root/key)
    subprocess.run(["Rscript","--vanilla","-e",R],cwd=root,check=True)
    summary = {}

    def compare(name, columns):
        a = np.array(list(columns.values()), float)
        b = np.fromfile(root/(name+".out")).reshape(a.shape)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_array_equal(np.isposinf(a), np.isposinf(b))
        np.testing.assert_array_equal(np.isneginf(a), np.isneginf(b))
        assert np.isfinite(a).any()

        summary[name] = {key:float(np.max(abs(u[np.isfinite(u)]-v[np.isfinite(u)]),initial=0))
                         for key,u,v in zip(columns,a,b)}
    de = qm.run_de(counts,x,[0,1],clusters=ids,n_threads=1)
    compare('de',{key:de[key] for key in "lfc_log2 se_comp_log2 se_total_log2 t_stat df_eff p_comp q_comp p_scale q_scale gamma_star".split()})
    defaults = {}
    for mode in ["cox","finegray"]:
        metadata = dict(time=time, status=status if mode=="finegray" else (status==1).astype(int),
                        age=age, id=ids)
        opts = dict(time_col="time",status_col="status",cluster_col="id",
                    covariate_cols="age", mode=mode,allow_positional=True)
        fit = qm.run_survival_dataframe(y,metadata,estimator="marginal",**opts)
        keys = "beta loglik se p_raw p_el_spa t_stat df_eff".split()
        compare(mode, {**{key:fit[key] for key in keys}, "q_bh":fit["q_comp"]})
        baseline = qm.run_survival_dataframe(y,metadata,**opts)
        effect = 'log_hr' if mode=='cox' else 'log_shr'
        defaults[mode] = {key:float(np.max(abs(baseline[key]-fit[key])))
                          for key in (effect,"p_comp")}
    for mode in ["ql_bb","ql_cm"]:
        args = k, np.full_like(k,50.), dict(arm=arm,id=ids), "~arm", "arm"
        opts = dict(donor_col="id", method=mode, allow_positional=True,
                    intron_cluster_ids=np.arange(16)//2 if mode=="ql_cm" else None)
        fit = qm.run_splicing_counts(*args,phi=0.,**opts)
        keys = "delta_psi dev_null dev_full df_eff t_stat p_raw q_bh".split()
        compare(mode,{key:fit[key] for key in keys})
        baseline = qm.run_splicing_counts(*args,**opts)
        defaults[mode] = {key:float(np.max(abs(baseline[key]-fit[key])))
                          for key in ("delta_psi","p_raw","t_stat")}
    fit = qm.run_bridge_tmt_proteomics(br,x,[0,1],ids,ref)
    compare("bridge",{k:v for k,v in fit["summary_dict"].items() if k!="protein_id"})
    z = np.column_stack((np.ones(n),np.tile([-1.5,-.5,.5,1.5],12)))
    for mode,kw in [('slope',dict(Z=x)),('crossed',dict(batch_id=np.arange(n)%3,topology='crossed')),
                    ('nested',dict(batch_id=ids//3,topology='nested')),
                    ('crossed_slope',dict(Z=z,batch_id=np.arange(n)%3,topology='crossed')),
                    ('nested_slope',dict(Z=z,batch_id=ids//3,topology='nested')),
                    ('q3',dict(Z=np.column_stack((z,z[:,1]**2)))),
                    ('tobit',dict(limit=-1)),('dpc',dict(dpc=[2,1,1]))]:
        fit = qm.run_glmm_dataframe(y if mode not in ('tobit','dpc') else np.where(y< -1,np.nan,y),
                                    x,[0,1],ids,**kw)
        compare(mode,fit['summary_dict'])
    return summary, defaults


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as path:
        results, defaults = audit(Path(path))
        print(json.dumps(dict(matched=results,python_defaults_vs_matched=defaults),indent=2,allow_nan=False))
        assert max(max(row.values()) for row in results.values()) < 1e-12
