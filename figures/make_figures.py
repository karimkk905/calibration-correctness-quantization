import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#8A94A6","axes.linewidth":0.8,"xtick.color":"#333","ytick.color":"#333","savefig.dpi":300})
G,A,INK,GRID="#2563A8","#C46A12","#14213D","#E3E6EC"
src=["S1\nWikiText2","S2\nGSM8K ans.","S3 own\ncorrect","S4 own\nwrong"]
data={"1.5B":dict(g=[63.7,69.3,69.0,69.0],gs=[0.50,0.13,0.35,0.84],a=[68.1,67.2,69.0,68.5],as_=[0.99,0.55,1.26,1.55],fp=75.4,rtn=65.4,yl=(60,80)),
      "0.5B":dict(g=[29.2,40.3,43.2,43.0],gs=[1.03,0.72,1.21,0.81],a=[33.9,31.4,32.7,32.9],as_=[1.84,0.72,0.96,0.88],fp=49.7,rtn=28.6,yl=(25,55))}
# Fig 2
fig,axs=plt.subplots(1,2,figsize=(7.16,2.5))
for ax,(m,d) in zip(axs,data.items()):
    x=range(4)
    ax.axhline(d["fp"],color=INK,ls="--",lw=1); ax.axhline(d["rtn"],color="#8A94A6",ls=":",lw=1.2)
    ax.text(3.45,d["fp"]+0.3,f"FP16 {d['fp']}",ha="right",va="bottom",color=INK,fontsize=7)
    ax.text(3.45,d["rtn"]-0.3,f"RTN {d['rtn']}",ha="right",va="top",color="#555",fontsize=7)
    ax.errorbar([i-0.12 for i in x],d["g"],yerr=d["gs"],fmt="o",color=G,ms=5,capsize=0,lw=1.2,label="GPTQ")
    ax.errorbar([i+0.12 for i in x],d["a"],yerr=d["as_"],fmt="s",color=A,ms=4.5,capsize=0,lw=1.2,label="AWQ")
    for i in x:
        ax.text(i-0.22,d["g"][i],f"{d['g'][i]}",ha="right",va="center",fontsize=6.5,color=INK)
        ax.text(i+0.12,d["a"][i]-d["as_"][i]-0.4,f"{d['a'][i]}",ha="center",va="top",fontsize=6.5,color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels(src,fontsize=7); ax.set_ylim(*d["yl"]); ax.set_xlim(-0.75,3.5)
    ax.yaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f"Qwen2.5-{m}-Instruct, 4-bit",fontsize=8,color=INK,loc="left")
    ax.set_ylabel("GSM8K accuracy (%)")
h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,frameon=False,loc="upper center",ncol=2,fontsize=7.5)
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig("fig2_source.png"); plt.close()
# Fig 3 fragility
sets=["1.5B · 4-bit","0.5B · 4-bit","1.5B · 3-bit"]; gg=[5.6,11.1,29.8]; aa=[-0.9,-2.5,2.8]
fig,ax=plt.subplots(figsize=(3.5,2.2)); import numpy as np
y=np.arange(3)[::-1]; h=0.34
ax.barh(y+h/2+0.02,gg,h,color=G,label="GPTQ"); ax.barh(y-h/2-0.02,aa,h,color=A,label="AWQ")
for yi,v in zip(y,gg): ax.text(v+0.5,yi+h/2+0.02,f"+{v}",va="center",fontsize=7,color=INK)
for yi,v in zip(y,aa): ax.text((v+0.5) if v>0 else 0.5,yi-h/2-0.02,f"{v:+.1f}".replace("-","−"),va="center",fontsize=7,color=INK)
ax.axvline(0,color=INK,lw=0.8); ax.set_yticks(y); ax.set_yticklabels(sets)
ax.set_xlabel("Gain from math calibration, S2 − S1 (points)"); ax.set_xlim(-4,34)
ax.xaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=7,loc="upper right")
fig.tight_layout(); fig.savefig("fig3_fragility.png"); plt.close()
# Fig 4 forest
rows=[("1.5B · 4-bit · GPTQ",0.05,-1.05,1.15,5,G,"+0.05 (−1.1, +1.2)"),("1.5B · 4-bit · AWQ",0.48,-0.70,1.67,5,A,"+0.48 (−0.7, +1.7)"),("0.5B · 4-bit · GPTQ",0.23,-2.13,2.58,3,G,"+0.23 (−2.1, +2.6)"),
      ("0.5B · 4-bit · AWQ",-0.20,-0.82,0.41,3,A,"−0.20 (−0.8, +0.4)"),("1.5B · 3-bit · GPTQ",0.64,-5.41,6.69,5,G,"+0.64 (−5.4, +6.7)")]
fig,ax=plt.subplots(figsize=(3.5,2.3))
for i,(lab,m,lo,hi,n,c,txt) in enumerate(rows):
    yy=len(rows)-1-i; ax.plot([lo,hi],[yy,yy],color=c,lw=1.6); ax.plot(m,yy,"o" if c==G else "s",color=c,ms=5)
    ax.text(7.6,yy,f"{txt} · n={n}",va="center",fontsize=6.3,color=INK)
ax.axvline(0,color=INK,lw=0.8); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1],fontsize=7)
ax.set_xlim(-8,8); ax.set_xticks([-8,-4,0,4,8]); ax.set_xlabel("Correct − incorrect (S3 − S4), accuracy points")
ax.xaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
fig.subplots_adjust(left=0.32,right=0.66,bottom=0.2,top=0.97); fig.savefig("fig4_correctness.png"); plt.close()
# Fig 1 pipeline
fig,ax=plt.subplots(figsize=(7.16,1.9)); ax.set_xlim(0,100); ax.set_ylim(0,34); ax.axis("off")
def box(x,y,w,h,t,sub,ec="#8A94A6",tc=INK):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.2",fc="white",ec=ec,lw=0.9))
    ax.text(x+w/2,y+h-1.8,t,ha="center",va="top",fontsize=7.2,weight="bold",color=tc,linespacing=1.1)
    nl=t.count("\n")
    ax.text(x+w/2,y+h-5.6-3.6*nl,sub,ha="center",va="top",fontsize=6.1,color="#333",linespacing=1.3)
def arr(x1,x2,y=17): ax.annotate("",(x2,y),(x1,y),arrowprops=dict(arrowstyle="-|>",color="#8A94A6",lw=1))
box(1,3,16,28,"Calibration text","S1 WikiText2\nS2 GSM8K answers\nS3 own, correct\nS4 own, incorrect\n128 × 512 tokens")
arr(17.8,20.3)
box(21,3,17,28,"Original model,\nlayer by layer","collect each linear\nlayer's inputs X\n(earlier layers\nalready quantized)")
arr(38.8,41.3)
box(41.5,18,20,13,"GPTQ","H = 2XXᵀ; corrects\nweights column by column",ec=G,tc=G)
box(41.5,3,20,13,"AWQ","mean |X| per channel;\nscale, α by output error",ec=A,tc=A)
arr(62.3,64.5)
box(65,3,15,28,"Quantized\nmodel","3- or 4-bit,\ngroups of 128,\nstored as FP16\n(simulated)")
arr(80.8,83.3)
box(84,3,15,28,"GSM8K test","1,319 problems,\ngreedy decoding,\n≤ 1,024 tokens")
fig.savefig("fig1_pipeline.png",bbox_inches="tight"); plt.close()
print("ok")
# column-width versions
fig,axs=plt.subplots(2,1,figsize=(3.5,4.6))
for ax,(m,d) in zip(axs,data.items()):
    x=range(4)
    ax.axhline(d["fp"],color=INK,ls="--",lw=1); ax.axhline(d["rtn"],color="#8A94A6",ls=":",lw=1.2)
    ax.text(3.45,d["fp"]+0.3,f"FP16 {d['fp']}",ha="right",va="bottom",color=INK,fontsize=6.5)
    ax.text(3.45,d["rtn"]-0.3,f"RTN {d['rtn']}",ha="right",va="top",color="#555",fontsize=6.5)
    ax.errorbar([i-0.12 for i in x],d["g"],yerr=d["gs"],fmt="o",color=G,ms=4.5,capsize=0,lw=1.1,label="GPTQ")
    ax.errorbar([i+0.12 for i in x],d["a"],yerr=d["as_"],fmt="s",color=A,ms=4,capsize=0,lw=1.1,label="AWQ")
    for i in x:
        ax.text(i-0.2,d["g"][i],f"{d['g'][i]}",ha="right",va="center",fontsize=6,color=INK)
        ax.text(i+0.12,d["a"][i]-d["as_"][i]-0.4,f"{d['a'][i]}",ha="center",va="top",fontsize=6,color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels(src,fontsize=6.5); ax.set_ylim(*d["yl"]); ax.set_xlim(-0.8,3.5)
    ax.yaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f"Qwen2.5-{m}-Instruct, 4-bit",fontsize=7.5,color=INK,loc="left")
    ax.set_ylabel("GSM8K accuracy (%)",fontsize=7); ax.tick_params(labelsize=6.5); ax.set_yticks(range(d["yl"][0],d["yl"][1]+1,5))
h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,frameon=False,loc="upper center",ncol=2,fontsize=7)
fig.tight_layout(rect=(0,0,1,0.96)); fig.savefig("fig2_source_col.png"); plt.close()
fig,ax=plt.subplots(figsize=(3.5,3.9)); ax.set_xlim(0,100); ax.set_ylim(0,112); ax.axis("off")
def vbox(x,y,w,h,t,sub,ec="#8A94A6",tc=INK):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.5",fc="white",ec=ec,lw=0.9))
    ax.text(x+w/2,y+h-2.5,t,ha="center",va="top",fontsize=7,weight="bold",color=tc)
    ax.text(x+w/2,y+h-8,sub,ha="center",va="top",fontsize=6,color="#333",linespacing=1.25)
def darr(y1,y2,x=50): ax.annotate("",(x,y2),(x,y1),arrowprops=dict(arrowstyle="-|>",color="#8A94A6",lw=1))
vbox(5,89,90,22,"Calibration text (one source per run)","S1 WikiText2 · S2 GSM8K answers\nS3 own, correct · S4 own, incorrect\n128 sequences × 512 tokens")
darr(88,86.5)
vbox(5,68,90,18,"Original model, layer by layer","collect each linear layer's inputs X\n(earlier layers already quantized)")
darr(67,64.5)
vbox(5,47,43,16,"GPTQ","H = 2XXᵀ; corrects\nweights column by column",ec=G,tc=G)
vbox(52,47,43,16,"AWQ","mean |X| per channel;\nscale, α by output error",ec=A,tc=A)
darr(46,41.5)
vbox(5,24,90,16,"Quantized model","3- or 4-bit, groups of 128, stored as FP16 (simulated)")
darr(23,18.5)
vbox(5,1,90,16,"GSM8K test","1,319 problems, greedy decoding, ≤ 1,024 tokens")
fig.savefig("fig1_pipeline_col.png",bbox_inches="tight"); plt.close()
print("col ok")
