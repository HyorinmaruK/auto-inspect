"""Replot published Table I and Table IV numbers (transcribed from the Nov 20 2026 PDF).
No new simulation: every value below is copied from the source paper's tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Table IV: (sigma_cm, rho_cm) -> (C600, contacts) for tanks and boilers
T4 = {
 "tanks": {1.25: [(13,.866,.33),(16,.800,.08),(19,.664,0),(22,.661,0),(25,.584,0)],
           2.5:  [(13,.861,6.42),(16,.796,1.50),(19,.663,0),(22,.660,0),(25,.586,0)],
           5.0:  [(13,.862,36.92),(16,.794,11.42),(19,.665,1.83),(22,.663,.75),(25,.582,.33)]},
 "boilers": {1.25: [(13,.981,1.75),(16,.978,1.25),(19,.895,.67),(22,.894,.58),(25,.892,.42)],
           2.5:  [(13,.981,7.75),(16,.979,5.00),(19,.968,.50),(22,.967,.42),(25,.966,.25)],
           5.0:  [(13,.982,37.75),(16,.979,21.67),(19,.896,2.92),(22,.895,1.67),(25,.969,1.67)]},
}
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
cols = {1.25: "#1b9e77", 2.5: "#d95f02", 5.0: "#7570b3"}
mk = {13: "o", 16: "s", 19: "^", 22: "v", 25: "X"}
for ax, fam in zip(axs, ["tanks", "boilers"]):
    for s, rows in T4[fam].items():
        xs = [r[2] for r in rows]; ys = [r[1] for r in rows]
        ax.plot(xs, ys, "-", color=cols[s], lw=0.8, alpha=0.7)
        for r in rows:
            ax.plot(r[2], r[1], mk[r[0]], color=cols[s], ms=4.5, mfc="white" if r[0]==25 else cols[s])
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(-0.1, 60)
    ax.set_xlabel("contact events per mission")
    ax.set_title(f"({'a' if fam=='tanks' else 'b'}) {fam}, clean air, Grid, n=12", fontsize=8)
    ax.grid(alpha=0.3, lw=0.4)
axs[0].set_ylabel(r"coverage $C(600)$")
from matplotlib.lines import Line2D
h = [Line2D([],[],color=c,lw=1.2,label=fr"$\sigma$={s:g} cm") for s,c in cols.items()]
h += [Line2D([],[],ls="",marker=m,color="k",mfc="white" if r==25 else "k",label=(f"{r} cm" + (" (fixed)" if r==25 else ""))) for r,m in mk.items()]
fig.legend(handles=h, loc="center right", fontsize=7, frameon=False)
fig.tight_layout(rect=(0,0,0.83,1))
fig.savefig("figs/sweep_tradeoff.pdf")

# Table I: clean-air C(600) mean [CI] and contacts, per planner x margin
T1 = {"tanks": [("Grid",.59,.47,.71,0,.86,.83,.89,6.4),("Tree",.56,.46,.67,0,.83,.79,.87,5.1),("Hybrid",.57,.47,.67,0,.82,.77,.87,4.3)],
      "boilers": [("Grid",.97,.95,.98,.2,.98,.98,.98,7.8),("Tree",.97,.95,.98,0,.98,.98,.99,9.7),("Hybrid",.97,.95,.98,0,.98,.98,.99,5.8)]}
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True)
for ax, fam in zip(axs, ["tanks", "boilers"]):
    for i,(p,f,fl,fh,fc,a,al,ah,ac) in enumerate(T1[fam]):
        ax.errorbar(i-0.15, f, yerr=[[f-fl],[fh-f]], fmt="o", mfc="white", color="#444", ms=4, capsize=2, lw=0.8)
        ax.errorbar(i+0.15, a, yerr=[[a-al],[ah-a]], fmt="o", color="#d95f02", ms=4, capsize=2, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([r[0] for r in T1[fam]])
    ax.set_title(fam + ", clean air", fontsize=8); ax.grid(axis="y", alpha=0.3, lw=0.4)
    ax.set_ylim(0.4, 1.02)
axs[0].set_ylabel(r"$C(600)$, mean, 95% CI")
axs[0].plot([],[],"o",mfc="white",color="#444",label="fixed 0.25 m"); axs[0].plot([],[],"o",color="#d95f02",label="adaptive 0.13 m")
axs[0].legend(fontsize=6.5, loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig("figs/ablation_c600.pdf")
print("ok")
