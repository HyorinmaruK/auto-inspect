"""Replot numbers from the published tables of the Dec 14 2026 manuscript
(source/original_dec14.txt, Tables I, IV, V, VII). No simulation is run here;
every value is transcribed. Original per-vessel data/code were not available."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})

# Fig 1: C(600) mean [95% CI] per planner x margin, clean air (Tables I and V)
D = {"tanks": [("Grid",(.59,.47,.71),(.86,.83,.89)),("Tree",(.56,.46,.67),(.83,.79,.87)),("Hybrid",(.57,.47,.67),(.82,.77,.87)),
               ("NBVP",(.37,.31,.45),(.65,.54,.76)),("NBVP-I",(.31,.28,.36),(.54,.45,.63))],
     "boilers": [("Grid",(.97,.95,.98),(.98,.98,.98)),("Tree",(.97,.95,.98),(.98,.98,.99)),("Hybrid",(.97,.95,.98),(.98,.98,.99)),
               ("NBVP",(.91,.89,.93),(.95,.93,.96)),("NBVP-I",(.91,.88,.93),(.95,.92,.97))]}
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.1), sharey=True)
for ax, fam in zip(axs, ["tanks", "boilers"]):
    for i,(p,f,a) in enumerate(D[fam]):
        ax.errorbar(i-0.17, f[0], yerr=[[f[0]-f[1]],[f[2]-f[0]]], fmt="o", mfc="white", color="#444", ms=3.5, capsize=1.5, lw=0.8)
        ax.errorbar(i+0.17, a[0], yerr=[[a[0]-a[1]],[a[2]-a[0]]], fmt="o", color="#d95f02", ms=3.5, capsize=1.5, lw=0.8)
    ax.axvspan(2.5, 4.5, color="#eee", zorder=0)
    ax.set_xticks(range(5)); ax.set_xticklabels([r[0] for r in D[fam]], rotation=40, fontsize=6.5)
    ax.set_title(fam + ", clean air, n=12", fontsize=7.5); ax.grid(axis="y", alpha=0.3, lw=0.4)
    ax.set_ylim(0.25, 1.02); ax.set_xlim(-0.5, 4.5)
axs[0].set_ylabel(r"coverage $C(600)$")
axs[0].plot([],[],"o",mfc="white",color="#444",label=r"fixed, $\rho_c$=0.25 m"); axs[0].plot([],[],"o",color="#d95f02",label=r"adaptive, $\rho_m$=0.13 m")
axs[0].legend(fontsize=6, loc="lower left", frameon=False)
fig.tight_layout(pad=0.3); fig.savefig("figs/ablation_nbvp_c600.pdf")

# Fig 2: drift study, Grid (Table VII means)
drift = [0,2,5,10,20,40]
T7 = {"tanks": ([.59,.58,.62,.62,.64,.71],[.86,.86,.87,.85,.82,.80],[0,0,0,.8,6.3,33.6],[6.4,16.3,21.3,18.3,35.6,78.2]),
      "boilers": ([.97,.97,.97,.97,.90,.95],[.98,.98,.99,.99,.98,.93],[.2,.7,1.2,2.2,11.0,56.4],[7.8,16.2,28.7,34.6,45.1,87.7])}
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9))
x = range(len(drift))
for fam, ls in [("tanks","-"),("boilers","--")]:
    cf, ca, kf, ka = T7[fam]
    axs[0].plot(x, cf, ls, marker="o", mfc="white", color="#444", ms=3, lw=0.8)
    axs[0].plot(x, ca, ls, marker="o", color="#d95f02", ms=3, lw=0.8)
    axs[1].plot(x, kf, ls, marker="o", mfc="white", color="#444", ms=3, lw=0.8)
    axs[1].plot(x, ka, ls, marker="o", color="#d95f02", ms=3, lw=0.8)
for ax in axs:
    ax.set_xticks(list(x)); ax.set_xticklabels([str(d) for d in drift]); ax.grid(alpha=0.3, lw=0.4)
    ax.set_xlabel("drift [cm per 100 m]")
axs[0].set_ylabel(r"$C(600)$"); axs[0].set_ylim(0.5, 1.02)
axs[1].set_ylabel("contacts / mission")
h = [Line2D([],[],marker="o",mfc="white",color="#444",ls="",ms=3,label="fixed"), Line2D([],[],marker="o",color="#d95f02",ls="",ms=3,label="adaptive"),
     Line2D([],[],color="k",ls="-",lw=0.8,label="tanks"), Line2D([],[],color="k",ls="--",lw=0.8,label="boilers")]
axs[1].legend(handles=h, fontsize=5.8, frameon=False, loc="upper left")
fig.tight_layout(pad=0.3); fig.savefig("figs/drift.pdf")
print("ok")
