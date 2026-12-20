"""Build the paper figures from the saved measurements and framebuffer captures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

DATA = Path("results/study")
OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
ink, slate, blue, teal, orange = "#122f41", "#536878", "#3864aa", "#008474", "#c5512f"
palette = [slate, "#919b9c", blue, teal, orange]
ids = ["fixed", "skip8", "flat8", "flat4", "hier"]
labels = ["Fixed", "Skip 8", "Flat 8", "Flat 4", "8 → 4"]
plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbcad1",
                     "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlepad": 10,
                     "xtick.color": slate, "ytick.color": slate, "axes.axisbelow": True})
keys = ["volume", "size", "material", "yaw", "pitch", "zoom", "opacity", "method"]
gpu = pd.read_csv(DATA/"gpu.csv", dtype={"yaw":float,"pitch":float,"zoom":float})
counts = pd.read_csv(DATA/"counts.csv", dtype={"yaw":float,"pitch":float,"zoom":float})
stats = gpu.groupby(keys)[["wall_ms","draw_ms"]].median().reset_index().merge(counts, on=keys,
                                                                            validate="one_to_one")
stats.to_csv(DATA/"summary.csv", index=False)
cpu = pd.read_csv(DATA/"cpu.csv")
center = stats[stats.volume == "center"]
frame = center[center["size"] == 512]
front = frame[frame.yaw == 35]
methods = front[front.material == "rock"].set_index("method").loc[ids]


def save(fig, name):
    fig.savefig(OUT/(name+".png"), dpi=270, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def image(ax, data, title):
    ax.imshow(data, interpolation="nearest")
    ax.set_title(title, loc="left", pad=6)
    ax.axis("off")


def renders():
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.25))
    for ax, material, label in zip(axes, ("rock", "pores"), ("A    Solid matrix", "B    Pore space")):
        pixels = np.load(DATA/f"center_{material}_512.npz")["hier"]
        image(ax, pixels[18:-18,18:-18,:3], label)
    fig.subplots_adjust(wspace=.04)
    save(fig, "study_render")
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.4))
    pixels = np.load(DATA/"thin_pores_256.npz")
    image(axes[0], np.clip(pixels["fixed"][10:-10,10:-10,:3]*4,0,1), "A    Fixed step")
    image(axes[1], np.clip(pixels["hier"][10:-10,10:-10,:3]*4,0,1), "B    Hierarchical")
    image(axes[2], np.any(pixels["fixed"][10:-10,10:-10,:3]>0,axis=-1).astype(float),
          "C    Visible pixels")
    axes[2].images[0].set_cmap("gray")
    fig.subplots_adjust(wspace=.05)
    save(fig, "study_thin")
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.6))
    data = np.load(DATA/"center_rock_512.npz")
    for ax, name, caption in zip(axes, ["flat8","flat4","hier"],
                                 ["A    Flat 8", "B    Flat 4", "C    Hierarchical"]):
        obj = ax.imshow(data[name][18:-18,18:-18,3], cmap="inferno", vmin=0,
                        vmax=max(data[k][:,:,3].max() for k in ("flat8","flat4","hier")))
        ax.axis("off")
        ax.set_title(caption, loc="left", pad=6)
    fig.subplots_adjust(wspace=.04)
    fig.colorbar(obj, ax=axes, shrink=.88, pad=.015, aspect=16)
    save(fig,"study_maps")


def performance():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.65), gridspec_kw={"wspace":.43})
    y = np.arange(len(ids))
    for ax in axes:
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#dce4e7", linewidth=.65)
    left = np.zeros(len(ids))
    for metric, label, color in zip(["samples","brick","subbrick"],["Voxels","Bricks","Children"],
                                    [blue,teal,orange]):
        values = methods[metric].to_numpy()/1e6
        axes[0].barh(y,values,left=left,height=.56,color=color,label=label)
        left += values
    axes[0].set_title("A    Texture lookups (millions)",loc="left")
    axes[0].legend(ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),
                   handlelength=1, columnspacing=1, fontsize=8)
    selected = gpu.query("volume == 'center' and size == 512 and yaw == 35 and material == 'rock'")
    for i,(metric,label,color) in enumerate([("draw_ms","GPU draw",blue),("wall_ms","Draw + readback",orange)]):
        q = selected.groupby("method")[metric].quantile([.25,.5,.75]).unstack().loc[ids]
        axes[1].errorbar(q[.5], y+.12*(2*i-1), xerr=[q[.5]-q[.25],q[.75]-q[.5]],
                         fmt="o", markersize=4.5, color=color, capsize=2.5, label=label)
    axes[1].set_xlim(left=0)
    axes[1].set_title("B    Median latency (ms)", loc="left")
    axes[1].legend(ncol=2, frameon=False, loc="upper center",bbox_to_anchor=(.5,-.14),
                   columnspacing=1,handlelength=1,fontsize=8)
    save(fig,"study_fetches")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), gridspec_kw={"wspace":.42})
    pairs = frame.set_index(["material","yaw","method"]).sort_index()
    for ax, metric, title in zip(axes, ["samples","wall_ms"],["A    Change in voxel reads","B    Change in wall time"]):
        values = pairs[metric].unstack()
        for offset, base, color, label in [(-.13,"flat8",blue,"vs. Flat 8"),(.13,"flat4",teal,"vs. Flat 4")]:
            change = 100*(values.hier / values[base]-1)
            ordered = [change.loc[(m,a)] for m in ("rock","pores") for a in (0,35,70)]
            ax.barh(np.arange(6)+offset, ordered, height=.24, color=color, label=label)
        ax.set_yticks(np.arange(6), ["Rock  0°","35°","70°","Pores  0°","35°","70°"])
        ax.invert_yaxis()
        ax.axvline(0,color=ink,lw=.8)
        ax.axhline(2.5,color="#bfd0d4",lw=.7)
        ax.grid(axis="x",color="#dce4e7",lw=.6)
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.set_title(title,loc="left")
        ax.legend(ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),fontsize=8)
    save(fig,"study_paired")

def structure():
    fig, axes = plt.subplots(2, 3, figsize=(7.45, 4.1), gridspec_kw={"height_ratios":[1,.8]})
    for index, side in enumerate([16, 4, 1]):
        name = f"tiles{side}"
        image(axes[0,index], np.load(DATA/f"{name}_rock_256.npz")["hier"][:,:,:3],
              f"{chr(65+index)}    {side}-voxel tiles")
        ax = axes[1,index]
        rows = stats[stats.volume == name]
        reads = rows.pivot_table(index=["material","yaw"],columns="method",values="samples")
        ratio = reads.div(reads.fixed,axis=0).mean()
        bars = ax.bar(["Flat 8","Flat 4","8 → 4"],100*ratio[["flat8","flat4","hier"]],color=palette[2:],width=.67)
        ax.set_ylim(0,127)
        ax.set_yticks([0,50,100],["0%","50%","100%"])
        ax.bar_label(bars, fmt="%.1f%%",fontsize=8.5,padding=2)
        ax.grid(axis="y",color="#dce4e7")
    fig.subplots_adjust(wspace=.4,hspace=.19)
    save(fig,"study_structure")


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(7.45,2.75),gridspec_kw={"wspace":.31})
    for j, method in enumerate(ids):
        subset = stats[(stats.method==method) & (stats.material=="rock") & (stats.yaw==35)]
        resolution = subset.query("volume == 'center'").sort_values("size")
        volume = subset.query("size == 256 and volume in ['center','crop128','crop512']")
        volume = volume.set_index("volume").loc[["crop128","center","crop512"]]
        for ax, subset in zip(axes,[resolution, volume]):
            ax.plot([0,1,2],subset.wall_ms, color=palette[j], marker=["o","^","s","D","X"][j],
                    label=labels[j],ms=4,lw=1.5)
    for ax,title,x in zip(axes,["A    Image size, 256³ crop","B    Crop size, 256² image"],
                          [["128²","256²","512²"],["128³","256³","512³"]]):
        ax.set_title(title,loc="left")
        ax.set_xticks([0,1,2],x)
        ax.grid(axis="y",color="#dce4e7")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Median wall time (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,-.19),
               ncol=5,frameon=False)
    save(fig,"study_scale")


def cpu_chart():
    values = cpu.groupby(["material","yaw","method","mode"]).ms.median().unstack(["method","mode"])
    fig, axes = plt.subplots(1,2,figsize=(7.45,2.6),gridspec_kw={"wspace":.3})
    for ax,mode,title in zip(axes,["rebuild","cached"],["A    Rebuild every frame","B    Reuse min/max bounds"]):
        for offset, (method,color,label) in enumerate(zip(["adaptive","hierarchical"],[blue,orange],["Flat 8","8 → 4"])):
            medians = [values.loc[(m,y),(method,mode)] for m in ("rock","pores") for y in (0,35,70)]
            ax.bar(np.arange(6)+.35*(offset-.5),medians,width=.34,color=color,label=label)
        ax.set_xticks(np.arange(6),["0°","35°","70°"]*2)
        ax.set_xlabel("Rock                     Pores")
        ax.axvline(2.5,color="#ced9dc",lw=.8)
        ax.set_ylabel("Median time (ms)")
        ax.grid(axis="y",color="#dce4e7")
        ax.set_title(title,loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,-.29),
               ncol=2,frameon=False)
    save(fig,"study_cpu")


if __name__ == "__main__":
    renders()
    performance()
    structure()
    scaling()
    cpu_chart()
