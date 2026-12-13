"""Plot the two limiting exponents in the unequal-community comparison.

The curves are analytic. No graphs are simulated and no fitted data are used.
"""
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def optimum(s, r, m):
    """Maximize F_s(t;m) on [0,log(1/r)] via the positive root for exp(t)."""
    w = (2*s-1)*m
    disc = math.sqrt(w*w + 4*s*r*(1-s))
    y = ((w+disc)/(2*s*r) if w >= 0 else 2*(1-s)/(disc-w))
    t = min(math.log(1/r), max(0.0, math.log(y)))
    return w*t - s*r*math.expm1(t) - (1-s)*math.expm1(-t)


def exponents(a, r):
    assert 0 < a <= .5 and 0 < r < 1
    m_sp = (1+r)/2
    m_or = (1-r)/math.log(1/r)
    j = min(optimum(s, r, m_sp) for s in (a, 1-a))
    return j, optimum(a, r, m_or)


def main():
    r = .25
    a = np.linspace(.05, .5, 451)
    j, h = np.array([exponents(s, r) for s in a]).T
    assert np.all(j[:-1] < h[:-1]) and abs(j[-1]-h[-1]) < 1e-14
    x0 = .2
    j0, h0 = exponents(x0, r)
    print(f"a={x0:g}  r={r:g}  j={j0:.10f}  h={h0:.10f}  gap={h0-j0:.10f}")
    plt.rcParams.update({"font.family":"serif", "mathtext.fontset":"stix",
                         "font.size":10, "pdf.fonttype":42, "axes.linewidth":.65})
    fig, ax = plt.subplots(figsize=(6.5, 2.65))
    dark, warm = "#164e78", "#ae5012"
    ax.grid(axis="y", lw=.5, color="#dae0e6")
    ax.set_axisbelow(True)
    ax.fill_between(a,j,h,color="#e9f0f5",zorder=1)
    ax.plot(a,h,color=dark,lw=1.7,zorder=3)
    ax.plot(a,j,color=warm,ls="--",lw=1.7,zorder=3)
    ax.vlines(x0,j0,h0,colors="#74838d",lw=1,zorder=2)
    for y,c,dy in [(j0,warm,-12),(h0,dark,6)]:
        ax.plot(x0,y,marker="o",markerfacecolor="white",markeredgewidth=1.15,
                color=c,ms=5,zorder=4)
        ax.annotate(f"{y:.5f}",(x0,y),textcoords="offset points",ha="center",
                    xytext=(0,dy),color=c,fontsize=9)
    ax.text(.352,.128,r"Oracle  $h$",color=dark,ha="center",va="bottom")
    ax.text(.39,.096,r"Spectral clustering  $j$",color=warm,ha="center",va="center")
    ax.set_ylim(.075,.14)
    ax.set_xlim(.05,.5)
    ax.set_yticks([.08,.09,.10,.11,.12,.13,.14])
    ax.set_xticks([.05,.10,.15,.20,.25,.30,.35,.40,.45,.50])
    ax.set_xlabel(r"Proportion in the smaller community $a$")
    ax.set_ylabel(r"Error exponent per unit of $np$")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(pad=.4)
    out=Path(__file__).resolve().parents[1]/"figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out/"exponent_gap.pdf",bbox_inches="tight",pad_inches=.05,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
