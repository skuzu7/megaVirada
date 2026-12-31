"""Gera os gráficos do README em docs/img/ (versões clara e escura) a partir de
data/megasena.json e resultados/resultado.json."""
import json, math, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(ROOT, "docs", "img")
os.makedirs(IMG, exist_ok=True)

rows = json.load(open(os.path.join(ROOT, "data", "megasena.json"), encoding="utf-8"))
res = json.load(open(os.path.join(ROOT, "resultados", "resultado.json"), encoding="utf-8"))
rows = [r for r in rows if r["concurso"] <= res["base"]["concursos"]]  # mesma base dos resultados
T = len(rows)
count = np.bincount([n for r in rows for n in r["dezenas"]], minlength=61)[1:]

P_HYP = np.array([math.comb(6, k) * math.comb(54, 6 - k) / math.comb(60, 6) for k in range(7)])
VAR_HYP = float(sum(k * k * p for k, p in enumerate(P_HYP)) - 0.36)

# backtest: acertos totais do ensemble por ano (n = concursos do ano)
years = sorted(res["backtest"], key=int)
media = [res["backtest"][y]["ENSEMBLE"]["media"] for y in years]


def year_of(r):
    d, m, y = (int(x) for x in r["data"].split("/"))
    return y - 1 if (d, m) == (1, 1) and r.get("especial") == 2 else y


n_year = [sum(year_of(r) == int(y) for r in rows) for y in years]
NBT = sum(n_year)
HITS = round(sum(m * n for m, n in zip(media, n_year)))

# distribuição exata da soma de acertos de um apostador aleatório em NBT concursos
pmf = np.array([1.0])
for _ in range(NBT):
    pmf = np.convolve(pmf, P_HYP)
P_GE = float(pmf[HITS:].sum())

THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", band="#efefef",
                  blue="#257de0", orange="#f47230", red="#ec4647", mid="#efefef"),
    "dark": dict(bg="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030", band="#21262d",
                 blue="#338ced", orange="#e76624", red="#eb6263", mid="#383838"),
}


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def mil(n):
    return f"{int(n):,}".replace(",", ".")


def new(theme, size, title, subtitle):
    c = THEMES[theme]
    plt.rcParams.update({"font.family": "Segoe UI", "text.color": c["ink"], "axes.labelcolor": c["ink2"],
                         "xtick.color": c["ink2"], "ytick.color": c["ink2"], "font.size": 12})
    fig = plt.figure(figsize=size, facecolor=c["bg"])
    fig.text(0.035, 0.955, title, fontsize=19, fontweight="bold", va="top")
    fig.text(0.035, 0.955 - 0.46 / size[1], subtitle, fontsize=12, color=c["ink2"], va="top")
    return fig, c


def clean(ax, c):
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def save(fig, name, theme):
    fig.savefig(os.path.join(IMG, f"{name}-{theme}.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def volante(theme):
    fig, c = new(theme, (10, 6.6), f"O volante de {mil(T)} sorteios",
                 f"Quantas vezes cada dezena saiu. Esperado: {br(T * 0.1, 0)} cada. Vermelho saiu mais, azul saiu menos.")
    ax = fig.add_axes([0.035, 0.04, 0.93, 0.78])
    clean(ax, c)
    cmap = LinearSegmentedColormap.from_list("d", [c["blue"], c["mid"], c["red"]])
    e = T * 0.1
    lim = float(np.abs(count - e).max())
    norm = TwoSlopeNorm(e, e - lim, e + lim)
    for i in range(60):
        col, row = i % 10, i // 10
        v = count[i]
        ax.add_patch(FancyBboxPatch((col + 0.05, 5 - row + 0.05), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=cmap(norm(v)), ec="none"))
        ink = "#ffffff" if abs(v - e) > 0.55 * lim else c["ink"]
        ax.text(col + 0.5, 5 - row + 0.62, f"{i + 1:02d}", ha="center", va="center", fontsize=17, fontweight="bold", color=ink)
        ax.text(col + 0.5, 5 - row + 0.27, f"{v}×", ha="center", va="center", fontsize=10, color=ink)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "volante", theme)


def apostadores(theme):
    fig, c = new(theme, (10, 5.2), f"{br(P_GE * 100, 0)} em cada 100 apostadores aleatórios empatam ou ganham do modelo",
                 f"Acertos por jogo em {NBT} sorteios de teste: distribuição exata de quem aposta ao acaso.")
    ax = fig.add_axes([0.035, 0.17, 0.93, 0.64])
    clean(ax, c)
    mean, sd = 0.6 * NBT, math.sqrt(VAR_HYP * NBT)
    k = np.arange(int(mean - 3.6 * sd), int(mean + 3.6 * sd) + 1)
    ax.bar(k / NBT, pmf[k], width=0.8 / NBT, color=np.where(k >= HITS, c["orange"], c["blue"]))
    top = pmf[k].max()
    ax.axvline(HITS / NBT, color=c["orange"], lw=2)
    ax.text(HITS / NBT + 0.002, top * 0.95, f"Modelo de ML: {br(HITS / NBT, 3)}", fontsize=13, fontweight="bold")
    ax.text(HITS / NBT + 0.002, top * 0.84, f"em laranja: quem iguala ou supera ({br(P_GE * 100, 1)}%)", fontsize=10.5,
            color=c["ink2"])
    ax.text(0.6 - 0.043, top * 0.84, "média do acaso: 0,600", fontsize=11, color=c["ink2"], ha="center")
    ax.set_ylim(0, top * 1.08)
    ax.set_yticks([])
    ticks = [0.54, 0.57, 0.60, 0.63, 0.66]
    ax.set_xticks(ticks, [br(t) for t in ticks])
    ax.set_xlabel("Média de dezenas acertadas por jogo")
    save(fig, "apostadores", theme)


def backtest(theme):
    fig, c = new(theme, (10, 4.8), "Um ano bom, quatro normais",
                 "Acertos por jogo do modelo em cada ano de teste. Faixa cinza: 95% do que o puro acaso produz.")
    ax = fig.add_axes([0.075, 0.12, 0.89, 0.68])
    clean(ax, c)
    for i, (m, n) in enumerate(zip(media, n_year)):
        half = 1.96 * math.sqrt(VAR_HYP / n)
        ax.fill_between([i - 0.32, i + 0.32], 0.6 - half, 0.6 + half, color=c["band"], lw=0)
        ax.scatter(i, m, s=110, color=c["blue"], zorder=3, edgecolor=c["bg"], linewidth=2)
        ax.annotate(br(m, 3), (i, m), xytext=(0, 9 if m >= 0.6 else -20), textcoords="offset points", ha="center", fontsize=12)
    ax.axhline(0.6, color=c["ink2"], lw=1)
    ax.text(len(years) - 0.55, 0.6, "acaso\n0,600", fontsize=10, color=c["ink2"], va="center")
    ax.set_xticks(range(len(years)), [f"{y}" for y in years])
    ax.set_xlim(-0.5, len(years) - 0.25)
    ax.set_ylim(0.44, 0.84)
    ax.yaxis.grid(True, color=c["grid"], lw=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: br(v)))
    save(fig, "backtest", theme)


def capa():
    """1280x640: topo do README e imagem de compartilhamento (social preview)."""
    bg, ink, ink2 = "#0b1a33", "#ffffff", "#a9bcd9"
    plt.rcParams.update({"font.family": "Segoe UI", "text.color": ink})
    fig = plt.figure(figsize=(12.8, 6.4), facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")
    ax.text(80, 540, "Tentei prever a Mega da Virada", fontsize=44, fontweight="bold")
    ax.text(80, 470, "com Machine Learning.", fontsize=44, fontweight="bold")
    ax.text(80, 405, f"{mil(T)} sorteios  ·  6 modelos  ·  593.775 jogos avaliados", fontsize=20, color=ink2)
    for i, n in enumerate(res["jogos10"][0]["dezenas"]):
        x = 130 + i * 118
        ax.add_patch(Circle((x, 275), 50, fc="#257de0", ec="none"))
        ax.text(x, 275, f"{n:02d}", ha="center", va="center", fontsize=30, fontweight="bold")
    ax.text(80, 130, "Spoiler: não dá. E os gráficos mostram por quê.", fontsize=28, fontweight="bold", color="#ff9a5c")
    ax.text(80, 72, f"Modelo: {br(HITS / NBT, 3)} acerto por jogo  ·  Acaso: 0,600  ·  diferença não significativa",
            fontsize=18, color=ink2)
    ax.set_aspect("equal")
    fig.savefig(os.path.join(IMG, "capa.png"), dpi=100, facecolor=bg)
    plt.close(fig)


capa()
for theme in THEMES:
    volante(theme)
    apostadores(theme)
    backtest(theme)
print(f"T={T} testes={NBT} acertos={HITS} P(acaso>=modelo)={P_GE:.4f} ->", IMG)
