"""Gera resultados/Relatorio_Mega_da_Virada_2026.pdf a partir de data/megasena.json,
resultados/resultado.json e resultados/relatorio.txt (rode analise.py antes)."""
import itertools, json, math, os, re
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "resultados")
FIG = os.path.join(RES, "figuras")
os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(RES, "Relatorio_Mega_da_Virada_2026.pdf")

# ------------------------------------------------------------------ paleta (validada: slots 1-3, modo claro)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAVY, BLUE_LIGHT, BLUE_WASH = "#0e3d7e", "#cce3fd", "#eef4fc"
WARN_WASH, WARN_EDGE = "#fff4e5", "#f2a600"
ZEBRA = "#f6f8fb"

# ------------------------------------------------------------------ fontes
FD = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("Seg", FD + "segoeui.ttf"))
pdfmetrics.registerFont(TTFont("Seg-B", FD + "segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("Seg-I", FD + "segoeuii.ttf"))
pdfmetrics.registerFont(TTFont("Seg-SB", FD + "seguisb.ttf"))
pdfmetrics.registerFont(TTFont("Seg-L", FD + "segoeuil.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Seg", normal="Seg", bold="Seg-B", italic="Seg-I", boldItalic="Seg-B")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
                     "legend.fontsize": 8, "savefig.dpi": 220})


def br(x, d=2, plus=False):
    s = f"{x:+.{d}f}" if plus else f"{x:.{d}f}"
    return s.replace(".", ",")


def mil(n):
    return f"{int(n):,}".replace(",", ".")


# ------------------------------------------------------------------ dados
rows = json.load(open(os.path.join(ROOT, "data", "megasena.json"), encoding="utf-8"))
rows.sort(key=lambda r: r["concurso"])
res = json.load(open(os.path.join(RES, "resultado.json"), encoding="utf-8"))
rel = open(os.path.join(RES, "relatorio.txt"), encoding="utf-8").read()
T = len(rows)
dates = [date(*(int(x) for x in reversed(r["data"].split("/")))) for r in rows]
is_vir = np.array([(d.month == 12 and d.day == 31 and d.year >= 2009) or (d.month == 1 and d.day == 1 and r.get("especial") == 2)
                   for d, r in zip(dates, rows)])
years = np.array([d.year - 1 if (v and d.month == 1) else d.year for d, v in zip(dates, is_vir)])
X = np.zeros((T, 60), int)
for t, r in enumerate(rows):
    X[t, np.array(r["dezenas"]) - 1] = 1
NUM = np.arange(1, 61)
vir_idx = np.where(is_vir)[0]
P_HYP = np.array([math.comb(6, k) * math.comb(54, 6 - k) / math.comb(60, 6) for k in range(7)])
VAR_HYP = float(sum(k * k * p for k, p in enumerate(P_HYP)) - 0.36)
TOTAL6 = math.comb(60, 6)
top8 = res["top8"]
hoje = date.today().strftime("%d/%m/%Y")

cnt = X.sum(0)
exp_all = T * 0.1
chi_all = float(((cnt - exp_all) ** 2 / exp_all).sum()); p_all = float(stats.chi2.sf(chi_all, 59))
eras = []
for a, b in ((0, 1000), (1000, 2000), (2000, T)):
    c = X[a:b].sum(0); e = (b - a) * 0.1; ch = float(((c - e) ** 2 / e).sum())
    eras.append(dict(a=a, b=b, d0=rows[a]["data"], d1=rows[b - 1]["data"], chi=ch, p=float(stats.chi2.sf(ch, 59)),
                     top=[int(x) for x in np.argsort(-c, kind="stable")[:5] + 1]))
rho500, prho500 = stats.spearmanr(X[T - 1000:T - 500].mean(0), X[T - 500:].mean(0))
last = np.array([np.where(X[:, i])[0].max() for i in range(60)])
atraso = T - 1 - last
gap_mean = np.array([np.diff(np.where(X[:, i])[0]).mean() for i in range(60)])
vc = X[vir_idx].sum(0)
C = X.T @ X
E_pair = T * 30 / (60 * 59)
iu = np.triu_indices(60, 1)
Cv = X[vir_idx].T @ X[vir_idx]
trio = {}
for r in rows:
    for tr in itertools.combinations(r["dezenas"], 3):
        trio[tr] = trio.get(tr, 0) + 1
E_trio = T * 20 / math.comb(60, 3)
sums = np.array([sum(r["dezenas"]) for r in rows])
evens = np.array([sum(n % 2 == 0 for n in r["dezenas"]) for r in rows])
lows = np.array([sum(n <= 30 for n in r["dezenas"]) for r in rows])
consec = np.mean([any(b - a == 1 for a, b in zip(r["dezenas"], r["dezenas"][1:])) for r in rows])
p_consec = 1 - math.comb(55, 6) / TOTAL6
repeat = (X[1:] & X[:-1]).sum(1).mean()
P_par = np.array([math.comb(30, k) * math.comb(30, 6 - k) / TOTAL6 for k in range(7)])
# distribuicao exata da soma
dp = [[0] * 400 for _ in range(7)]
dp[0][0] = 1
for n in range(1, 61):
    for k in range(6, 0, -1):
        for s in range(399, n - 1, -1):
            dp[k][s] += dp[k - 1][s - n]
sum_dist = np.array(dp[6][:400], dtype=float) / TOTAL6

# backtest
FOLDS = sorted(int(y) for y in res["backtest"])
Nfold = {Y: int((years == Y).sum()) for Y in FOLDS}
COMP = ["FREQ+ATRASO", "CO-OCORR", "RANDOM_FOREST", "GBM_VIRADA", "FREQ_VIRADA", "FREQ_LONGA", "ENSEMBLE"]


def agg(name):
    N = sum(Nfold.values())
    h = sum(res["backtest"][str(Y)][name]["media"] * Nfold[Y] for Y in FOLDS)
    z = (h - 0.6 * N) / math.sqrt(VAR_HYP * N)
    return dict(media=h / N, z=z, p=2 * stats.norm.sf(abs(z)), N=N,
                n3=int(sum(res["backtest"][str(Y)][name]["n3"] for Y in FOLDS)),
                n4=int(sum(res["backtest"][str(Y)][name]["n4"] for Y in FOLDS)),
                n5=int(sum(res["backtest"][str(Y)][name]["n5"] for Y in FOLDS)),
                auc=float(np.mean([res["backtest"][str(Y)][name]["auc"] for Y in FOLDS])))


AGG = {c: agg(c) for c in COMP}
ENS = AGG["ENSEMBLE"]
NBT = ENS["N"]

# parse do relatorio (itens que nao estao no json)
w_fold = {}
for m in re.finditer(r"Teste (\d{4}).*?\n\s+pesos ensemble \(otimizados em (\d{4}-\d{4}), AUC val=([\d.]+)\): (.*)", rel):
    w_fold[int(m.group(1))] = (m.group(2), float(m.group(3)), dict((k, float(v)) for k, v in re.findall(r"([A-Z_+\-]+)=([\d.]+)", m.group(4))))
dist_line = re.search(r"Distribuicao de acertos: (.*)", rel).group(1)
hit_obs = {int(k): int(v) for k, v, _ in re.findall(r"(\d):(\d+) \(esp ([\d.]+)\)", dist_line)}
posthoc = []
for m in re.finditer(r"W=\s*(\S+): media=([\d.]+) z=([+\-][\d.]+) 3ac=(\d+) 4ac=(\d+) \| por ano 2022\.\.2026 = \[(.*?)\]", rel):
    posthoc.append((m.group(1), float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)), [float(x) for x in m.group(6).split(",")]))
simmax = re.search(r"puro acaso \(200 simulacoes\): media=([\d.]+), p95=(\d+); observado=(\d+)", rel).groups()
rank_full = []
sec3 = rel.split("3. MODELO FINAL")[1].split("4. JOGOS")[0]
for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([+\-][\d.]+)\s+([\d.]+)%\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(.*)$", sec3, re.M):
    rank_full.append(dict(pos=int(m.group(1)), dez=int(m.group(2)), score=float(m.group(3)), z=float(m.group(4)),
                          prob=float(m.group(5)), f100=int(m.group(6)), f500=int(m.group(7)), atraso=int(m.group(8)),
                          vir=int(m.group(9)), comp=[float(x) for x in m.group(10).split()]))
rf_imp = re.search(r"RF - importancia das features: (.*)", rel).group(1)
probmax = max(r["prob"] for r in res["ranking30"])
j01 = res["jogos10"][0]
ratio_j01 = float(np.prod([next((r["prob"] for r in rank_full if r["dez"] == n), 10.0) / 10.0 for n in j01["dezenas"]]))
fl = AGG["FREQ_LONGA"]

# ------------------------------------------------------------------ figuras


from matplotlib.ticker import FuncFormatter
COMMA = FuncFormatter(lambda v, _: (f"{v:g}").replace(".", ",").replace("-", "−"))


def style_ax(ax, ygrid=True):
    ax.yaxis.set_major_formatter(COMMA)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def fig_freq(path, Xs, titulo, rotulo):
    c = Xs.sum(0); n = len(Xs); e = n * 0.1; sd = math.sqrt(n * 0.1 * 0.9)
    dev = c - e
    fig, ax = plt.subplots(figsize=(6.9, 2.7))
    cols = [ORANGE if k in top8 else BLUE for k in NUM]
    ax.axhspan(-2 * sd, 2 * sd, color="#efefef", zorder=0, lw=0)
    ax.bar(NUM, dev, width=0.72, color=cols, zorder=2)
    ax.axhline(0, color=AXIS, lw=0.9, zorder=3)
    ax.set_xlim(0.3, 60.7)
    ax.set_xticks(range(1, 61))
    ax.set_xticklabels([f"{k:02d}" for k in range(1, 61)], fontsize=6.3, rotation=90)
    style_ax(ax)
    ax.set_ylim(dev.min() - 0.9 * sd, dev.max() + 0.9 * sd)
    ax.set_title(titulo)
    ax.set_ylabel(rotulo)
    for k in (int(NUM[c.argmax()]), int(NUM[c.argmin()])):
        v = dev[k - 1]
        ax.annotate(f"{k:02d}: {c[k-1]}×", (k, v), xytext=(0, 3 if v > 0 else -10), textcoords="offset points", ha="center",
                    fontsize=7, color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Demais dezenas"), Patch(color=ORANGE, label="8 dezenas-chave do modelo"),
                       Patch(color="#efefef", label=f"Faixa normal do acaso (±2 desvios = ±{br(2*sd,0)})")], ncol=3,
              loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_soma(path):
    fig, ax = plt.subplots(figsize=(6.9, 2.3))
    bins = np.arange(20, 351, 10)
    h, _ = np.histogram(sums, bins=bins)
    ax.bar(bins[:-1] + 5, h / T * 100, width=8.6, color=BLUE, zorder=2, label="Observado (3.094 concursos)")
    teo = [sum_dist[b:b + 10].sum() * 100 for b in bins[:-1]]
    ax.plot(bins[:-1] + 5, teo, color=ORANGE, lw=2, zorder=3, label="Teórico exato (sorteio uniforme)")
    style_ax(ax)
    ax.set_title("Distribuição da soma das 6 dezenas")
    ax.set_ylabel("% dos concursos")
    ax.set_xlabel("Soma (faixas de 10)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_backtest(path):
    fig, ax = plt.subplots(figsize=(6.9, 2.6))
    xs = np.arange(len(FOLDS))
    for i, Y in enumerate(FOLDS):
        half = 1.96 * math.sqrt(VAR_HYP / Nfold[Y])
        ax.fill_between([i - 0.38, i + 0.38], 0.6 - half, 0.6 + half, color="#efefef", lw=0, zorder=0)
    ax.axhline(0.6, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for name, col, dx in (("ENSEMBLE", BLUE, -0.12), ("FREQ_LONGA", ORANGE, 0.12)):
        ys = [res["backtest"][str(Y)][name]["media"] for Y in FOLDS]
        ax.scatter(xs + dx, ys, s=46, color=col, zorder=3, edgecolor="white", linewidth=1.5,
                   label="Ensemble" if name == "ENSEMBLE" else "Freq. janela longa (melhor componente)")
        for x, y in zip(xs + dx, ys):
            ax.annotate(br(y, 3), (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{Y}\n(n={Nfold[Y]})" for Y in FOLDS], fontsize=8)
    ax.set_ylim(0.38, 0.86)
    style_ax(ax)
    ax.set_title("Backtest: média de acertos por jogo (top-6) em cada ano de teste")
    ax.set_ylabel("Acertos por jogo")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([0], [0], color=INK2, ls=(0, (4, 3))), Patch(color="#efefef")]
    l += ["Acaso (0,600)", "Intervalo de 95% do acaso"]
    ax.legend(h, l, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_hits(path):
    ks = [0, 1, 2, 3, 4]
    obs = [hit_obs.get(k, 0) for k in ks]
    esp = [NBT * P_HYP[k] for k in ks]
    fig, ax = plt.subplots(figsize=(6.9, 2.2))
    x = np.arange(len(ks))
    b1 = ax.bar(x - 0.2, obs, width=0.38, color=BLUE, label="Observado (ensemble)", zorder=2)
    b2 = ax.bar(x + 0.2, esp, width=0.38, color=ORANGE, label="Esperado pelo acaso (hipergeométrica)", zorder=2)
    for bars, vals, fmt in ((b1, obs, lambda v: str(v)), (b2, esp, lambda v: br(v, 1))):
        for b, v in zip(bars, vals):
            ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{k} acerto" + ("s" if k != 1 else "") for k in ks])
    style_ax(ax)
    ax.set_title(f"Distribuição de acertos em {NBT} concursos de teste (2022–2026)")
    ax.set_ylabel("Concursos")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_prob(path):
    rk = rank_full[:30]
    fig, ax = plt.subplots(figsize=(6.9, 4.8))
    y = np.arange(len(rk))[::-1]
    ax.axvline(10.0, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    cols = [ORANGE if r["dez"] in top8 else BLUE for r in rk]
    ax.hlines(y, 10.0, [r["prob"] for r in rk], color=GRID, lw=1.2, zorder=1)
    ax.scatter([r["prob"] for r in rk], y, s=34, color=cols, zorder=3, edgecolor="white", linewidth=1.2)
    for yy, r in zip(y, rk):
        ax.annotate(f"{br(r['prob'],2)}%", (r["prob"], yy), xytext=(5 if r["prob"] >= 10 else -5, -3),
                    textcoords="offset points", ha="left" if r["prob"] >= 10 else "right", fontsize=6.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['pos']:>2}º  {r['dez']:02d}" for r in rk], fontsize=7)
    ax.set_xlim(9.55, 11.15)
    ax.xaxis.set_major_formatter(COMMA)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Probabilidade estimada pelo modelo de a dezena sair (%)")
    ax.set_title("Top-30: probabilidade do modelo vs. acaso (10% para qualquer dezena)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE, markersize=7, label="8 dezenas-chave"),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=7, label="Demais do top-30"),
                       Line2D([0], [0], color=INK2, ls=(0, (4, 3)), label="Acaso (10%)")], loc="lower right", fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


fig_freq(os.path.join(FIG, "freq_total.png"), X, f"Desvio vs. esperado: histórico completo ({mil(T)} concursos, esperado {br(T*0.1,1)} por dezena)", "Sorteios − esperado")
fig_freq(os.path.join(FIG, "freq_2018.png"), X[2000:], f"Desvio vs. esperado: #2001–#{T}, 2018–2026 (esperado {br((T-2000)*0.1,1)} por dezena)", "Sorteios − esperado")
fig_soma(os.path.join(FIG, "soma.png"))
fig_backtest(os.path.join(FIG, "backtest.png"))
fig_hits(os.path.join(FIG, "acertos.png"))
fig_prob(os.path.join(FIG, "prob.png"))

# ------------------------------------------------------------------ estilos pdf
ST = {
    "title": ParagraphStyle("title", fontName="Seg-B", fontSize=30, leading=36, textColor=NAVY),
    "subtitle": ParagraphStyle("subtitle", fontName="Seg-L", fontSize=13.5, leading=18, textColor=INK),
    "meta": ParagraphStyle("meta", fontName="Seg", fontSize=9, leading=13, textColor=INK2),
    "h1": ParagraphStyle("h1", fontName="Seg-B", fontSize=16, leading=21, textColor=NAVY, spaceBefore=4, spaceAfter=8, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Seg-SB", fontSize=11.5, leading=15, textColor=INK, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Seg", fontSize=9.5, leading=14, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="Seg", fontSize=9.5, leading=14, textColor=INK, leftIndent=12, bulletIndent=2,
                             spaceAfter=3),
    "small": ParagraphStyle("small", fontName="Seg", fontSize=7.8, leading=10.5, textColor=INK2, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Seg", fontSize=8, leading=10.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Seg-B", fontSize=8, leading=10.5, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Seg-SB", fontSize=8, leading=10.5, textColor=colors.white),
    "cellhs": ParagraphStyle("cellhs", fontName="Seg-SB", fontSize=6.8, leading=8.5, textColor=colors.white),
    "box": ParagraphStyle("box", fontName="Seg", fontSize=9.5, leading=14, textColor=INK),
    "boxh": ParagraphStyle("boxh", fontName="Seg-B", fontSize=10.5, leading=14, textColor=NAVY, spaceAfter=3),
    "tileV": ParagraphStyle("tileV", fontName="Seg-B", fontSize=17, leading=20, textColor=NAVY),
    "tileL": ParagraphStyle("tileL", fontName="Seg", fontSize=7.8, leading=10, textColor=INK2),
}
W = A4[0] - 3.6 * cm


def P(t, s="body"):
    return Paragraph(t, ST[s])


def bullets(items, s="bullet"):
    return [Paragraph(t, ST[s], bulletText="•") for t in items]


def table(data, widths, header=True, zebra=True, align_right_from=None, bold_first_col=False, font=8, hstyle="cellh"):
    cells = []
    for i, row in enumerate(data):
        r = []
        for j, v in enumerate(row):
            if isinstance(v, Flowable):
                r.append(v)
            else:
                stl = hstyle if (header and i == 0) else ("cellb" if (bold_first_col and j == 0) else "cell")
                r.append(Paragraph(str(v), ST[stl]))
        cells.append(r)
    t = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID))]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY))]
    if zebra:
        for i in range(1 if header else 0, len(data)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor(ZEBRA)))
    t.setStyle(TableStyle(cmds))
    return t


def box(flows, kind="info"):
    bg, edge = (BLUE_WASH, BLUE) if kind == "info" else (WARN_WASH, WARN_EDGE)
    t = Table([[flows]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(edge)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def img(path, width=W):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(path, width=width, height=width * h / w)


class Balls(Flowable):
    def __init__(self, nums, d=26, gap=7, color=BLUE, label=None):
        super().__init__()
        self.nums, self.d, self.gap, self.color, self.label = nums, d, gap, color, label
        self.lw = 0 if not label else 3.4 * cm
        self.width = self.lw + len(nums) * (d + gap)
        self.height = d + 2

    def draw(self):
        c = self.canv
        if self.label:
            c.setFont("Seg-SB", 9); c.setFillColor(colors.HexColor(INK2))
            c.drawString(0, self.d / 2 - 3, self.label)
        for i, n in enumerate(self.nums):
            x = self.lw + i * (self.d + self.gap) + self.d / 2
            c.setFillColor(colors.HexColor(self.color)); c.setStrokeColor(colors.white)
            c.circle(x, self.d / 2 + 1, self.d / 2, fill=1, stroke=0)
            c.setFillColor(colors.white); c.setFont("Seg-B", self.d * 0.48)
            c.drawCentredString(x, self.d / 2 + 1 - self.d * 0.17, f"{n:02d}")


def tiles(items):
    cells = [[[P(v, "tileV"), Spacer(1, 2), P(l, "tileL")] for v, l in items]]
    t = Table(cells, colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9f9f9")),
                           ("LINEAFTER", (0, 0), (-2, -1), 2, colors.white),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def footer(canv, doc):
    canv.saveState()
    canv.setFont("Seg", 7.5); canv.setFillColor(colors.HexColor(INK2))
    canv.drawString(1.8 * cm, 1.1 * cm, f"Mega da Virada 2026 · análise estatística do histórico da Mega-Sena · gerado em {hoje}")
    canv.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"página {doc.page}")
    canv.setStrokeColor(colors.HexColor(GRID)); canv.setLineWidth(0.5)
    canv.line(1.8 * cm, 1.45 * cm, A4[0] - 1.8 * cm, 1.45 * cm)
    canv.restoreState()


def cover(canv, doc):
    canv.saveState()
    canv.setFillColor(colors.HexColor(NAVY)); canv.rect(0, A4[1] - 0.9 * cm, A4[0], 0.9 * cm, fill=1, stroke=0)
    canv.setFillColor(colors.HexColor(BLUE)); canv.rect(0, A4[1] - 1.05 * cm, A4[0], 0.15 * cm, fill=1, stroke=0)
    canv.restoreState()
    footer(canv, doc)


# ------------------------------------------------------------------ conteudo
S = []
d0, d1 = rows[0]["data"], rows[-1]["data"]
e3 = eras[2]

# ---------- capa
S += [Spacer(1, 1.2 * cm), P("MEGA-SENA · RELATÓRIO TÉCNICO", "meta"), Spacer(1, 4), P("Mega da Virada 2026", "title"),
      Spacer(1, 6),
      P("Análise estatística do histórico completo, backtest temporal, ensemble de modelos e geração de jogos para o sorteio de 31/12/2026", "subtitle"),
      Spacer(1, 8),
      P(f"Base: {mil(T)} concursos ({d0} a {d1}, #1 a #{rows[-1]['concurso']}) · {len(vir_idx)} Megas da Virada (2009–2025) · "
        f"fonte: API pública de resultados da Caixa · gerado em {hoje}", "meta"),
      Spacer(1, 16),
      tiles([(mil(T), "concursos analisados, sem lacunas"),
             (str(NBT), "concursos de teste fora da amostra (2022–2026)"),
             (br(ENS["media"], 3), "acertos por jogo do ensemble (acaso: 0,600)"),
             (f"p = {br(ENS['p'],2)}", "diferença vs. acaso não significativa")]),
      Spacer(1, 16),
      box([P("Veredito", "boxh"),
           P(f"O modelo <b>não supera o acaso de forma estatisticamente comprovada</b>. Em {NBT} concursos de teste, o ensemble acertou "
             f"{br(ENS['media'],3)} dezena por jogo, contra 0,600 esperado num jogo aleatório (z = {br(ENS['z'],2,True)}; p = {br(ENS['p'],2)}). "
             f"O único resíduo consistente nos dados é um leve desvio de frequência no período 2018–2026 "
             f"(χ<super>2</super> p = {br(e3['p'],3)}), que entrou no modelo, mas cujo efeito, se for real, é pequeno. "
             f"Os jogos abaixo são os de maior score segundo o ensemble, como solicitado.", "box")]),
      Spacer(1, 18),
      P("8 dezenas-chave do modelo", "h2"), Spacer(1, 2), Balls(top8, d=30, gap=9, color=ORANGE),
      Spacer(1, 14),
      P("Jogo de maior score (J01)", "h2"), Spacer(1, 2), Balls(j01["dezenas"], d=30, gap=9, color=NAVY),
      Spacer(1, 18),
      box([P(f"Cada jogo de 6 dezenas tem <b>1 chance em {mil(TOTAL6)}</b> de acertar a sena. Mesmo tomando o modelo como verdade, "
             f"o J01 teria ≈{br(ratio_j01,2)}× essa chance (≈1 em {mil(round(TOTAL6/ratio_j01, -6))}), e o backtest não confirma "
             f"nem essa vantagem. Aposte apenas o que pode perder.", "box")], kind="warn"),
      PageBreak()]

# ---------- 1. sumario executivo
S += [P("1. Sumário executivo", "h1"),
      P("Principais conclusões", "h2")]
S += bullets([
    f"<b>Os sorteios se comportam como aleatórios em quase todas as dimensões testadas.</b> Soma (média {br(sums.mean(),1)} vs. "
    f"{br(183.0,1)} teórica), paridade, faixas 1–30/31–60, sequências ({br(consec*100,1)}% vs. {br(p_consec*100,1)}%), repetição "
    f"do concurso anterior ({br(repeat,3)} vs. 0,600), pares e trios estão dentro do esperado.",
    f"<b>Única anomalia: frequência por dezena desde 2018.</b> Os concursos #2001–#{T} rejeitam uniformidade (χ<super>2</super> = "
    f"{br(e3['chi'],1)}; p = {br(e3['p'],3)}), e as frequências de um bloco de 500 concursos correlacionam com as do bloco seguinte "
    f"(Spearman {br(rho500,2,True)}; p = {br(prho500,3)}). Os períodos 1996–2008 e 2008–2017 são uniformes.",
    f"<b>Backtest temporal (2022–2026) sem vantagem significativa.</b> Ensemble: {br(ENS['media'],3)} acertos/jogo (acaso 0,600; "
    f"p = {br(ENS['p'],2)}); {ENS['n3']} jogos com 3 acertos (esperado {br(NBT*P_HYP[3],1)}); nenhuma quadra ou quina.",
    f"<b>Melhor componente: frequência em janela longa</b> ({br(fl['media'],3)} acertos/jogo; z = {br(fl['z'],2,True)}; "
    f"{fl['n3']} ternos contra {br(NBT*P_HYP[3],1)} esperados). É sugestivo, mas surgiu de uma checagem pós-hoc com 11 janelas, "
    f"o que enfraquece a evidência.",
    "<b>Modelos complexos não ajudaram.</b> Random Forest ficou abaixo do acaso e o GBM com peso nas Viradas ficou no nível do acaso. "
    "Os pesos ótimos do ensemble mudavam bruscamente de um ano para outro, sinal típico de ajuste a ruído.",
    f"<b>A Virada não tem padrão próprio detectável.</b> São só {len(vir_idx)} sorteios (χ<super>2</super> p = "
    f"{br(float(stats.chi2.sf(((vc-len(vir_idx)*0.1)**2/(len(vir_idx)*0.1)).sum(),59)),2)}). Nas 4 Viradas testadas, o top-6 do "
    f"modelo acertou {sum(v['acertos'] for v in res['viradas_testadas'])} de 24 dezenas (esperado 2,4).",
    f"<b>Magnitude do efeito:</b> a dezena mais forte (10) tem probabilidade estimada de {br(probmax,2)}%, contra 10% no acaso. "
    f"A diferença entre o melhor e o pior jogo possível é pequena.",
    "<b>O que é controlável é a divisão do prêmio, não a chance de acertar.</b> Viradas com muitas dezenas até 31 tiveram mais "
    "ganhadores. Na de 2018 (todas as dezenas ≤ 33), 52 apostas dividiram o prêmio (ver seção 2.2).",
])
S += [P("Entregáveis", "h2")]
S += bullets([
    "Ranking das 30 dezenas com maior score (seção 5.1) e gráfico de probabilidade estimada (seção 5.2).",
    "10 jogos de maior score com restrições mínimas e 5 jogos extremos sem filtro (seção 6).",
    "8 dezenas-chave: <b>" + " · ".join(f"{n:02d}" for n in top8) + "</b>.",
    "Scripts reprodutíveis para atualizar tudo após os últimos concursos de dezembro (apêndice A).",
])
S += [Spacer(1, 6), box([P("Como ler os números deste relatório", "boxh"),
                         P("<b>Acertos por jogo:</b> quantas das 6 dezenas escolhidas pelo modelo saíram no concurso. Ao acaso, a média é 0,600. "
                           "<b>z</b> mede quantos desvios-padrão o resultado está acima (+) ou abaixo (−) do acaso; |z| &lt; 2 é compatível com sorte. "
                           "<b>p</b> é a probabilidade de um resultado tão extremo surgir por puro acaso; p &gt; 0,05 significa “sem evidência”. "
                           "<b>AUC</b> de 0,5 indica um ranking sem poder preditivo.", "box")]),
      PageBreak()]

# ---------- 2. dados e metodologia
S += [P("2. Dados e metodologia", "h1"), P("2.1 Fonte e tratamento", "h2"),
      P(f"Todos os {mil(T)} concursos foram baixados individualmente da API pública de resultados da Caixa "
        f"(servicebus2.caixa.gov.br/portaldeloterias/api/megasena). A base não tem lacunas: do #1 ({d0}) ao #{rows[-1]['concurso']} ({d1}). "
        "As Megas da Virada foram identificadas pela data 31/12 a partir de 2009. A Virada 2025 (#2955) foi apurada em 01/01/2026 "
        "porque o sorteio passou da meia-noite; ela foi atribuída ao ano de 2025 e entra no teste “até 2024 → 2025”."),
      P("2.2 Histórico das Megas da Virada", "h2")]
vt = [["Ano", "Concurso", "Dezenas sorteadas", "Soma", "Dezenas ≤ 31", "Ganhadores (6)"]]
for t in vir_idx:
    dz = rows[t]["dezenas"]
    vt.append([str(years[t]), f"#{rows[t]['concurso']}", " ".join(f"{n:02d}" for n in dz), str(sum(dz)),
               str(sum(n <= 31 for n in dz)), f"<b>{rows[t]['ganhadores6']}</b>" if rows[t]['ganhadores6'] >= 10 else str(rows[t]['ganhadores6'])])
S += [table(vt, [1.4 * cm, 1.9 * cm, 5.2 * cm, 1.6 * cm, 2.6 * cm, 2.9 * cm]),
      P("O número de ganhadores depende também do volume de apostas, que cresce ano a ano. Ainda assim, os dois sorteios com mais "
        "ganhadores (2018 e 2017) tinham 5 e 4 dezenas até 31, faixa muito usada por quem joga datas.", "small"),
      P("2.3 Pipeline de análise", "h2")]
S += bullets([
    "<b>Features sem vazamento:</b> para cada concurso <i>t</i> e cada dezena, todas as variáveis usam <u>apenas</u> concursos anteriores a <i>t</i>.",
    "<b>Backtest temporal:</b> 5 rodadas (treino até 2021 → teste 2022; … ; treino até 2025 → teste 2026). Em cada rodada, os pesos do "
    "ensemble são otimizados numa validação interna dos 2 anos anteriores ao teste, sem tocar no ano de teste.",
    "<b>Métrica principal:</b> acertos das 6 dezenas de maior score em cada concurso, comparados com a distribuição hipergeométrica "
    "(6 de 60) e com 20.000 apostadores aleatórios simulados nos mesmos concursos.",
    "<b>Modelo final:</b> treinado com todo o histórico. Os pesos finais são a média dos 6 vetores de pesos validados, o que estabiliza "
    "uma escolha que, ano a ano, oscila muito.",
    "<b>Jogos:</b> enumeração exaustiva das 593.775 combinações de 6 entre as 30 dezenas de maior score. "
    "Score do jogo = soma dos scores (z) das dezenas + média do z de co-ocorrência dos 15 pares.",
])
feat_t = [["Grupo", "Features (calculadas antes de cada concurso)"],
          ["Frequência", "Frequência relativa nos últimos 10, 25, 50, 100, 200 e 500 concursos; no histórico total; e em janela longa (média de 750/1000/1500)"],
          ["Atraso", "Atraso atual, intervalo médio entre aparições e atraso relativo (atual ÷ médio)"],
          ["Repetição", "Se a dezena saiu no concurso imediatamente anterior"],
          ["Co-ocorrência", "Lift médio (contagem do par ÷ esperado, suavizado) com as dezenas do último concurso, dos 3 últimos e das 10 mais quentes"],
          ["Virada", "Frequência suavizada nas Viradas anteriores; indicador de que o concurso-alvo é uma Virada"],
          ["Estrutura", "Paridade, faixa (1–30 / 31–60), dezena (grupo de 10)"]]
S += [Spacer(1, 4), table(feat_t, [2.8 * cm, W - 2.8 * cm], bold_first_col=True), Spacer(1, 8)]
comp_t = [["Componente", "Descrição"],
          ["FREQ+ATRASO", "Regressão logística padronizada sobre todas as features de frequência e atraso"],
          ["CO-OCORR", "Regressão logística sobre as 3 features de co-ocorrência (pares ajustados)"],
          ["RANDOM_FOREST", "Random Forest (250 árvores, profundidade 8, folha mínima 150) sobre todas as features"],
          ["GBM_VIRADA", "Gradient boosting com <b>peso 2×</b> nos concursos de Virada e <b>2×</b> nos últimos 3 anos de treino (até 4× quando ambos)"],
          ["FREQ_VIRADA", "Frequência suavizada da dezena nas Megas da Virada anteriores"],
          ["FREQ_LONGA", "Frequência média nas janelas de 750, 1000 e 1500 concursos (incluída após a análise de eras)"],
          ["ENSEMBLE", "Soma ponderada dos z-scores dos 6 componentes em cada concurso"]]
S += [table(comp_t, [3.2 * cm, W - 3.2 * cm], bold_first_col=True), CondPageBreak(14 * cm)]

# ---------- 3. exploratoria
S += [P("3. Análise exploratória", "h1"), P("3.1 Frequência por dezena", "h2"),
      img(os.path.join(FIG, "freq_total.png")),
      P(f"Esperado por dezena: {br(exp_all,1)} sorteios. A mais sorteada é a <b>10</b> ({cnt[9]}×, cerca de 3,4 desvios acima do esperado) e a "
        f"menos sorteada é a <b>26</b> ({cnt[25]}×). Para o histórico completo, χ<super>2</super> = {br(chi_all,1)} (59 gl), p = {br(p_all,3)}: "
        "a frequência não é perfeitamente uniforme. A seção 3.2 mostra que esse desvio está concentrado no período recente.", "body"),
      img(os.path.join(FIG, "freq_2018.png"))]
ft = [["Mais sorteadas (total)", "Vezes", "Menos sorteadas (total)", "Vezes", "Mais sorteadas desde 2018", "Vezes"]]
o1 = np.argsort(-cnt, kind="stable"); o2 = np.argsort(cnt, kind="stable"); c18 = X[2000:].sum(0); o3 = np.argsort(-c18, kind="stable")
for i in range(8):
    ft.append([f"{o1[i]+1:02d}", str(cnt[o1[i]]), f"{o2[i]+1:02d}", str(cnt[o2[i]]), f"{o3[i]+1:02d}", str(c18[o3[i]])])
S += [Spacer(1, 4), table(ft, [3.4 * cm, 2.2 * cm, 3.4 * cm, 2.2 * cm, 3.6 * cm, 2.2 * cm]), Spacer(1, 4),
      P("3.2 Uniformidade por era: onde está o desvio", "h2")]
et = [["Período", "Concursos", "χ²", "p", "Leitura", "Top-5 do período"]]
for e in eras:
    et.append([f"{e['d0']} a {e['d1']}", f"#{e['a']+1}–#{e['b']}", br(e["chi"], 1), br(e["p"], 3),
               "<b>Não uniforme</b>" if e["p"] < 0.05 else "Uniforme", " ".join(f"{n:02d}" for n in e["top"])])
S += [table(et, [4.4 * cm, 2.4 * cm, 1.4 * cm, 1.3 * cm, 2.6 * cm, W - 12.1 * cm]),
      P(f"<b>Persistência:</b> a correlação de Spearman entre as frequências do bloco #{T-999}–#{T-500} e do bloco #{T-499}–#{T} é "
        f"{br(rho500,2,True)} (p = {br(prho500,3)}). Entre blocos consecutivos de 300 concursos ao longo de todo o histórico, a correlação "
        "média é cerca de zero. A leitura mais cautelosa é de um viés leve e recente, de origem desconhecida, que também pode ser "
        "flutuação: com 3 eras testadas, o p corrigido fica em torno de 0,01.", "body"),
      CondPageBreak(6 * cm)]

S += [P("3.3 Janelas recentes", "h2")]
wt = [["Janela", "Esperado", "Top-10 (vezes)", "χ² p"]]
for w in (50, 100, 200, 500):
    c = X[-w:].sum(0); o = np.argsort(-c, kind="stable")[:10]; ch = float(((c - w * 0.1) ** 2 / (w * 0.1)).sum())
    wt.append([f"Últimos {w}", br(w * 0.1, 0), "  ".join(f"<b>{i+1:02d}</b>({c[i]})" for i in o), br(float(stats.chi2.sf(ch, 59)), 2)])
S += [table(wt, [2.4 * cm, 1.8 * cm, W - 5.6 * cm, 1.4 * cm]),
      P("Nenhuma janela curta tem desvio significativo: números “quentes” no curto prazo são compatíveis com flutuação.", "small"),
      P("3.4 Atraso", "h2")]
oa = np.argsort(-(atraso / gap_mean), kind="stable")[:12]
at = [["Dezena", "Atraso atual", "Intervalo médio", "Atual ÷ médio", "Dezena", "Atraso atual", "Intervalo médio", "Atual ÷ médio"]]
for i in range(6):
    a, b = oa[i], oa[i + 6]
    at.append([f"<b>{a+1:02d}</b>", str(atraso[a]), br(gap_mean[a], 1), br(atraso[a] / gap_mean[a], 2),
               f"<b>{b+1:02d}</b>", str(atraso[b]), br(gap_mean[b], 1), br(atraso[b] / gap_mean[b], 2)])
S += [table(at, [W / 8] * 8),
      P(f"Intervalo médio teórico: cerca de 9 a 10 concursos. Atraso não tem valor preditivo: no backtest, os coeficientes de atraso da "
        f"regressão são praticamente nulos. Maior atraso histórico já registrado: 108 concursos (dezena 42).", "small"),
      P("3.5 Frequência nas Megas da Virada", "h2")]
ov = np.argsort(-vc, kind="stable")
vt2 = [["Vezes na Virada", "Dezenas"]]
for k in sorted(set(vc.tolist()), reverse=True):
    vt2.append([f"{k}×" + (" (nunca)" if k == 0 else ""), "  ".join(f"{n:02d}" for n in NUM[vc == k])])
S += [table(vt2, [3.2 * cm, W - 3.2 * cm], bold_first_col=True),
      P(f"Esperado: {br(len(vir_idx)*0.1,1)} vez por dezena em {len(vir_idx)} Viradas. A distribuição é compatível com o acaso: "
        "uma amostra de 102 dezenas não permite distinguir “dezenas da Virada”.", "small"),
      P("3.6 Co-ocorrência: pares e trios", "h2")]
pc = C[iu]; op = np.argsort(-pc, kind="stable")[:12]
tt = sorted(trio.items(), key=lambda kv: -kv[1])[:12]
pv = Cv[iu]; opv = np.argsort(-pv, kind="stable")[:12]
ct = [["Par (histórico)", "Vezes", "Trio (histórico)", "Vezes", "Par (Viradas)", "Vezes"]]
for i in range(12):
    a = op[i]; b = opv[i]
    ct.append([f"{iu[0][a]+1:02d}–{iu[1][a]+1:02d}", str(pc[a]), "–".join(f"{x:02d}" for x in tt[i][0]), str(tt[i][1]),
               f"{iu[0][b]+1:02d}–{iu[1][b]+1:02d}", str(pv[b])])
S += [table(ct, [3.2 * cm, 1.8 * cm, 3.6 * cm, 1.8 * cm, 3.2 * cm, W - 13.6 * cm]),
      P(f"Esperado por par: {br(E_pair,1)}; por trio: {br(E_trio,2)}. O par mais frequente ({pc.max()}×) fica <b>abaixo</b> do máximo "
        f"que o acaso produz em média ({simmax[0].replace('.',',')} em 200 simulações; p95 = {simmax[1]}). O desvio-padrão das contagens de "
        f"pares ({br(pc.std(),2)}) bate com o de Poisson ({br(math.sqrt(E_pair),2)}). Não há pares “que se atraem”: a co-ocorrência "
        "entra no score dos jogos apenas como critério de desempate.", "small"),
      CondPageBreak(10 * cm)]

S += [P("3.7 Soma, paridade, faixas e sequências", "h2"), img(os.path.join(FIG, "soma.png"))]
pt = [["k", "0", "1", "2", "3", "4", "5", "6"],
      ["k pares: observado"] + [f"{br((evens==k).mean()*100,1)}%" for k in range(7)],
      ["k pares: teórico"] + [f"{br(P_par[k]*100,1)}%" for k in range(7)],
      ["k dezenas 1–30: observado"] + [f"{br((lows==k).mean()*100,1)}%" for k in range(7)],
      ["k dezenas 1–30: teórico"] + [f"{br(P_par[k]*100,1)}%" for k in range(7)]]
S += [table(pt, [4.4 * cm] + [(W - 4.4 * cm) / 7] * 7, bold_first_col=True),
      P(f"Soma observada: média {br(sums.mean(),1)}, desvio {br(sums.std(),1)}, faixa central de 90% entre {np.percentile(sums,5):.0f} e "
        f"{np.percentile(sums,95):.0f}. Teórico: média 183,0. Pelo menos uma sequência (n, n+1): {br(consec*100,1)}% observado contra "
        f"{br(p_consec*100,1)}% teórico. Repetição média do concurso anterior: {br(repeat,3)} contra 0,600. <b>Todas as estruturas batem com o "
        "acaso.</b> Por isso, filtros de soma e paridade são usados só como restrição mínima e não aumentam a chance de acerto.", "body"),
      CondPageBreak(16 * cm)]

# ---------- 4. backtest
S += [P("4. Backtest temporal", "h1"),
      P("Em cada rodada, os modelos são treinados só com concursos anteriores ao ano de teste e ranqueiam as 60 dezenas antes de cada "
        "concurso do ano. As 6 primeiras do ranking formam o “jogo do modelo”, que é comparado com o resultado real.", "body"),
      P("4.1 Resultado do ensemble por ano", "h2")]
bt = [["Teste", "Concursos", "Acertos/jogo", "3 ac.", "4 ac.", "5 ac.", "3 ac. esperados", "AUC", "Percentil vs. acaso"]]
for Y in FOLDS:
    r = res["backtest"][str(Y)]["ENSEMBLE"]
    pct = r["pct_acaso"]
    bt.append([f"até {Y-1} → {Y}", str(Nfold[Y]), br(r["media"], 3), str(int(r["n3"])), str(int(r["n4"])), str(int(r["n5"])),
               br(Nfold[Y] * P_HYP[3], 1), br(r["auc"], 4), (">99%" if pct > 99 else f"{pct:.0f}%")])
bt.append(["<b>Total</b>", f"<b>{NBT}</b>", f"<b>{br(ENS['media'],3)}</b>", f"<b>{ENS['n3']}</b>", f"<b>{ENS['n4']}</b>",
           f"<b>{ENS['n5']}</b>", f"<b>{br(NBT*P_HYP[3],1)}</b>", f"<b>{br(ENS['auc'],4)}</b>", f"<b>z = {br(ENS['z'],2,True)}</b>"])
bt.append(["Acaso", "", "0,600", "", "", "", "", "0,5000", "50%"])
S += [table(bt, [2.9 * cm, 1.7 * cm, 2.0 * cm, 1.1 * cm, 1.1 * cm, 1.1 * cm, 2.3 * cm, 1.6 * cm, W - 13.8 * cm]),
      Spacer(1, 6), img(os.path.join(FIG, "backtest.png")),
      P("Pontos dentro da faixa cinza são indistinguíveis do acaso naquele ano. O ensemble só sai da faixa em 2023; nos demais anos fica "
        "dentro dela, ora acima, ora abaixo de 0,600. A oscilação entre anos é a esperada para um processo aleatório.", "small"),
      img(os.path.join(FIG, "acertos.png")),
      CondPageBreak(8 * cm),
      P("4.2 Todos os componentes", "h2")]
ct2 = [["Componente"] + [str(Y) for Y in FOLDS] + ["Total", "z", "p", "3 ac.", "AUC"]]
for name in COMP:
    a = AGG[name]
    lab = f"<b>{name}</b>" if name in ("ENSEMBLE", "FREQ_LONGA") else name
    ct2.append([lab] + [br(res["backtest"][str(Y)][name]["media"], 3) for Y in FOLDS] +
               [f"<b>{br(a['media'],3)}</b>", br(a["z"], 2, True), br(a["p"], 2), str(a["n3"]), br(a["auc"], 4)])
S += [table(ct2, [3.1 * cm] + [1.25 * cm] * 5 + [1.35 * cm, 1.2 * cm, 1.1 * cm, 1.0 * cm, W - 13.0 * cm]),
      P("Valores = média de acertos por jogo (top-6). Acaso = 0,600. Com 7 linhas comparadas, um |z| perto de 2 em alguma delas é esperado por sorte.", "small"),
      P("4.3 Megas da Virada testadas", "h2")]
vtt = [["Virada", "Sorteio real", "Top-6 do modelo", "Acertos top-6", "Acertos top-15", "Posição das sorteadas no ranking"]]
for v in res["viradas_testadas"]:
    top6 = [f"<b>{n:02d}</b>" if n in v["real"] else f"{n:02d}" for n in v["top6"]]
    vtt.append([str(v["ano"]), " ".join(f"{n:02d}" for n in v["real"]), " ".join(top6), str(v["acertos"]), f"{v['acertos_top15']} (esp. 1,5)",
                ", ".join(f"{p}º" for p in v["posicoes"])])
S += [table(vtt, [1.4 * cm, 3.4 * cm, 3.4 * cm, 2.0 * cm, 2.4 * cm, W - 12.6 * cm]),
      P(f"Total: {sum(v['acertos'] for v in res['viradas_testadas'])} acertos em 24 dezenas (esperado 2,4). Dezenas acertadas em negrito.", "small"),
      P("4.4 Pesos do ensemble em cada rodada (otimizados na validação)", "h2")]
cn = ["FREQ+ATRASO", "CO-OCORR", "RANDOM_FOREST", "GBM_VIRADA", "FREQ_VIRADA", "FREQ_LONGA"]
wt2 = [["Teste", "Validação", "AUC val."] + ["F+A", "CO-OC", "RF", "GBM-V", "F-VIR", "F-LONGA"]]
for Y in FOLDS:
    if Y in w_fold:
        per, auc, w = w_fold[Y]
        wt2.append([str(Y), per, br(auc, 4)] + [br(w.get(c, 0), 1) for c in cn])
wt2.append(["<b>Final</b>", "média de 6", ""] + [f"<b>{br(res['pesos_finais'][c],2)}</b>" for c in cn])
S += [table(wt2, [1.6 * cm, 2.2 * cm, 1.7 * cm] + [(W - 5.5 * cm) / 6] * 6),
      P("O componente dominante muda a cada rodada: frequência na Virada, depois GBM, depois janela longa, depois co-ocorrência. "
        "Se houvesse sinal estável, os pesos convergiriam.", "small"),
      CondPageBreak(10 * cm),
      P("4.5 Checagem pós-hoc: frequência por janela", "h2"),
      P("Depois da análise de eras, testei o jogo “6 dezenas mais frequentes na janela W anterior” para 11 janelas no mesmo período de teste. "
        "Como essa checagem foi feita depois de olhar os dados, ela serve para gerar hipóteses, não para comprová-las.", "body")]
ph = [["Janela W", "Acertos/jogo", "z", "3 ac.", "4 ac.", "2022", "2023", "2024", "2025", "2026"]]
for wname, m, z, n3, n4, yrs in posthoc:
    lab = {"desde2018": "desde 2018", "tudo": "histórico total"}.get(wname, wname)
    strong = z >= 1.9
    ph.append([f"<b>{lab}</b>" if strong else lab, f"<b>{br(m,3)}</b>" if strong else br(m, 3), br(z, 2, True), str(n3), str(n4)] +
              [br(y, 3) for y in yrs])
S += [table(ph, [2.6 * cm, 2.0 * cm, 1.3 * cm, 1.1 * cm, 1.1 * cm] + [(W - 8.1 * cm) / 5] * 5),
      P("Janelas longas (750 a 1500 concursos, ou desde 2018) ficam acima de 0,600 em pelo menos 4 dos 5 anos; a de 750, em todos. "
        "Janelas curtas, não. Isso é coerente com um viés físico leve e persistente. Mas o melhor resultado (z = +2,26; p ≈ 0,024) passa a "
        "ficar entre ≈0,07 e ≈0,26 depois de corrigir para os 11 testes (que são correlacionados), ou seja, não é significativo.", "small"),
      Spacer(1, 6),
      box([P("Interpretação do backtest", "boxh"),
           P(f"1) O ensemble completo não se distingue do acaso (p = {br(ENS['p'],2)}). 2) Nenhum modelo produziu sequer uma quadra em "
             f"{NBT} concursos (esperado: {br(NBT*P_HYP[4],2)}). 3) O único indício consistente, a frequência em janela longa, é fraco "
             f"(AUC {br(fl['auc'],3)}) e pós-hoc. 4) A Mega da Virada 2026 será, na prática, o primeiro teste realmente fora da amostra "
             "deste modelo.", "box")]),
      PageBreak()]

# ---------- 5. modelo final
S += [P("5. Modelo final: Mega da Virada 2026", "h1"),
      P(f"Treinado com os {mil(T)} concursos; o próximo concurso é tratado como Virada. Pesos finais: " +
        ", ".join(f"{c} {br(res['pesos_finais'][c],2)}" for c in cn) + ".", "body"),
      P("5.1 Ranking das 30 dezenas", "h2")]
rt = [["#", "Dez.", "Score", "Prob.", "z ens.", "Últ. 100", "Últ. 500", "Atraso", "Viradas", "F+A", "CO-OC", "RF", "GBM-V", "F-VIR", "F-LONGA"]]

for r in rank_full[:30]:
    key = r["dez"] in top8
    rt.append([str(r["pos"]), f"<b>{r['dez']:02d}</b>" if key else f"{r['dez']:02d}", br(r["score"], 1), f"{br(r['prob'],2)}%",
               br(r["z"], 2, True), str(r["f100"]), str(r["f500"]), str(r["atraso"]), str(r["vir"])] +
              [br(x, 2, True) for x in r["comp"]])
S += [table(rt, [0.7 * cm, 0.95 * cm, 1.05 * cm, 1.25 * cm, 1.1 * cm, 1.1 * cm, 1.1 * cm, 1.05 * cm, 1.1 * cm] + [(W - 9.4 * cm) / 6] * 6, hstyle="cellhs"),
      P("Score: escala de 0 a 100 entre as 60 dezenas. Prob.: probabilidade média estimada pelos modelos, normalizada para somar 6 dezenas "
        "(acaso = 10%). As colunas F+A a F-LONGA mostram o z de cada componente; valores positivos favorecem a dezena. "
        "Dezenas-chave em negrito.", "small"),
      CondPageBreak(13 * cm),
      P("5.2 Probabilidade estimada vs. acaso", "h2"), img(os.path.join(FIG, "prob.png")),
      P(f"Todas as 30 dezenas ficam entre cerca de 9,8% e {br(probmax,2)}%. A ordem segue o score do ensemble, que inclui componentes "
        "não probabilísticos (como a frequência nas Viradas); por isso a probabilidade não cai de forma monotônica. A dezena 10 lidera em "
        "quase todos os componentes: é a mais sorteada da história, a 1ª do período 2018–2026 e a mais frequente nas Viradas (5×).", "body"),
      P("Importância das features no Random Forest: " + "; ".join(x.replace("=", " ").replace(".", ",") for x in rf_imp.split()) +
        ". Importâncias distribuídas por igual indicam ausência de uma variável dominante.", "small"),
      PageBreak()]

# ---------- 6. jogos


def just(g):
    a, b, c, z = g["pares_cooc"][0]
    nv = len(g["pares_virada"])
    return (f"Base {', '.join(f'{x:02d}' for x in g['fortes'])}; melhor par {a:02d}–{b:02d} ({c}× juntos, z {br(z,1,True)}); "
            f"{nv} par{'es' if nv != 1 else ''} já sorteado{'s' if nv != 1 else ''} junto{'s' if nv != 1 else ''} em Viradas; "
            f"{g['vir_hits']} aparições somadas em Viradas.")


S += [P("6. Jogos", "h1"),
      P("Foram enumeradas todas as 593.775 combinações de 6 entre as 30 dezenas do ranking. <b>Os 10 jogos</b> passam por restrições "
        "mínimas (soma na faixa central de 90% do histórico; nem 6 pares nem 6 ímpares) e por uma regra de diversidade: dois jogos "
        "compartilham no máximo 4 dezenas. <b>Os 5 extremos</b> são o score bruto máximo, sem filtro nenhum.", "body"),
      P("6.1 Os 10 jogos de maior score", "h2")]
gt = [["Jogo", "Dezenas", "Score", "Soma · P/I", "Pares de alta co-ocorrência", "Justificativa"]]
for k, g in enumerate(res["jogos10"], 1):
    gt.append([f"<b>J{k:02d}</b>", f"<b>{' '.join(f'{n:02d}' for n in g['dezenas'])}</b>", f"{br(g['score_rel'],1)}%",
               f"{g['soma']} · {g['pares']}/{6-g['pares']}",
               "<br/>".join(f"{a:02d}–{b:02d}: {c}× (z {br(z,1,True)})" for a, b, c, z in g["pares_cooc"]), just(g)])
S += [table(gt, [1.0 * cm, 3.0 * cm, 1.3 * cm, 1.6 * cm, 3.6 * cm, W - 10.5 * cm]),
      P("Score relativo ao maior jogo possível (J01 = 100%). P/I = pares/ímpares. z do par = desvio da contagem do par em relação "
        f"ao esperado ({br(E_pair,1)}).", "small"),
      P("6.2 Os 5 jogos extremos (sem filtro)", "h2")]
xt = [["Jogo", "Dezenas", "Score", "Soma", "Observação"]]
core = set.intersection(*[set(g["dezenas"]) for g in res["jogos5"]])
for k, g in enumerate(res["jogos5"], 1):
    extra = [n for n in g["dezenas"] if n not in core]
    xt.append([f"<b>E{k}</b>", f"<b>{' '.join(f'{n:02d}' for n in g['dezenas'])}</b>", f"{br(g['score_rel'],1)}%", str(g["soma"]),
               ("Idêntico ao J01. " if g["dezenas"] == j01["dezenas"] else "") + f"Varia a 6ª dezena: {', '.join(f'{n:02d}' for n in extra)}"])
S += [table(xt, [1.2 * cm, 3.4 * cm, 1.6 * cm, 1.4 * cm, W - 7.6 * cm]),
      P(f"Os 5 compartilham o núcleo <b>{' '.join(f'{n:02d}' for n in sorted(core))}</b>, então na prática são uma única aposta com cinco variações. "
        "É o efeito esperado de maximizar o score sem diversificar: se o núcleo falhar, todos falham juntos.", "small"),
      KeepTogether([P("6.3 As 8 dezenas-chave", "h2"), Spacer(1, 2), Balls(top8, d=28, gap=8, color=ORANGE)]), Spacer(1, 10),
      P("6.4 Probabilidades reais", "h2")]
p5, p4 = 6 * 54 / TOTAL6, 15 * math.comb(54, 2) / TOTAL6
pr = [["Faixa", "1 jogo de 6 dezenas", "10 jogos distintos", "Observação"],
      ["Sena (6)", f"1 em {mil(TOTAL6)}", f"≈1 em {mil(TOTAL6/10)}", "Igual para qualquer combinação no acaso"],
      ["Quina (5)", f"1 em {mil(round(1/p5))}", f"≈1 em {mil(round(1/p5/10))}", "Nenhuma quina em 654 jogos de backtest"],
      ["Quadra (4)", f"1 em {mil(round(1/p4))}", f"≈1 em {mil(round(1/p4/10))}", "Nenhuma quadra em 654 jogos (esperado 0,28)"]]
S += [table(pr, [2.4 * cm, 3.8 * cm, 3.6 * cm, W - 9.8 * cm], bold_first_col=True),
      P("Apostas com mais dezenas multiplicam a chance exatamente pelo número de jogos simples que contêm (7 dezenas = 7 jogos; 8 = 28; "
        "10 = 210; 15 = 5.005), com custo proporcional. Não existe atalho: a chance por real apostado é a mesma.", "small"),
      PageBreak()]

# ---------- 7. conclusoes
S += [P("7. Conclusões", "h1")]
concl = [
    ("Os sorteios são essencialmente aleatórios.",
     "Soma, paridade, faixas, sequências, repetição, pares e trios coincidem com a distribuição teórica de um sorteio uniforme. Nenhum "
     "“padrão” estrutural popular (equilibrar pares e ímpares, evitar sequências, buscar uma soma ideal) muda a probabilidade de acerto."),
    ("Existe um único resíduo estatístico, e ele é recente e pequeno.",
     f"Desde 2018 (#2001 em diante), a frequência por dezena rejeita uniformidade (p = {br(e3['p'],3)}) e mostra alguma persistência entre "
     "blocos. Pode ser um viés físico leve (equipamento ou conjunto de bolas) ou flutuação: os dados não permitem separar as duas hipóteses. "
     "É o único elemento com alguma plausibilidade preditiva e foi incorporado ao modelo."),
    ("O backtest não confirma vantagem preditiva.",
     f"Em {NBT} concursos fora da amostra, o ensemble ficou em {br(ENS['media'],3)} acertos/jogo contra 0,600 do acaso "
     f"(p = {br(ENS['p'],2)}). Os resultados anuais oscilam para os dois lados (de {br(min(res['backtest'][str(Y)]['ENSEMBLE']['media'] for Y in FOLDS),3)} "
     f"a {br(max(res['backtest'][str(Y)]['ENSEMBLE']['media'] for Y in FOLDS),3)}), como se espera de ruído."),
    ("Mais complexidade não extraiu mais sinal.",
     "Random Forest e gradient boosting, inclusive com peso dobrado nas Viradas e nos anos recentes, não superaram heurísticas simples de "
     "frequência. Os pesos ótimos do ensemble mudaram de componente a cada ano. Num problema sem sinal, modelos flexíveis apenas "
     "memorizam ruído."),
    ("A Mega da Virada não tem comportamento próprio.",
     f"Com {len(vir_idx)} sorteios, as frequências da Virada são compatíveis com o acaso. Nas 4 Viradas testadas, o modelo acertou "
     f"{sum(v['acertos'] for v in res['viradas_testadas'])} de 24 dezenas, contra 2,4 esperados."),
    ("Os jogos entregues são os melhores segundo o modelo, mas o “melhor” é marginal.",
     f"A dezena mais forte tem {br(probmax,2)}% de probabilidade estimada, contra 10%. Se o modelo estivesse certo, o J01 teria "
     f"≈{br(ratio_j01,2)}× a chance de um jogo qualquer. O backtest não sustenta nem essa vantagem. Os jogos são escolhas tecnicamente "
     "fundamentadas, não previsões."),
    ("O que realmente está sob seu controle.",
     "(a) <b>Divisão do prêmio:</b> dezenas até 31 e listas de “mais sorteadas” são muito jogadas; em caso de acerto, mais gente divide. "
     "A Virada 2018 teve 52 ganhadores. Quando houver empate de score, prefira dezenas acima de 31. "
     "(b) <b>Quanto apostar:</b> a chance cresce de forma linear com o número de jogos e o custo também; o valor esperado da loteria é "
     "negativo para o apostador. (c) <b>Bolões</b> dividem custo e prêmio na mesma proporção."),
]
for i, (h, t) in enumerate(concl, 1):
    S.append(KeepTogether([P(f"{i}. {h}", "h2"), P(t, "body")]))
S += [Spacer(1, 8),
      box([P("Recomendação final", "boxh"),
           P(f"Se for seguir o modelo, os jogos <b>J01 a J10</b> (seção 6.1) são a carteira mais defensável: score alto com alguma "
             f"diversificação. Os 5 extremos concentram tudo num núcleo de 5 dezenas. As 8 dezenas-chave são "
             f"<b>{' · '.join(f'{n:02d}' for n in top8)}</b>. Antes de jogar, rode novamente a análise depois do último concurso regular de "
             "dezembro (apêndice A), porque o ranking se atualiza com os novos sorteios. E aposte somente o que pode perder: "
             "nenhuma análise muda o fato de que cada jogo tem cerca de 1 chance em 50 milhões.", "box")]),
      CondPageBreak(12 * cm)]

# ---------- apendices
S += [P("Apêndice A: Reprodutibilidade", "h1")]
S += bullets([
    "<b>fetch.py</b>: baixa ou atualiza o histórico em <i>data/megasena.json</i> (incremental; só busca concursos novos).",
    "<b>analise.py</b>: features, análise exploratória, backtest, ensemble e jogos. Gera <i>resultados/relatorio.txt</i> e <i>resultados/resultado.json</i>.",
    "<b>gerar_pdf.py</b>: gera este relatório a partir dos resultados.",
    "Atualizar tudo (na pasta do projeto): <font name='Seg-SB'>python fetch.py</font> → <font name='Seg-SB'>.venv\\Scripts\\python analise.py</font> → "
    "<font name='Seg-SB'>.venv\\Scripts\\python gerar_pdf.py</font>. Tempo total: cerca de 3 minutos.",
    "Sementes fixas (2026): rodar de novo com os mesmos dados produz exatamente os mesmos números.",
])
S += [P("Apêndice B: Glossário", "h1")]
gl = [["Termo", "Significado"],
      ["Backtest temporal", "Simular o uso do modelo no passado, treinando só com dados anteriores a cada período testado"],
      ["Hipergeométrica", "Distribuição exata dos acertos de um jogo aleatório de 6 dezenas entre 60 (média 0,600)"],
      ["z", "Distância do resultado ao acaso em desvios-padrão. |z| &lt; 2 é compatível com sorte"],
      ["p", "Probabilidade de um resultado tão extremo surgir por acaso. p &gt; 0,05 significa “sem evidência”"],
      ["χ² (qui-quadrado)", "Teste de uniformidade das frequências; p baixo indica que algumas dezenas saem mais que outras"],
      ["AUC", "Qualidade do ranking: 0,5 é aleatório e 1,0 é perfeito"],
      ["Spearman", "Correlação entre rankings: mede se as dezenas frequentes num bloco continuam frequentes no seguinte"],
      ["Ensemble", "Combinação ponderada de vários modelos"],
      ["Co-ocorrência / lift", "Quantas vezes duas dezenas saíram juntas em relação ao esperado pelo acaso"],
      ["Pós-hoc", "Análise feita depois de ver os dados; serve para gerar hipóteses, não para confirmá-las"]]
S += [table(gl, [3.6 * cm, W - 3.6 * cm], bold_first_col=True)]

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.7 * cm, bottomMargin=1.9 * cm,
                        title="Mega da Virada 2026: análise estatística", author="Análise gerada com Claude Code",
                        subject="Mega-Sena: features, backtest, ensemble e jogos")
doc.build(S, onFirstPage=cover, onLaterPages=footer)
print("PDF:", OUT)
