"""Mega-Sena / Mega da Virada 2026 - features, backtest temporal, ensemble e geracao de jogos.

Uso:  .venv/Scripts/python analise.py      (depois de rodar fetch.py)
Saidas: resultados/relatorio.txt e resultados/resultado.json
"""
import io, itertools, json, math, os, sys, time
from datetime import date
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(ROOT, "resultados")
os.makedirs(OUTDIR, exist_ok=True)
SEED = 2026
rng = np.random.default_rng(SEED)

buf = io.StringIO()


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    buf.write(s + "\n")


def hdr(s):
    out("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)


# ----------------------------------------------------------------------------- dados
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "megasena.json")
rows = json.load(open(DATA, encoding="utf-8"))
rows.sort(key=lambda r: r["concurso"])
if len(sys.argv) > 2:  # modo teste: limita numero de concursos
    rows = rows[: int(sys.argv[2])]
assert [r["concurso"] for r in rows] == list(range(1, len(rows) + 1)), "historico com buracos"
T = len(rows)
dates = []
for r in rows:
    d, m, y = (int(x) for x in r["data"].split("/"))
    dates.append(date(y, m, d))
# Virada: 31/12 (2009+) ou concurso especial apurado em 01/01 (Virada 2025 = #2955, apurada 01/01/2026)
is_vir = np.array([(d.month == 12 and d.day == 31 and d.year >= 2009) or
                   (d.month == 1 and d.day == 1 and r.get("especial") == 2) for d, r in zip(dates, rows)])
# "ano da temporada": a Virada apurada em 01/01 pertence ao ano anterior
years = np.array([d.year - 1 if (v and d.month == 1) else d.year for d, v in zip(dates, is_vir)])
X = np.zeros((T, 60), np.int8)
for t, r in enumerate(rows):
    assert len(r["dezenas"]) == 6 and len(set(r["dezenas"])) == 6
    X[t, np.array(r["dezenas"]) - 1] = 1
vir_idx = np.where(is_vir)[0]
NUM = np.arange(1, 61)

hdr(f"BASE: {T} concursos | {rows[0]['data']} (#{rows[0]['concurso']}) -> {rows[-1]['data']} (#{rows[-1]['concurso']})")
out("Megas da Virada encontradas (31/12, 2009+):", len(vir_idx))
for t in vir_idx:
    out(f"  {years[t]}  #{rows[t]['concurso']}  {' '.join(f'{n:02d}' for n in rows[t]['dezenas'])}  ganhadores6={rows[t]['ganhadores6']}")

# ----------------------------------------------------------------------------- referencias teoricas
P_HYP = np.array([math.comb(6, k) * math.comb(54, 6 - k) / math.comb(60, 6) for k in range(7)])
VAR_HYP = float(sum(k * k * p for k, p in enumerate(P_HYP)) - 0.6 ** 2)

# ============================================================================= 1. FEATURES DESCRITIVAS
hdr("1. FREQUENCIA, ATRASO, VIRADA, CO-OCORRENCIA E DISTRIBUICOES (historico completo)")
cnt_all = X.sum(0)
exp_all = T * 6 / 60
chi2 = float(((cnt_all - exp_all) ** 2 / exp_all).sum())
p_chi = float(stats.chi2.sf(chi2, 59))
out(f"Frequencia esperada por dezena: {exp_all:.1f} | min={cnt_all.min()} (dezena {NUM[cnt_all.argmin()]:02d}) max={cnt_all.max()} (dezena {NUM[cnt_all.argmax()]:02d})")
out(f"Teste qui-quadrado de uniformidade (59 gl): chi2={chi2:.1f}  p={p_chi:.3f}  -> {'NAO rejeita' if p_chi > 0.05 else 'REJEITA'} sorteio uniforme")


def top_line(vals, k=12, fmt="{:.0f}", rev=True):
    order = np.argsort(-vals if rev else vals, kind="stable")[:k]
    return "  ".join(f"{NUM[i]:02d}({fmt.format(vals[i])})" for i in order)


out("Top frequencia absoluta  :", top_line(cnt_all))
out("Menor frequencia absoluta:", top_line(cnt_all, rev=False))
for w in (50, 100, 200, 500):
    c = X[-w:].sum(0)
    e = w * 0.1
    chi = float(((c - e) ** 2 / e).sum())
    out(f"Top ultimos {w:>3} (esp={e:.0f}, chi2 p={stats.chi2.sf(chi, 59):.2f}):", top_line(c))

# atraso
last = np.array([np.where(X[:, i])[0].max() for i in range(60)])
atraso = T - 1 - last
gaps_mean = np.array([np.diff(np.where(X[:, i])[0]).mean() for i in range(60)])
gaps_max = np.array([np.diff(np.concatenate([[-1], np.where(X[:, i])[0]])).max() - 1 for i in range(60)])
out("Maior atraso atual (concursos):", top_line(atraso))
out(f"Atraso medio entre aparicoes: {gaps_mean.mean():.2f} (teorico 9.0)  | maior atraso historico: dezena {NUM[gaps_max.argmax()]:02d} = {gaps_max.max()}")
out("Atraso atual / atraso medio  :", top_line(atraso / gaps_mean, fmt="{:.2f}"))

# virada
vc = X[vir_idx].sum(0)
out(f"Viradas: {len(vir_idx)} sorteios, {len(vir_idx)*6} dezenas, esperado por dezena = {len(vir_idx)*0.1:.2f}")
out("Top frequencia nas Viradas:", top_line(vc))
out("Dezenas que NUNCA sairam na Virada:", " ".join(f"{n:02d}" for n in NUM[vc == 0]))
chi_v = float(((vc - len(vir_idx) * 0.1) ** 2 / (len(vir_idx) * 0.1)).sum())
out(f"Qui-quadrado Viradas: chi2={chi_v:.1f} p={stats.chi2.sf(chi_v, 59):.3f} (amostra minuscula)")

# pares e trios
C = X.T.astype(np.int32) @ X.astype(np.int32)
E_pair = T * 30 / (60 * 59)
iu = np.triu_indices(60, 1)
pc = C[iu]
order = np.argsort(-pc)[:15]
pz_all = (C - E_pair) / math.sqrt(E_pair)
out(f"Pares: esperado {E_pair:.1f} por par | max={pc.max()} | min={pc.min()} | dp observado={pc.std():.2f} vs dp Poisson={math.sqrt(E_pair):.2f}")
out("Top 15 pares:", "  ".join(f"{iu[0][i]+1:02d}-{iu[1][i]+1:02d}({pc[i]})" for i in order))
# max esperado por acaso (simulacao)
sim_max = []
for _ in range(200):
    S = np.zeros((T, 60), np.int8)
    np.put_along_axis(S, np.argsort(rng.random((T, 60)), 1)[:, :6], 1, 1)
    Cs = S.T.astype(np.int32) @ S.astype(np.int32)
    sim_max.append(Cs[iu].max())
out(f"  -> maximo de par esperado por puro acaso (200 simulacoes): media={np.mean(sim_max):.1f}, p95={np.percentile(sim_max,95):.0f}; observado={pc.max()}")
trio = {}
for r in rows:
    for tr in itertools.combinations(r["dezenas"], 3):
        trio[tr] = trio.get(tr, 0) + 1
E_trio = T * 20 / math.comb(60, 3)
tt = sorted(trio.items(), key=lambda kv: -kv[1])[:12]
out(f"Trios: esperado {E_trio:.2f} por trio | Top:", "  ".join(f"{'-'.join(f'{x:02d}' for x in k)}({v})" for k, v in tt))
# pares na virada
Cv = X[vir_idx].T.astype(np.int32) @ X[vir_idx].astype(np.int32)
pv = Cv[iu]
ov = np.argsort(-pv)[:10]
out("Pares mais repetidos nas Viradas:", "  ".join(f"{iu[0][i]+1:02d}-{iu[1][i]+1:02d}({pv[i]})" for i in ov))

# distribuicoes
sums = np.array([sum(r["dezenas"]) for r in rows])
evens = np.array([sum(1 for n in r["dezenas"] if n % 2 == 0) for r in rows])
lows = np.array([sum(1 for n in r["dezenas"] if n <= 30) for r in rows])
consec = np.array([any(b - a == 1 for a, b in zip(r["dezenas"], r["dezenas"][1:])) for r in rows])
repeat = (X[1:] & X[:-1]).sum(1)
sim = np.sort(np.array([rng.choice(60, 6, replace=False) + 1 for _ in range(200000)]), axis=1)
ssum = sim.sum(1)
out(f"Soma: media={sums.mean():.1f} dp={sums.std():.1f} p5={np.percentile(sums,5):.0f} p95={np.percentile(sums,95):.0f} | teorico media={ssum.mean():.1f} dp={ssum.std():.1f} p5={np.percentile(ssum,5):.0f} p95={np.percentile(ssum,95):.0f}")
P_par = np.array([math.comb(30, k) * math.comb(30, 6 - k) / math.comb(60, 6) for k in range(7)])
out("Pares/impares  (k pares):  " + "  ".join(f"{k}:{(evens==k).mean()*100:.1f}%/{P_par[k]*100:.1f}%" for k in range(7)) + "   (obs/teorico)")
out("Faixa 1-30     (k baixas): " + "  ".join(f"{k}:{(lows==k).mean()*100:.1f}%/{P_par[k]*100:.1f}%" for k in range(7)))
p_cons = float(np.mean(np.any(np.diff(sim, axis=1) == 1, axis=1)))
out(f"Pelo menos 1 sequencia (n,n+1): obs={consec.mean()*100:.1f}% teorico={p_cons*100:.1f}%")
out(f"Repeticao do concurso anterior: media={repeat.mean():.3f} dezenas (teorico 0.600)")
vsum = sums[vir_idx]
out(f"Viradas: soma media={vsum.mean():.1f} | pares medios={evens[vir_idx].mean():.2f} | baixas medias={lows[vir_idx].mean():.2f}")
SUM_LO, SUM_HI = np.percentile(sums, 5), np.percentile(sums, 95)

out("\nVIES POR ERA (qui-quadrado de uniformidade por bloco de concursos):")
for a, b in ((0, 1000), (1000, 2000), (2000, T)):
    c = X[a:b].sum(0); e = (b - a) * 0.1; ch = float(((c - e) ** 2 / e).sum())
    out(f"  #{a+1}-#{b} ({rows[a]['data']} a {rows[b-1]['data']}): chi2={ch:.1f} p={stats.chi2.sf(ch,59):.3f} | top5={[int(x) for x in np.argsort(-c, kind='stable')[:5]+1]}")
CSx = np.vstack([np.zeros((1, 60)), np.cumsum(X, 0)])
for w in (500, 1000):
    if 2 * w <= T:
        rho, pv = stats.spearmanr(X[T-2*w:T-w].mean(0), X[T-w:].mean(0))
        out(f"  persistencia: spearman(freq #{T-2*w+1}-#{T-w}, freq #{T-w+1}-#{T}) = {rho:+.3f} (p={pv:.3f})")
t22 = int(np.where(years >= 2022)[0][0])
out(f"\nCHECAGEM POS-HOC: top-6 por frequencia na janela W anterior, testado em #{t22+1}-#{T} ({T-t22} concursos) [11 janelas testadas -> cuidado com comparacoes multiplas]")
for W in (50, 100, 200, 500, 750, 1000, 1500, 2000, "desde2018", "tudo"):
    hh = []
    for t in range(t22, T):
        f = CSx[t] if W == "tudo" else (CSx[t] - CSx[2000] if W == "desde2018" else CSx[t] - CSx[max(0, t - W)])
        hh.append(X[t, np.argsort(-f, kind="stable")[:6]].sum())
    hh = np.array(hh); zz = (hh.sum() - 0.6 * len(hh)) / math.sqrt(VAR_HYP * len(hh))
    yrs = [round(float(hh[(years[t22:] == y)].mean()), 3) for y in range(2022, 2027)]
    out(f"  W={str(W):>10}: media={hh.mean():.3f} z={zz:+.2f} 3ac={int((hh==3).sum())} 4ac={int((hh==4).sum())} | por ano 2022..2026 = {yrs}")

# ============================================================================= 2. MATRIZ DE FEATURES (sem vazamento)
FEATS = ["f10", "f25", "f50", "f100", "f200", "f500", "fall", "atraso", "gap_medio", "atraso_rel",
         "anterior", "cooc_ult", "cooc_ult3", "cooc_quentes", "freq_virada", "par", "alta", "dezena_faixa", "alvo_virada",
         "f_longa"]
NF = len(FEATS)
WINS = (10, 25, 50, 100, 200, 500)


def build_features():
    F = np.zeros((T + 1, 60, NF), np.float32)
    CS = np.vstack([np.zeros((1, 60)), np.cumsum(X, axis=0)])
    Cp = np.zeros((60, 60), np.float64)
    lst = np.full(60, -1)
    vcnt = np.zeros(60)
    nvir = 0
    par = (NUM % 2 == 0).astype(float)
    alta = (NUM > 30).astype(float)
    dec = ((NUM - 1) // 10).astype(float)
    for t in range(T + 1):
        cols = []
        for w in WINS:
            lo = max(0, t - w)
            cols.append((CS[t] - CS[lo]) / max(t - lo, 1))
        cols.append(CS[t] / max(t, 1))
        delay = np.where(lst >= 0, t - 1 - lst, t).astype(float)
        gap = t / np.maximum(CS[t], 1)
        cols += [delay, gap, delay / np.maximum(gap, 1e-9)]
        cols.append(X[t - 1].astype(float) if t > 0 else np.zeros(60))
        E = t / 118.0
        lift = (Cp + 5.0) / (E + 5.0)
        np.fill_diagonal(lift, np.nan)
        if t > 0:
            i1 = np.where(X[t - 1])[0]
            i3 = np.concatenate([np.where(X[s])[0] for s in range(max(0, t - 3), t)])
            hot = np.argsort(-cols[3], kind="stable")[:10]
            c1 = np.nanmean(lift[:, i1], 1)
            c3 = np.nanmean(lift[:, i3], 1)
            ch = np.nanmean(lift[:, hot], 1)
        else:
            c1 = c3 = ch = np.ones(60)
        cols += [c1, c3, ch, (vcnt + 0.5) / (nvir + 5.0), par, alta, dec]
        cols.append(np.full(60, 1.0 if (t == T or is_vir[t]) else 0.0))
        cols.append(np.mean([(CS[t] - CS[max(0, t - w)]) / max(t - max(0, t - w), 1) for w in (750, 1000, 1500)], 0))
        F[t] = np.stack(cols, 1)
        if t < T:
            idx = np.where(X[t])[0]
            lst[idx] = t
            Cp[np.ix_(idx, idx)] += 1
            if is_vir[t]:
                vcnt[idx] += 1
                nvir += 1
    return F


t0 = time.time()
F = build_features()
out(f"\n[features] matriz {F.shape} construida em {time.time()-t0:.1f}s (cada linha usa SOMENTE concursos anteriores)")
WARM = 50
fi = {f: i for i, f in enumerate(FEATS)}
FD_COLS = [fi[c] for c in ["f10", "f25", "f50", "f100", "f200", "f500", "fall", "atraso", "gap_medio", "atraso_rel", "anterior", "f_longa"]]
CO_COLS = [fi[c] for c in ["cooc_ult", "cooc_ult3", "cooc_quentes"]]
ALL_COLS = list(range(NF))
COMP = ["FREQ+ATRASO", "CO-OCORR", "RANDOM_FOREST", "GBM_VIRADA", "FREQ_VIRADA", "FREQ_LONGA"]


def rowz(s):
    s = s.reshape(-1, 60)
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-12)


def fit_models(tr):
    """tr: indices de concursos de treino (alvo). Retorna funcao que pontua concursos."""
    Xtr = F[tr].reshape(-1, NF)
    ytr = X[tr].reshape(-1)
    cutoff_year = years[tr].max()
    wdraw = np.where(is_vir[tr], 2.0, 1.0) * np.where(years[tr] >= cutoff_year - 2, 2.0, 1.0)
    wtr = np.repeat(wdraw, 60)
    m_fd = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr[:, FD_COLS], ytr)
    m_co = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr[:, CO_COLS], ytr)
    m_rf = RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=150, max_features="sqrt",
                                  n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    m_gb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=150,
                                          l2_regularization=1.0, random_state=SEED).fit(Xtr, ytr, sample_weight=wtr)
    models = (m_fd, m_co, m_rf, m_gb)

    def score(ts):
        Xs = F[ts].reshape(-1, NF)
        probs = [m_fd.predict_proba(Xs[:, FD_COLS])[:, 1], m_co.predict_proba(Xs[:, CO_COLS])[:, 1],
                 m_rf.predict_proba(Xs)[:, 1], m_gb.predict_proba(Xs)[:, 1]]
        Z = np.stack([rowz(p) for p in probs] + [rowz(Xs[:, fi["freq_virada"]]), rowz(Xs[:, fi["f_longa"]])], 0)  # (K, nd, 60)
        P = np.stack([p.reshape(-1, 60) for p in probs], 0)
        return Z, P

    return score, models


def simplex(K, step=10):
    for c in itertools.product(range(step + 1), repeat=K - 1):
        if sum(c) <= step:
            yield np.array(list(c) + [step - sum(c)]) / step


def opt_weights(Z, y):
    best, bw = -1.0, np.zeros(Z.shape[0])
    yy = y.reshape(-1)
    for w in simplex(Z.shape[0]):
        s = np.tensordot(w, Z, 1).reshape(-1)
        a = roc_auc_score(yy, s)
        if a > best:
            best, bw = a, w
    return bw, best


def hits_topk(S, ts, k=6):
    top = np.argsort(-S, axis=1, kind="stable")[:, :k]
    return np.array([X[t, top[j]].sum() for j, t in enumerate(ts)]), top


# ============================================================================= 3. BACKTEST
hdr("2. BACKTEST TEMPORAL (treino so com o passado; pesos do ensemble otimizados em validacao interna de 2 anos)")
out("Referencia do acaso (hipergeometrica, 6 de 60): media=0.600 acertos/jogo | P(3)=%.4f%%  P(4)=%.5f%%  P(5)=%.6f%%  P(6)=1/%d"
    % (P_HYP[3] * 100, P_HYP[4] * 100, P_HYP[5] * 100, math.comb(60, 6)))
FOLDS = [2022, 2023, 2024, 2025, 2026]
bt = {}
all_ens_hits = []
vir_rows = []
weights_used = {}
for Y in FOLDS:
    t1 = time.time()
    inner_tr = np.where((years < Y - 2) & (np.arange(T) >= WARM))[0]
    inner_va = np.where((years >= Y - 2) & (years < Y))[0]
    sc_in, _ = fit_models(inner_tr)
    Zva, _ = sc_in(inner_va)
    w, auc_va = opt_weights(Zva, X[inner_va])
    weights_used[Y] = w
    tr = np.where((years < Y) & (np.arange(T) >= WARM))[0]
    te = np.where(years == Y)[0]
    sc, _ = fit_models(tr)
    Zte, Pte = sc(te)
    res = {}
    cand = {c: Zte[i] for i, c in enumerate(COMP)}
    cand["ENSEMBLE"] = np.tensordot(w, Zte, 1)
    for name, S in cand.items():
        h, top = hits_topk(S, te)
        auc = roc_auc_score(X[te].reshape(-1), S.reshape(-1))
        res[name] = dict(media=h.mean(), n3=int((h == 3).sum()), n4=int((h == 4).sum()), n5=int((h == 5).sum()),
                         n6=int((h == 6).sum()), auc=auc, hits=h)
    # acaso: monte carlo de 20000 apostadores aleatorios nos mesmos concursos
    simh = rng.hypergeometric(6, 54, 6, size=(20000, len(te))).mean(1)
    for name in res:
        res[name]["pct_acaso"] = float((simh < res[name]["media"]).mean() * 100)
    bt[Y] = res
    all_ens_hits.append(res["ENSEMBLE"]["hits"])
    N = len(te)
    out(f"\n--- Treino ate {Y-1} -> Teste {Y}  ({N} concursos, #{rows[te[0]]['concurso']}-#{rows[te[-1]]['concurso']})  [{time.time()-t1:.0f}s]")
    out(f"    pesos ensemble (otimizados em {Y-2}-{Y-1}, AUC val={auc_va:.4f}): " + ", ".join(f"{c}={x:.1f}" for c, x in zip(COMP, w)))
    out(f"    {'modelo':<15}{'media':>7}{'  3ac':>6}{'  4ac':>6}{'  5ac':>6}{'  AUC':>8}{'  percentil vs acaso':>22}")
    out(f"    {'ACASO esperado':<15}{0.6:>7.3f}{N*P_HYP[3]:>6.1f}{N*P_HYP[4]:>6.2f}{N*P_HYP[5]:>6.3f}{0.5:>8.3f}{'50':>22}")
    for name, r in res.items():
        out(f"    {name:<15}{r['media']:>7.3f}{r['n3']:>6}{r['n4']:>6}{r['n5']:>6}{r['auc']:>8.4f}{r['pct_acaso']:>21.0f}%")
    vt = [t for t in te if is_vir[t]]
    for t in vt:
        j = list(te).index(t)
        S = cand["ENSEMBLE"][j]
        o = np.argsort(-S, kind="stable")
        top6 = sorted(NUM[o[:6]])
        rk = {NUM[o[i]]: i + 1 for i in range(60)}
        real = rows[t]["dezenas"]
        h6 = len(set(top6) & set(real))
        h15 = len(set(NUM[o[:15]]) & set(real))
        vir_rows.append((Y, real, top6, h6, h15, [rk[n] for n in real]))
        out(f"    VIRADA {Y}: sorteio {' '.join(f'{n:02d}' for n in real)} | top-6 do modelo {' '.join(f'{n:02d}' for n in top6)} -> {h6} acerto(s); top-15: {h15} (esperado 1.5); posicoes no ranking das sorteadas: {[rk[n] for n in real]}")

H = np.concatenate(all_ens_hits)
N = len(H)
z = (H.sum() - 0.6 * N) / math.sqrt(VAR_HYP * N)
hdr(f"RESUMO DO BACKTEST (ENSEMBLE, {N} concursos {FOLDS[0]}-{FOLDS[-1]})")
out(f"Media de acertos/jogo: {H.mean():.4f} (acaso 0.6000) | z={z:+.2f} | p bicaudal={2*stats.norm.sf(abs(z)):.3f}")
out(f"Distribuicao de acertos: " + "  ".join(f"{k}:{int((H==k).sum())} (esp {N*P_HYP[k]:.1f})" for k in range(7)))
for name in COMP + ["ENSEMBLE"]:
    hh = np.concatenate([bt[Y][name]["hits"] for Y in FOLDS])
    zz = (hh.sum() - 0.6 * len(hh)) / math.sqrt(VAR_HYP * len(hh))
    aa = np.mean([bt[Y][name]["auc"] for Y in FOLDS])
    out(f"  {name:<15} media={hh.mean():.4f}  z={zz:+.2f}  AUC medio={aa:.4f}  3ac={int((hh==3).sum())} 4ac={int((hh==4).sum())} 5ac={int((hh==5).sum())}")
vir_h = [v[3] for v in vir_rows]
out(f"Viradas testadas: acertos top-6 = {vir_h} (media {np.mean(vir_h):.2f}; acaso 0.60)")

# ============================================================================= 4. MODELO FINAL -> VIRADA 2026
hdr("3. MODELO FINAL (treino com TODO o historico) -> MEGA DA VIRADA 2026")
inner_tr = np.where((years < 2025) & (np.arange(T) >= WARM))[0]
inner_va = np.where(years >= 2025)[0]
sc_in, _ = fit_models(inner_tr)
Zva, _ = sc_in(inner_va)
w_fin, auc_fin = opt_weights(Zva, X[inner_va])
out("Pesos otimizados so em 2025-2026: " + ", ".join(f"{c}={x:.1f}" for c, x in zip(COMP, w_fin)) + f"  (AUC val={auc_fin:.4f})")
w_last = w_fin
w_fin = np.mean([weights_used[Y] for Y in FOLDS] + [w_last], 0)
out("PESOS FINAIS = media dos 6 vetores de pesos validados (estabiliza a escolha): " + ", ".join(f"{c}={x:.2f}" for c, x in zip(COMP, w_fin)))
tr = np.where(np.arange(T) >= WARM)[0]
sc, models = fit_models(tr)
Zf, Pf = sc(np.array([T]))  # linha T = proximo concurso (marcado como Virada)
Zf = Zf[:, 0, :]
Pf = Pf[:, 0, :]
ens = np.tensordot(w_fin, Zf, 1)
prob = Pf.mean(0)
prob = prob / prob.sum() * 6  # normaliza: soma das probabilidades = 6 dezenas sorteadas
score100 = (ens - ens.min()) / (ens.max() - ens.min()) * 100
rank = np.argsort(-ens, kind="stable")
Ff = F[T]
out(f"{'pos':>3} {'dez':>3} {'score':>6} {'z_ens':>6} {'P(modelo)':>9} {'f100':>5} {'f500':>5} {'atraso':>6} {'virada':>6}  componentes z: " + " ".join(c[:6] for c in COMP))
for p, i in enumerate(rank[:30], 1):
    out(f"{p:>3} {NUM[i]:>3} {score100[i]:>6.1f} {ens[i]:>+6.2f} {prob[i]*100:>8.2f}% {Ff[i,fi['f100']]*100:>5.0f} {Ff[i,fi['f500']]*500:>5.0f} {Ff[i,fi['atraso']]:>6.0f} {int(vc[i]):>6}  "
        + " ".join(f"{Zf[k,i]:+.2f}" for k in range(len(COMP))))
out(f"Probabilidade do modelo: maior={prob.max()*100:.2f}%  menor={prob.min()*100:.2f}%  (acaso puro = 10.00% para cada dezena)")
gb = models[3]
out("RF - importancia das features:", "  ".join(f"{FEATS[i]}={v:.3f}" for i, v in sorted(enumerate(models[2].feature_importances_), key=lambda x: -x[1])[:8]))
lr = models[0][-1].coef_[0]
out("Regressao FREQ+ATRASO - coeficientes padronizados:", "  ".join(f"{FEATS[c]}={lr[j]:+.3f}" for j, c in enumerate(FD_COLS)))

# ============================================================================= 5. JOGOS
hdr("4. JOGOS")
top30 = rank[:30]
combos = np.array(list(itertools.combinations(top30, 6)), dtype=np.int16)  # indices 0..59
pairs_idx = list(itertools.combinations(range(6), 2))
pz_lift = pz_all  # z do par no historico completo
s_num = ens[combos].sum(1)
s_pair = np.mean([pz_lift[combos[:, a], combos[:, b]] for a, b in pairs_idx], 0)
LAMBDA = 1.0
S = s_num + LAMBDA * s_pair
nums = combos + 1
csum = nums.sum(1)
cev = (nums % 2 == 0).sum(1)
ok = (csum >= SUM_LO) & (csum <= SUM_HI) & (cev >= 1) & (cev <= 5)
order = np.argsort(-S, kind="stable")
SMAX = S[order[0]]
out(f"Combinacoes avaliadas: {len(combos):,} (todas as C(30,6) do top-30) | score = soma z_ens + {LAMBDA}*media z_pares")
out(f"Filtro minimo dos 10 jogos: soma em [{SUM_LO:.0f},{SUM_HI:.0f}] (p5-p95 historico), nao 6 pares/6 impares; sobreposicao max 4 dezenas entre jogos")


def describe(ci):
    g = sorted(int(n) for n in nums[ci])
    gi = [n - 1 for n in g]
    strong = sorted(g, key=lambda n: -ens[n - 1])[:3]
    prs = sorted(((float(pz_all[a, b]), int(C[a, b]), a + 1, b + 1) for a, b in itertools.combinations(gi, 2)), reverse=True)[:3]
    vprs = [(a + 1, b + 1, int(Cv[a, b])) for a, b in itertools.combinations(gi, 2) if Cv[a, b] >= 1]
    return dict(dezenas=g, score=float(S[ci]), score_rel=float(S[ci] / SMAX * 100), soma=int(sum(g)),
                pares=int(sum(n % 2 == 0 for n in g)), baixas=int(sum(n <= 30 for n in g)),
                fortes=strong, pares_cooc=[(a, b, int(c), round(float(zz), 2)) for zz, c, a, b in prs],
                pares_virada=vprs, s_num=float(s_num[ci]), s_pair=float(s_pair[ci]),
                vir_hits=int(sum(vc[n - 1] for n in g)))


chosen = []
for ci in order:
    if not ok[ci]:
        continue
    st = set(nums[ci])
    if all(len(st & set(nums[c])) <= 4 for c in chosen):
        chosen.append(ci)
    if len(chosen) == 10:
        break
games10 = [describe(c) for c in chosen]
games5 = [describe(c) for c in order[:5]]


def print_game(k, g):
    out(f"J{k:02d}: {' '.join(f'{n:02d}' for n in g['dezenas'])} | score={g['score']:.3f} ({g['score_rel']:.1f}% do maximo) | soma={g['soma']} pares={g['pares']} baixas={g['baixas']}")
    out(f"      fortes: {g['fortes']} | top pares (dezenas, vezes juntas, z): {g['pares_cooc']} | pares que ja sairam juntos na Virada: {g['pares_virada']}")
    out(f"      parcela dezenas={g['s_num']:.3f} parcela pares={g['s_pair']:.3f} | aparicoes somadas em Viradas={g['vir_hits']}")


out("\n>> 10 JOGOS DE MAIOR SCORE (com filtro minimo):")
for k, g in enumerate(games10, 1):
    print_game(k, g)
out("\n>> 5 JOGOS EXTREMOS (sem filtro, score maximo bruto):")
for k, g in enumerate(games5, 1):
    print_game(k, g)
top8 = [int(NUM[i]) for i in rank[:8]]
out("\n>> 8 DEZENAS-CHAVE:", " ".join(f"{n:02d}" for n in top8))

# backtest do proprio gerador de jogos (jogo #1 escolhido do mesmo jeito em cada fold) ja esta implicito no top-6

json.dump(dict(
    base=dict(concursos=T, ultimo=rows[-1]["concurso"], data_ultimo=rows[-1]["data"]),
    ranking30=[dict(pos=p, dezena=int(NUM[i]), score=round(float(score100[i]), 1), z=round(float(ens[i]), 3),
                    prob=round(float(prob[i]) * 100, 3)) for p, i in enumerate(rank[:30], 1)],
    jogos10=games10, jogos5=games5, top8=top8,
    pesos_finais=dict(zip(COMP, map(float, w_fin))),
    backtest={Y: {k: {kk: (float(vv) if not isinstance(vv, np.ndarray) else None) for kk, vv in v.items()} for k, v in r.items()} for Y, r in bt.items()},
    viradas_testadas=[dict(ano=int(a), real=r, top6=[int(x) for x in t6], acertos=h, acertos_top15=h15, posicoes=[int(x) for x in pos]) for a, r, t6, h, h15, pos in vir_rows],
), open(os.path.join(OUTDIR, "resultado.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
open(os.path.join(OUTDIR, "relatorio.txt"), "w", encoding="utf-8").write(buf.getvalue())
print("\n[ok] resultados/relatorio.txt e resultados/resultado.json gravados")
