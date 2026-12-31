"""Baixa todo o historico da Mega-Sena da API publica da Caixa -> data/megasena.json"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://servicebus2.caixa.gov.br/portaldeloterias/api/megasena/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "megasena.json")
HDR = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def get(url, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"falhou: {url}")


def slim(d):
    return {
        "concurso": d["numero"],
        "data": d["dataApuracao"],
        "dezenas": sorted(int(x) for x in d["listaDezenas"]),
        "ordem": [int(x) for x in (d.get("dezenasSorteadasOrdemSorteio") or [])],
        "especial": d.get("indicadorConcursoEspecial"),
        "ganhadores6": (d.get("listaRateioPremio") or [{}])[0].get("numeroDeGanhadores"),
    }


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    have = {}
    if os.path.exists(OUT):
        have = {r["concurso"]: r for r in json.load(open(OUT, encoding="utf-8"))}
    last = get(BASE)["numero"]
    todo = [n for n in range(1, last + 1) if n not in have]
    print(f"ultimo={last} faltam={len(todo)}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(get, BASE + str(n)): n for n in todo}
        for f in as_completed(futs):
            n = futs[f]
            try:
                have[n] = slim(f.result())
            except Exception as e:
                print("ERRO", n, e, flush=True)
            done += 1
            if done % 250 == 0:
                print(done, flush=True)
                json.dump(sorted(have.values(), key=lambda r: r["concurso"]), open(OUT, "w", encoding="utf-8"))
    rows = sorted(have.values(), key=lambda r: r["concurso"])
    json.dump(rows, open(OUT, "w", encoding="utf-8"))
    print("total", len(rows), "faltando", [n for n in range(1, last + 1) if n not in have])


if __name__ == "__main__":
    main()
