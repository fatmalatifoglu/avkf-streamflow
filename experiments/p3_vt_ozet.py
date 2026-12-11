# -*- coding: utf-8 -*-
"""AVKF gurultu parametresi adaylarinin ozeti: profil olabilirlik (dNLL), dogrulama olcutu, Ridge test RMSE (duyarlilik), secilen aday.
Cikti: tablo_avkf_parametre_duyarlilik.csv ve ozet_avkf_parametre_duyarlilik.txt"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_analiz_set as S  # noqa: E402

VT = S.OUT / "vt"
CANDS = ["ML", "R=1e-5", "R=1e-4", "R=1e-3", "R=1e-2", "qs=1e-5", "qs=1e-7", "qs=1e-9"]


def main():
    rows, L = [], []
    L.append("AVKF gurultu parametreleri: 8 aday. ML = gonderilen (kisitsiz ML, R >= 1e-8). R=...: R sabit, kalanlar kosullu ML (profil olabilirlik).")
    L.append("qs=...: egim gurultusu sabit (trend bant genisligi kisiti), kalanlar kosullu ML. dNLL = adayin eksi log-olabilirligi - ML'inki (pozitif = daha kotu uyum).")
    L.append("dogr = Ridge(alpha=10) dogrulama ln Q RMSE, h = 1, 3, 7 ortalamasi (secim olcutu). test = Ridge test RMSE'sinin ML adayina gore % farki, h ortalamasi")
    L.append("(yalniz duyarlilik icin; secimde kullanilmadi).")
    L.append("")
    agg = {c: dict(dval=[], dtest=[], dnll=[]) for c in CANDS}
    chosen_n = {c: 0 for c in CANDS}
    for tag, Sd in S.SETS.items():
        for sid in Sd["sites"]:
            f = VT / tag / f"sec_{sid}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            R = {r["cand"]: r for r in d["rows"]}
            ml = R["ML"]
            chosen_n[d["chosen"]] += 1
            L.append(f"[{tag}] {S.NAMES[sid]} ({sid}): secilen = {d['chosen']}")
            for c in CANDS:
                r = R[c]
                dval = 100 * (r["val_score"] / ml["val_score"] - 1)
                dtest = float(np.mean([100 * (r["ridge_test_rmse"][str(h)] / ml["ridge_test_rmse"][str(h)] - 1) for h in S.HZ]))
                agg[c]["dval"].append(dval); agg[c]["dtest"].append(dtest); agg[c]["dnll"].append(r["dnll"])
                sd = r["comp_sd"]
                L.append(f"   {c:8s} dNLL {r['dnll']:+9.1f}  R {r['R']:.1e}  q_slope {r['q_slope']:.1e}  q_u {r['q_u']:.1e}  q_env {r['q_env'][0]:.1e}/{r['q_env'][1]:.1e}  "
                         f"phi {r['phi']:.2f} rho {r['rho']:.2f} | dogr {r['val_score']:.5f} ({dval:+.2f} %)  test {dtest:+.2f} %{'   <== secilen' if c == d['chosen'] else ''}")
                rows.append(dict(set=tag, site=sid, station=S.NAMES[sid], candidate=c, chosen=int(c == d["chosen"]), nll=r["nll"], dNLL_vs_ML=r["dnll"],
                                 R=r["R"], q_slope=r["q_slope"], q_u=r["q_u"], q_env_annual=r["q_env"][0], q_env_semiannual=r["q_env"][1], phi=r["phi"], rho=r["rho"],
                                 sd_level=sd[0], sd_annual=sd[1], sd_semiannual=sd[2], sd_residual=sd[3],
                                 val_score=r["val_score"], val_change_pct=dval,
                                 ridge_test_rmse_h1=r["ridge_test_rmse"]["1"], ridge_test_rmse_h3=r["ridge_test_rmse"]["3"], ridge_test_rmse_h7=r["ridge_test_rmse"]["7"],
                                 ridge_test_change_pct=dtest))
            L.append("")
    n = sum(chosen_n.values())
    L.append(f"OZET ({n} istasyon-kume): aday | secilme sayisi | dogrulama olcutu farki medyan [min, max] % | Ridge test farki medyan [min, max] % | dNLL medyan")
    for c in CANDS:
        a = agg[c]
        if not a["dval"]:
            continue
        L.append(f"   {c:8s} {chosen_n[c]:2d}/{n}   dogr {np.median(a['dval']):+6.2f} [{min(a['dval']):+6.2f}, {max(a['dval']):+6.2f}]   "
                 f"test {np.median(a['dtest']):+6.2f} [{min(a['dtest']):+6.2f}, {max(a['dtest']):+6.2f}]   dNLL {np.median(a['dnll']):+9.1f}")
    txt = "\n".join(L)
    (S.OUT / "ozet_avkf_parametre_duyarlilik.txt").write_text(txt, encoding="utf-8")
    if rows:
        with open(S.OUT / "tablo_avkf_parametre_duyarlilik.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(txt[-3500:])


if __name__ == "__main__":
    main()
