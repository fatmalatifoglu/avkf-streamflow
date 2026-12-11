# -*- coding: utf-8 -*-
"""AVKF+Raw kontrolunun ozeti: secilen AVKF surumune (AVKF+SS-c), ham gecikmeye ve pencereli ayristirmalara gore."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_analiz_set as S  # noqa: E402

OUT = S.OUT
PAIRS = [("AVKF+Raw", "AVKF+SS-c"), ("AVKF+Raw", "Raw"), ("AVKF+SS-c", "Raw"), ("AVKF+Raw", "HarmReg"), ("AVKF+Raw", "EMD"), ("AVKF+Raw", "VMD"), ("AVKF+Raw", "VKF")]


def main():
    allc, L, rows = [], [], []
    for tag, Sd in S.SETS.items():
        cases = S.load_cases(tag, with_vt=False)
        for c in cases:
            f = (OUT if tag == "ana" else OUT / tag) / f"preds_plusraw_{c['site']}.npz"
            c["AVKF+Raw"] = np.load(f, allow_pickle=True)[f"pred_h{c['h']}_AVKF+Raw-{c['lrn']}"]
            rows.append(dict(set=tag, site=c["site"], station=S.NAMES[c["site"]], horizon=c["h"], learner=c["lrn"],
                             RMSE_Raw=S.rm(c, "Raw"), RMSE_AVKF=S.rm(c, "AVKF+SS-c"), RMSE_AVKF_plus_Raw=S.rm(c, "AVKF+Raw"),
                             pct_vs_AVKF=100 * (S.rm(c, "AVKF+Raw") / S.rm(c, "AVKF+SS-c") - 1), pct_vs_Raw=100 * (S.rm(c, "AVKF+Raw") / S.rm(c, "Raw") - 1)))
        allc += cases
        L.append(f"=== {Sd['label']}: {len(cases)} vaka ===")
        L.append(S.HDR)
        L += [S.line(a, b, S.compare(cases, a, b)) for a, b in PAIRS]
        L.append("")
    L.append(f"=== Uc kume birlikte: {len(allc)} vaka ===")
    L.append(S.HDR)
    L += [S.line(a, b, S.compare(allc, a, b)) for a, b in PAIRS]
    conf = [c for c in allc if c["set"] != "ana"]
    L.append("")
    L.append(f"=== Onay kumeleri (kaydir + yeni): {len(conf)} vaka ===")
    L.append(S.HDR)
    L += [S.line(a, b, S.compare(conf, a, b)) for a, b in PAIRS]
    txt = "\n".join(L)
    (OUT / "ozet_avkf_plus_raw.txt").write_text(txt, encoding="utf-8")
    with open(OUT / "tablo_avkf_plus_raw.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(txt)


if __name__ == "__main__":
    main()
