# -*- coding: utf-8 -*-
r"""
Sekiz havza icin gunluk havza-ortalamasi yagis (ve sicaklik) indirir. Kaynak: Daymet V4 (ORNL DAAC), 1 km, 1980'den bugune, anahtar gerektirmez.
Havza siniri USGS NLDI servisinden alinir; sinirin icine duzenli aralikli 12-30 nokta yerlestirilir; her nokta icin Daymet tek-piksel
servisi cagrilir; noktalarin ortalamasi havza ortalamasi olarak yazilir.

Calistirma (internet gerekir, yaklasik 10-25 dakika):   python yagis_indir.py      ya da calistir_yagis_indir.bat
Cikti:  yagis\yagis_<istasyon>.csv   (date, prcp_mm, tmax_c, tmin_c, n_points)   ->  bu 8 dosyayi zip'leyip gonderin
        yagis\noktalar_<istasyon>.csv (kullanilan noktalar), yagis\_onbellek\ (yarida kalirsa kaldigi yerden devam eder)
Gerekli: yalniz numpy. Bir istasyon hata verirse digerleri devam eder; ekrandaki hata satirini bana iletin.
"""
import csv
import datetime as dt
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "yagis"
CACHE = OUT / "_onbellek"
SITES = [("01554000", "Susquehanna"), ("06191500", "Yellowstone"), ("13317000", "Salmon"), ("06934500", "Missouri"), ("02177000", "Chattooga"),
         ("01646500", "Potomac"), ("03451500", "French Broad"), ("12134500", "Skykomish")]
NLDI = ["https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{sid}/basin?f=json",
        "https://labs.waterdata.usgs.gov/api/nldi/linked-data/nwissite/USGS-{sid}/basin?f=json"]
DAYMET = "https://daymet.ornl.gov/single-pixel/api/data?lat={lat:.4f}&lon={lon:.4f}&vars=prcp,tmax,tmin"
N_MIN, N_MAX = 12, 30


def fetch(url, tries=4, timeout=180):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script; streamflow forecasting)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 + 5 * k)
    raise RuntimeError(f"indirilemedi: {url} ({last})")


def ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def basin_ring(sid):
    """Havza sinirinin dis halkasi, [lon, lat] dizisi. yagis/havza_<id>.geojson varsa o kullanilir."""
    local = OUT / f"havza_{sid}.geojson"
    if local.exists():
        js = json.loads(local.read_text(encoding="utf-8"))
    else:
        js, err = None, None
        for u in NLDI:
            try:
                js = json.loads(fetch(u.format(sid=sid)))
                break
            except Exception as e:  # noqa: BLE001
                err = e
        if js is None:
            raise RuntimeError(f"havza siniri alinamadi ({err})")
        local.write_text(json.dumps(js), encoding="utf-8")
    geom = js["features"][0]["geometry"] if "features" in js else js.get("geometry", js)
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    rings = [np.asarray(p[0], dtype=float)[:, :2] for p in polys]
    return max(rings, key=ring_area)


def inside(ring, px, py):
    x, y = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    res = np.zeros(px.shape, dtype=bool)
    for a, b, c, d in zip(x, y, x2, y2):
        if b == d:
            continue
        cond = ((b > py) != (d > py)) & (px < (c - a) * (py - b) / (d - b) + a)
        res ^= cond
    return res


def sample_points(ring):
    x0, x1, y0, y1 = ring[:, 0].min(), ring[:, 0].max(), ring[:, 1].min(), ring[:, 1].max()
    s = max(np.sqrt((x1 - x0) * (y1 - y0) / 40.0), 0.01)
    best = None
    for _ in range(40):
        gx, gy = np.meshgrid(np.arange(x0 + s / 2, x1, s), np.arange(y0 + s / 2, y1, s))
        px, py = gx.ravel(), gy.ravel()
        m = inside(ring, px, py)
        pts = np.column_stack([px[m], py[m]])
        if best is None or abs(len(pts) - 20) < abs(len(best) - 20):
            best = pts
        if len(pts) < N_MIN:
            s *= 0.85
        elif len(pts) > N_MAX:
            s *= 1.12
        else:
            return pts
    if best is None or len(best) == 0:
        best = np.array([[ring[:, 0].mean(), ring[:, 1].mean()]])
    return best[:N_MAX]


def parse_daymet(text):
    lines = text.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.lower().replace(" ", "").startswith("year,yday"))
    hdr = [h.strip().lower() for h in lines[k].split(",")]
    col = {name: next(i for i, h in enumerate(hdr) if h.startswith(name)) for name in ("year", "yday", "prcp", "tmax", "tmin")}
    out = {}
    for ln in lines[k + 1:]:
        p = ln.split(",")
        if len(p) < len(hdr):
            continue
        d = dt.date(int(float(p[col["year"]])), 1, 1) + dt.timedelta(days=int(float(p[col["yday"]])) - 1)
        out[d] = (float(p[col["prcp"]]), float(p[col["tmax"]]), float(p[col["tmin"]]))
    return out


def point_series(lon, lat):
    f = CACHE / f"daymet_{lat:.4f}_{lon:.4f}.csv"
    if f.exists() and f.stat().st_size > 1000:
        text = f.read_text(encoding="utf-8")
    else:
        text = fetch(DAYMET.format(lat=lat, lon=lon))
        if "year" not in text.lower():
            raise RuntimeError(f"beklenmeyen Daymet yaniti ({lat:.3f}, {lon:.3f}): {text[:120]!r}")
        f.write_text(text, encoding="utf-8")
    return parse_daymet(text)


def run_site(sid, name):
    ring = basin_ring(sid)
    pts = sample_points(ring)
    print(f"[{name} {sid}] havza siniri {len(ring)} kose, {len(pts)} ornek nokta", flush=True)
    series = []
    for i, (lon, lat) in enumerate(pts, 1):
        try:
            series.append(point_series(lon, lat))
            print(f"   nokta {i}/{len(pts)} ({lat:.3f}, {lon:.3f}) tamam", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"   nokta {i}/{len(pts)} ATLANDI: {e}", flush=True)
        time.sleep(0.5)
    if not series:
        raise RuntimeError("hicbir nokta indirilemedi")
    d0 = min(min(s) for s in series)
    d1 = max(max(s) for s in series)
    days = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
    rows, prev = [], None
    for d in days:
        vals = [s[d] for s in series if d in s]
        if vals:
            a = np.mean(np.asarray(vals), axis=0)
            prev = (float(a[0]), float(a[1]), float(a[2]), len(vals))
        # Daymet artik yillarda 31 Aralik'i vermez: onceki gunun degeri yazilir (n_points = 0 ile isaretlenir)
        rows.append((d.isoformat(),) + (prev if vals else (prev[0], prev[1], prev[2], 0)))
    with open(OUT / f"yagis_{sid}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "prcp_mm", "tmax_c", "tmin_c", "n_points"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.2f}", f"{r[3]:.2f}", r[4]])
    with open(OUT / f"noktalar_{sid}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["lon", "lat"])
        w.writerows([[f"{a:.4f}", f"{b:.4f}"] for a, b in pts])
    pr = np.array([r[1] for r in rows])
    print(f"[{name} {sid}] yazildi: {rows[0][0]} .. {rows[-1][0]}, {len(rows)} gun, yillik ortalama yagis {pr.mean() * 365.25:.0f} mm, {len(series)} nokta", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    bad = []
    for sid, name in SITES:
        try:
            run_site(sid, name)
        except Exception as e:  # noqa: BLE001
            bad.append((sid, name, str(e)))
            print(f"[{name} {sid}] HATA: {e}", flush=True)
    print("\nBITTI." + ("" if not bad else "  Hata veren istasyonlar: " + "; ".join(f"{n} {s}: {m}" for s, n, m in bad)))
    print("Gonderilecek dosyalar:", OUT / "yagis_*.csv")


if __name__ == "__main__":
    main()
