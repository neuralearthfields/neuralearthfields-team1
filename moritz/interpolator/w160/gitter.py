"""Welt-Schüler als mehrstufiges Gitter (Instant-NGP-artig, 2D) + kleines MLP, trainiert auf den 160-m-Lehrer-Labels
(w160/labels.npy, Lon/Lat-Raster) und den echten 5-km-Labels. Eingang (lon, lat) in Grad wie in der Abgabe.
Stufen N = n0·2^l Zellen je 360°; grobe Stufen dicht, feine über Hash (T Zeilen). Laufzeit über --stunden (Lernrate folgt der Zeit).
Aufruf (aus <WS nef>/emb, uv): python w160/gitter.py --name g1 --stunden 4.0"""
import argparse, json, math, os, time, numpy as np, torch, torch.nn as nn
ap = argparse.ArgumentParser()
for k, v in dict(stufen=15, n0=16, F=2, log2T=25, breite=128, batch=1 << 19, anteil_echt=0.125, lr=1e-2, lr_mlp=2e-3,
                 stunden=4.0, bericht=1500, seed=0, nkach=0).items():
    ap.add_argument("--" + k, type=type(v), default=v)
ap.add_argument("--name", default="g1"); ap.add_argument("--art", default="hash", choices=["hash", "mlp"])
ap.add_argument("--flaeche", type=int, default=0)  # 1: x = (lon·cos(lat) + 180)/360 (flächentreu, weniger leere Zellen)
ap.add_argument("--gew_nur_cos", type=int, default=0)
ap.add_argument("--lon_min", type=float, default=-180.0); ap.add_argument("--lon_max", type=float, default=180.0)  # Region (Experte)
ap.add_argument("--rand", type=float, default=0.5)  # Überlappung beim Training in Grad
ap.add_argument("--schwer", type=float, default=0.0)  # >0: Kacheln zusätzlich nach Mischung gewichten: w·((1−Reinheit) + schwer_min)
ap.add_argument("--schwer_min", type=float, default=0.1)  # 1: Kacheln nur nach Fläche ziehen (nicht nach Füllgrad)
ap.add_argument("--mlp_breite", type=int, default=2048); ap.add_argument("--mlp_tiefe", type=int, default=6)
ap.add_argument("--nfreq", type=int, default=512); ap.add_argument("--lmin_km", type=float, default=0.3); ap.add_argument("--lmax_km", type=float, default=8000.0)
P1, P2 = 73856093, 19349663
class Gitter(nn.Module):
    def __init__(self, stufen, n0, F, log2T, breite, halb=False, flaeche=False):
        super().__init__(); self.meta = []; T = 1 << log2T; tabs = []; self.halb = halb; self.flaeche = flaeche
        for l in range(stufen):
            N = n0 << l; dicht = (N + 1) * (N // 2 + 1) <= 1.01 * T; rows = (N + 1) * (N // 2 + 1) if dicht else T
            self.meta.append((N, dicht, rows)); tabs.append(nn.Parameter(torch.empty(rows, F).uniform_(-1e-4, 1e-4)))
        self.tabs = nn.ParameterList(tabs); self.skalen = None  # bei int8-Export: Liste von Skalen je Tabelle
        self.mlp = nn.Sequential(nn.Linear(stufen * F, breite), nn.ReLU(), nn.Linear(breite, breite), nn.ReLU(), nn.Linear(breite, 11))
    def forward(self, coords):
        lon = coords[:, 0] * torch.cos(coords[:, 1] * (math.pi / 180.0)) if self.flaeche else coords[:, 0]
        x = ((lon + 180.0) / 360.0).clamp(0.0, 0.9999999); y = ((coords[:, 1] + 90.0) / 360.0).clamp(0.0, 0.4999999)
        feats = []
        for l, ((N, dicht, rows), tab) in enumerate(zip(self.meta, self.tabs)):
            sx, sy = x * N, y * N; fx, fy = sx.floor(), sy.floor()
            wx, wy = (sx - fx).unsqueeze(1), (sy - fy).unsqueeze(1); ix, iy = fx.long(), fy.long(); f = 0
            for dx in (0, 1):
                for dy in (0, 1):
                    jx, jy = ix + dx, iy + dy
                    row = jy * (N + 1) + jx if dicht else (jx * P1 + jy * P2) % rows
                    w = (wx if dx else 1 - wx) * (wy if dy else 1 - wy); t = tab[row]
                    if self.skalen is not None: t = t.float() * self.skalen[l]
                    elif self.halb: t = t.float()
                    f = f + w * t
            feats.append(f)
        return self.mlp(torch.cat(feats, 1))
class Fourier(nn.Module):
    """Reines MLP: xyz auf der Einheitskugel -> feste Fourier-Merkmale (Richtungen zufällig, Wellenlängen geometrisch von lmax bis lmin)
    -> ReLU-MLP. Keine Tabelle: die Merkmale sind eine feste lineare Projektion + sin/cos."""
    def __init__(self, nfreq, lmin_km, lmax_km, breite, tiefe, seed=0):
        super().__init__(); g = torch.Generator().manual_seed(seed)
        d = torch.randn(nfreq, 3, generator=g); d = d / d.norm(dim=1, keepdim=True)
        lam = torch.exp(torch.linspace(math.log(lmax_km), math.log(lmin_km), nfreq)) / 6371.0  # in Kugelradien
        self.register_buffer("B", (d * (2 * math.pi / lam)[:, None]).T.contiguous())  # (3, nfreq)
        dims = [3 + 2 * nfreq] + [breite] * tiefe; L = []
        for i in range(tiefe): L += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*L, nn.Linear(breite, 11))
    def forward(self, coords):
        r = coords.double() * (math.pi / 180.0); lo, la = r[:, 0:1], r[:, 1:2]
        p = torch.cat([la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()], 1)
        z = p @ self.B.double()  # in float64: Phasen bis ~1e5 rad
        z = torch.remainder(z, 2 * math.pi).float()
        return self.mlp(torch.cat([p.float(), z.sin(), z.cos()], 1))
if __name__ == "__main__":
    a = ap.parse_args(); torch.manual_seed(a.seed); dev = "cuda"; t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    R = 262144; ZE = 360.0 / R; K = 256
    key = np.load("w160/labels_key.npy"); nval = np.load("w160/labels_n.npy"); L = np.load("w160/labels.npy", mmap_mode="r")
    if a.nkach: key, nval, L = key[:a.nkach], nval[:a.nkach], L[:a.nkach]
    Lg = torch.empty((len(key), K, K), dtype=torch.uint8, device=dev)
    for i in range(0, len(key), 8192): Lg[i:i + 8192] = torch.from_numpy(np.ascontiguousarray(L[i:i + 8192])).to(dev)
    cy = torch.tensor(key[:, 0], device=dev, dtype=torch.float64); cx = torch.tensor(key[:, 1], device=dev, dtype=torch.float64)
    latm = (key[:, 0] + 0.5) * K * ZE - 90; gew = torch.tensor(nval * np.cos(np.deg2rad(latm)), device=dev, dtype=torch.float32)
    lonm = (key[:, 1] + 0.5) * K * ZE - 180
    inreg = (lonm >= a.lon_min) & (lonm < a.lon_max); intr = (lonm >= a.lon_min - a.rand) & (lonm < a.lon_max + a.rand)
    gew_q = gew * torch.tensor(inreg, device=dev, dtype=torch.float32)  # Prüfstichprobe: alte Gewichte, nur Region
    if a.gew_nur_cos: gew = torch.tensor(np.cos(np.deg2rad(latm)) * (nval > 0), device=dev, dtype=torch.float32)
    gew = gew * torch.tensor(intr, device=dev, dtype=torch.float32)
    if a.schwer > 0:  # Reinheit je Kachel = Anteil der häufigsten Klasse (aus den Lehrer-Labels)
        rein = torch.empty(len(key), device=dev)
        for i in range(0, len(key), 512):
            lab = Lg[i:i + 512].reshape(-1, K * K).long().clamp(max=11); cnt = torch.zeros(len(lab), 12, device=dev)
            cnt.scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float32)); cnt = cnt[:, :11]
            rein[i:i + 512] = cnt.max(1).values / cnt.sum(1).clamp(min=1)
        gew = gew * ((1 - rein) + a.schwer_min) ** a.schwer
        print("Gewichtung nach Mischung: Reinheit Median %.2f, Anteil Kacheln mit Reinheit > 0,95: %.2f" % (rein.median(), (rein > 0.95).float().mean()), flush=True)
    print("Region %.1f..%.1f: Kacheln %d (Training mit Rand %d)" % (a.lon_min, a.lon_max, inreg.sum(), intr.sum()), flush=True)
    tr = np.load("../data/train_5km.npz"); Xe = torch.tensor(np.c_[tr["lon"], tr["lat"]].astype(np.float32), device=dev); Ye = torch.tensor(tr["y"].astype(np.int64), device=dev)
    import pyarrow.parquet as pq, pyarrow.compute as pc
    C = np.array([10,20,30,40,50,60,70,80,90,95,100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
    Xo = torch.tensor(np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32), device=dev)
    yo = torch.tensor(np.searchsorted(C, tt["worldcover"].to_numpy()), device=dev)
    te = np.load("../data/test_1km_stichprobe.npz"); n1 = 1000000
    X1 = torch.tensor(np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32), device=dev); y1 = torch.tensor(te["y"][:n1].astype(np.int64), device=dev)
    def reg(X, y):
        k = (X[:, 0] >= a.lon_min) & (X[:, 0] < a.lon_max); return X[k], y[k]
    Xo, yo = reg(Xo, yo); X1, y1 = reg(X1, y1)
    k5 = (Xe[:, 0] >= a.lon_min) & (Xe[:, 0] < a.lon_max); Xe5, Ye5 = Xe[k5][:1000000], Ye[k5][:1000000]
    print("Prüfpunkte in der Region: offiziell %d, 1 km %d" % (len(yo), len(y1)), flush=True)
    m = (Gitter(a.stufen, a.n0, a.F, a.log2T, a.breite, flaeche=bool(a.flaeche)) if a.art == "hash" else Fourier(a.nfreq, a.lmin_km, a.lmax_km, a.mlp_breite, a.mlp_tiefe, a.seed)).to(dev)
    nP = sum(p.numel() for p in m.parameters())
    print(a.name, "Kacheln", len(key), "gültige Zellen %.2f Mrd." % (nval.sum() / 1e9), "Parameter %.1f Mio." % (nP / 1e6), "(fp16 %.0f MB)" % (nP * 2 / 1e6),
          "Art", a.art, "geladen %.0f s" % (time.time() - t0), flush=True)
    gruppen = [{"params": m.tabs.parameters(), "lr": a.lr}, {"params": m.mlp.parameters(), "lr": a.lr_mlp}] if a.art == "hash" else [{"params": m.parameters(), "lr": a.lr_mlp}, {"params": [], "lr": a.lr_mlp}]
    opt = torch.optim.Adam(gruppen, betas=(0.9, 0.99), eps=1e-15, fused=True)
    ne = int(a.batch * a.anteil_echt); npb = a.batch - ne
    @torch.no_grad()
    def acc(X, y): return float(torch.cat([m(X[i:i + (1 << 18)]).argmax(1) for i in range(0, len(X), 1 << 18)]).eq(y).float().mean())
    gq = torch.Generator(device=dev).manual_seed(123); nq = 500000
    qi = torch.multinomial(gew_q, nq, replacement=True, generator=gq); qr = torch.randint(K, (nq,), device=dev, generator=gq); qc = torch.randint(K, (nq,), device=dev, generator=gq)
    ql = Lg[qi, qr, qc].long(); qok = ql != 255
    XQ = torch.stack([(cx[qi] * K + qc + 0.5) * ZE - 180.0, (cy[qi] * K + qr + 0.5) * ZE - 90.0], 1).float()[qok]; YQ = ql[qok]
    idx_e = torch.nonzero((Xe[:, 0] >= a.lon_min - a.rand) & (Xe[:, 0] < a.lon_max + a.rand)).squeeze(1)
    def stapel():
        ci = torch.multinomial(gew, npb, replacement=True); r = torch.randint(K, (npb,), device=dev); c = torch.randint(K, (npb,), device=dev)
        lab = Lg[ci, r, c].long(); ok = lab != 255; u = torch.rand((npb, 2), device=dev, dtype=torch.float64)
        lon = (cx[ci] * K + c + u[:, 0]) * ZE - 180.0; lat = (cy[ci] * K + r + u[:, 1]) * ZE - 90.0
        ie = idx_e[torch.randint(len(idx_e), (ne,), device=dev)]
        return torch.cat([torch.stack([lon, lat], 1).float()[ok], Xe[ie]]), torch.cat([lab[ok], Ye[ie]])
    budget = a.stunden * 3600; s = 0; t1 = time.time(); verlauf = []; lz = 0.0
    while True:
        el = time.time() - t1; fr = min(el / budget, 1.0)
        if fr >= 1.0: break
        fak = min(1.0, (s + 1) / 300) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * fr)))
        opt.param_groups[0]["lr"] = (a.lr if a.art == "hash" else a.lr_mlp) * fak; opt.param_groups[1]["lr"] = a.lr_mlp * fak
        X, Y = stapel(); loss = nn.functional.cross_entropy(m(X), Y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); s += 1
        if s % 50 == 0: lz = 0.9 * lz + 0.1 * loss.item() if lz else loss.item()
        if s in (20, 200): torch.cuda.synchronize(); print("Schritt", s, "%.0f s  (%.3f s/Schritt), Verlust %.3f" % (el, el / s, loss.item()), flush=True)
        if s % a.bericht == 0:
            rep = {"schritt": s, "zeit": round(el), "verlust": round(lz, 4), "offiziell": round(acc(Xo, yo) * 100, 2), "1km": round(acc(X1, y1) * 100, 2), "train5km_1M": round(acc(Xe5, Ye5) * 100, 2), "lehrer_gleich": round(acc(XQ, YQ) * 100, 2)}
            verlauf.append(rep); print(rep, flush=True)
            os.makedirs("w160/modelle", exist_ok=True); torch.save(m.state_dict(), f"w160/modelle/{a.name}.tmp"); os.replace(f"w160/modelle/{a.name}.tmp", f"w160/modelle/{a.name}.pt")
            json.dump(dict(vars(a), verlauf=verlauf), open(f"w160/modelle/{a.name}.json", "w"), indent=1)
    rep = {"schritt": s, "zeit": round(time.time() - t1), "offiziell": round(acc(Xo, yo) * 100, 2), "1km": round(acc(X1, y1) * 100, 2), "lehrer_gleich": round(acc(XQ, YQ) * 100, 2), "ende": True}
    verlauf.append(rep); print(rep, flush=True)
    os.makedirs("w160/modelle", exist_ok=True); torch.save(m.state_dict(), f"w160/modelle/{a.name}.pt"); json.dump(dict(vars(a), verlauf=verlauf), open(f"w160/modelle/{a.name}.json", "w"), indent=1)
