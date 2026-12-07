"""Leitor do ERA5 (u10, v10, t2m) + decomposição do vento em relação à câmera.

Usa xarray/netCDF4 quando existirem (Colab: pip install xarray netCDF4). Caso contrário, usa um leitor mínimo de HDF5
(NetCDF4 com shuffle+zlib, 1 chunk por variável) que localiza cada variável pelos ponteiros do arquivo.
Convenções ERA5: u>0 = para LESTE; v>0 = para NORTE; horários em UTC.
"""
import re, struct, zlib
import numpy as np


def _chunk(b, o):
    raw = zlib.decompressobj().decompress(b[o:o + 200000]); k = len(raw) // 4
    return np.frombuffer(np.frombuffer(raw, np.uint8).reshape(4, k).T.copy().tobytes(), "<f4").astype(float)


def _manual(path):
    b = open(path, "rb").read()
    ref = {}
    for nm in (b"u10", b"v10", b"t2m"):                                  # registro de link: nome + endereço do OHDR
        for m in re.finditer(nm, b):
            o = m.start(); a = struct.unpack("<Q", b[o + 3:o + 11])[0]
            if a < len(b) - 4 and b[a:a + 4] == b"OHDR" and b[o - 1] == len(nm):
                ref[nm.decode()] = a; break
    trees = [m.start() for m in re.finditer(b"TREE", b)]
    pos = {}
    enders = sorted(ref.values())
    for k, a in ref.items():                                              # OHDR -> nó TREE -> endereço do chunk
        fim = next((x for x in enders if x > a), a + 3000)               # a janela termina no próximo OHDR de variável
        melhor = None
        for t in trees:
            i = b.find(struct.pack("<Q", t), a, fim)
            if i > 0 and (melhor is None or i < melhor[0]): melhor = (i, t)
        if melhor is None: continue
        seg = b[melhor[1]:melhor[1] + 80]
        for i in range(0, 72):
            v = struct.unpack("<Q", seg[i:i + 8])[0]
            if 0 < v < len(b) - 4 and b[v:v + 2] in (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda"):
                try:
                    zlib.decompressobj().decompress(b[v:v + 200000]); pos[k] = v; break
                except Exception: pass
    lat = lon = t = None
    for o in range(0, 8000):                                              # coordenadas cruas (float64 / int64)
        if lat is None and abs(np.frombuffer(b[o:o + 8], "<f8")[0] + 21) < 5:
            s = np.frombuffer(b[o:o + 8 * 4], "<f8")
            if np.allclose(np.abs(np.diff(s)), 0.25): lat = s.copy()
        if lon is None and abs(np.frombuffer(b[o:o + 8], "<f8")[0] + 48) < 5:
            s = np.frombuffer(b[o:o + 8 * 4], "<f8")
            if np.allclose(np.abs(np.diff(s)), 0.25) and s[0] < -47: lon = s.copy()
    for o in range(0, 8000):
        s = np.frombuffer(b[o:o + 16], "<i8")
        if 1.7e9 < s[0] < 1.9e9 and s[1] - s[0] == 3600:
            n = 1
            while o + 8 * (n + 1) <= len(b) and np.frombuffer(b[o + 8 * n:o + 8 * n + 8], "<i8")[0] - np.frombuffer(b[o + 8 * (n - 1):o + 8 * n], "<i8")[0] == 3600: n += 1
            t = np.frombuffer(b[o:o + 8 * n], "<i8").copy(); break
    sh = (len(t), len(lat), len(lon))
    return {k: _chunk(b, v).reshape(sh) for k, v in pos.items()}, lat, lon, t


class Era5:
    def __init__(self, path):
        try:
            import xarray as xr
            ds = xr.open_dataset(path); tn = "valid_time" if "valid_time" in ds else "time"
            self.t = ds[tn].values.astype("datetime64[s]").astype(np.int64)
            self.lat, self.lon = ds.latitude.values.astype(float), ds.longitude.values.astype(float)
            g = lambda n: ds[n].transpose(tn, "latitude", "longitude").values.astype(float)
            d = {"u10": g("u10"), "v10": g("v10"), "t2m": g("t2m")}; self.leitor = "xarray"
        except Exception:
            d, self.lat, self.lon, self.t = _manual(path); self.leitor = "manual"
        if self.lat[0] > self.lat[-1]:
            self.lat = self.lat[::-1]; d = {k: v[:, ::-1, :] for k, v in d.items()}
        self.u, self.v = d["u10"], d["v10"]
        self.T = d["t2m"] - 273.15 if d["t2m"].mean() > 150 else d["t2m"]

    def _esp(self, a, la, lo):
        fy = (la - self.lat[0]) / (self.lat[1] - self.lat[0]); fx = (lo - self.lon[0]) / (self.lon[1] - self.lon[0])
        iy, ix = int(np.clip(np.floor(fy), 0, len(self.lat) - 2)), int(np.clip(np.floor(fx), 0, len(self.lon) - 2)); wy, wx = fy - iy, fx - ix
        return (a[:, iy, ix] * (1 - wy) * (1 - wx) + a[:, iy, ix + 1] * (1 - wy) * wx + a[:, iy + 1, ix] * wy * (1 - wx) + a[:, iy + 1, ix + 1] * wy * wx)

    def at(self, la, lo, epoch):
        """u, v, T interpolados (bilinear no espaço, linear no tempo UTC)."""
        epoch = np.atleast_1d(epoch).astype(float)
        return tuple(np.interp(epoch, self.t, self._esp(a, la, lo)) for a in (self.u, self.v, self.T))


def vel(u, v): return np.hypot(u, v)
def dir_para(u, v): return (90 - np.degrees(np.arctan2(v, u))) % 360          # para onde o vento vai (bússola)
def dir_de(u, v): return (dir_para(u, v) + 180) % 360                          # de onde o vento vem


def cam_comp(u, v, az):
    """Decompõe o vento em relação à câmera: cruzado (+ = para a DIREITA da imagem) e ao longo (+ = se afastando da câmera)."""
    a = np.radians(az)
    return u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)
