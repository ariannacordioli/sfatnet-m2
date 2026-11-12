from glob import glob
from math import gcd
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from .dataset import SpoofDataset
from .addc import ADDC, align          # noqa: F401  (align riesportata)
from .rawboost import process_rawboost


def synth_noise(n, rng):
    """Rumore colorato (bianco/rosa/marrone) per quando non c'è un corpus di rumori."""
    s = np.fft.rfft(rng.standard_normal(n)); f = np.arange(len(s)); f[0] = 1
    return np.fft.irfft(s / f ** (rng.integers(0, 3) / 2), n)


class NoisePool:
    def __init__(self, noise_dir, sr):
        self.sr = sr
        self.files = sorted(glob(f"{noise_dir}/**/*.wav", recursive=True)) if noise_dir else []

    def sample(self, n, rng):
        if not self.files:
            return synth_noise(n, rng)
        z, sr = sf.read(self.files[rng.integers(len(self.files))], dtype="float32")
        z = z.mean(1) if z.ndim > 1 else z
        if sr != self.sr:
            g = gcd(self.sr, sr); z = resample_poly(z, self.sr // g, sr // g)
        z = np.tile(z, int(np.ceil(n / len(z))))
        s = rng.integers(0, len(z) - n + 1)
        return z[s:s + n]


def add_noise(x, nz, snr_db):
    """SNR calcolato sulla potenza media dell'intero clip (pause incluse)."""
    return x + nz * np.sqrt((np.mean(x ** 2) + 1e-12) / ((np.mean(nz ** 2) + 1e-12) * 10 ** (snr_db / 10)))


def rawboost(x, a, sr, rng):
    """RawBoost ufficiale. Usa il generatore GLOBALE di numpy: lo inizializzo dal nostro rng (validazione riproducibile)."""
    np.random.seed(int(rng.integers(2 ** 31 - 1)))
    return process_rawboost(x, sr, a, a.algo)


def _norm(y):
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)      # come load_fixed: picco = 1.0


class Augmenter:
    """Degrada un wav GIÀ preprocessato (trim, 33024 campioni): resta allineato alle etichette F/V.
    Famiglie: 'addc' (Shi et al.), 'rawboost' (Tak et al.), 'noise' (additivo, Sen et al.),
    'asv5' (ESTENSIONE: codec delle condizioni di test di ASVspoof 5, non fa parte di ADD-C)."""
    def __init__(self, a, n_items, seed, sr=16000):
        self.a, self.p, self.sr = a, a.p, sr
        self.fam = list(a.families)
        self.mods = {k: ADDC(getattr(a, k), n_items, seed, sr) for k in ("addc", "asv5") if k in self.fam}
        for k, m in list(self.mods.items()):
            if not m.names:
                self.fam.remove(k); del self.mods[k]
        assert self.fam, "nessuna famiglia di augmentation disponibile"
        self.noise = NoisePool(a.noise.noise_dir, sr)

    def __call__(self, x, j, rng):
        if rng.random() >= self.p:
            return x
        fam = self.fam[rng.integers(len(self.fam))]
        if fam in self.mods:
            y = self.mods[fam](x, j, rng)
        elif fam == "rawboost":
            y = rawboost(x, self.a.rawboost, self.sr, rng)
        else:
            y = add_noise(x, self.noise.sample(len(x), rng), rng.choice(self.a.noise.snr_db))
        return _norm(y)


def make_condition(spec, a, n_items, seed, sr=16000):
    """Condizione di test deterministica: 'addc:CODEC|all:PLR%', 'asv5:CODEC|all:0', 'rawboost:ALGO', 'snr:DB'."""
    kind, *v = spec.split(":")
    if kind in ("addc", "asv5"):
        ad = ADDC(getattr(a, kind), n_items, seed, sr, use_cache=False)
        return lambda x, j, rng: _norm(ad(x, j, rng, None if v[0] == "all" else v[0], float(v[1])))
    if kind == "rawboost":
        rb = type(a.rawboost)(**{**vars(a.rawboost), "algo": int(v[0])})
        return lambda x, j, rng: _norm(rawboost(x, rb, sr, rng))
    if kind == "snr":
        pool = NoisePool(a.noise.noise_dir, sr)
        return lambda x, j, rng: _norm(add_noise(x, pool.sample(len(x), rng), float(v[0])))
    raise ValueError(spec)


class PairedSpoofDataset(SpoofDataset):
    """Aggiunge 'wav_deg' (versione degradata di 'wav'). Le etichette F/V restano quelle del pulito.
    train=True: degradazione casuale; train=False: deterministica per campione (validazione stabile)."""
    def __init__(self, manifest, indices, cfg, labels_prefix, train):
        super().__init__(manifest, indices, cfg, labels_prefix)
        self.train = train
        self.aug = Augmenter(cfg.augment, len(self.paths), cfg.seed, cfg.sr)

    def _rng(self, j):
        if not self.train:
            return np.random.default_rng([self.cfg.seed, j])
        if not hasattr(self, "_g"):                    # un generatore per worker, derivato dal seed di torch
            self._g = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        return self._g

    def __getitem__(self, i):
        item = super().__getitem__(i)
        j = int(self.idx[i])
        item["wav_deg"] = torch.from_numpy(self.aug(item["wav"].numpy(), j, self._rng(j)))
        return item


class DegradedDataset(SpoofDataset):
    """Valutazione: 'wav' = segnale degradato secondo 'spec' (vedi make_condition)."""
    def __init__(self, manifest, indices, cfg, spec):
        super().__init__(manifest, indices, cfg)
        self.fn = make_condition(spec, cfg.augment, len(self.paths), cfg.seed, cfg.sr)

    def __getitem__(self, i):
        item = super().__getitem__(i)
        j = int(self.idx[i])
        item["wav"] = torch.from_numpy(self.fn(item["wav"].numpy(), j, np.random.default_rng([self.cfg.seed, j])))
        return item