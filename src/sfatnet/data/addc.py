import subprocess
import tempfile
import warnings
import numpy as np
import soundfile as sf
from scipy.signal import correlate

# I 6 codec di ADD-C (Shi et al., EUSIPCO 2025, Tab. I). Il paper dà solo gli INTERVALLI di bitrate:
# i bitrate qui sotto (kbps) sono una nostra scelta dentro quegli intervalli, per audio a 16 kHz.
# SILK standalone non ha un encoder ffmpeg: è emulato con la modalità SILK di Opus (-application voip).
CODECS = {
    "amr_wb":   dict(enc=["-c:a", "libvo_amrwbenc"], fmt="amr", kbps=[6.6, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85]),
    "opus":     dict(enc=["-c:a", "libopus", "-application", "audio"], fmt="ogg", kbps=[16, 24, 32, 48, 64]),
    "speex_wb": dict(enc=["-c:a", "libspeex"], fmt="ogg", kbps=[8, 16, 24, 32, 42]),
    "silk":     dict(enc=["-c:a", "libopus", "-application", "voip"], fmt="ogg", kbps=[8, 12, 16, 24]),
    "evs":      None,    # solo software di riferimento 3GPP: serve un comando in augment.addc.external
    "ivas":     None,
    # --- estensione: codec delle condizioni di test di ASVspoof 5 (Wang et al., Tab. 3), NON fanno parte di ADD-C ---
    "mp3":      dict(enc=["-c:a", "libmp3lame"], fmt="mp3", kbps=[48, 64, 96, 128, 160, 192, 256]),      # C05: 45-256
    "m4a":      dict(enc=["-c:a", "aac"], fmt="adts", kbps=[16, 32, 64, 96, 128]),                       # C06: 16-128
    "opus_nb":  dict(enc=["-ar", "8000", "-c:a", "libopus"], fmt="ogg", kbps=[6, 8, 12, 16, 20]),        # C08: 4-20, banda stretta
    "speex_nb": dict(enc=["-ar", "8000", "-c:a", "libspeex"], fmt="ogg", kbps=[4, 8, 12, 16, 24]),       # C10: 3.95-24.6
    "amr_nb":   dict(enc=["-ar", "8000", "-c:a", "libopencore_amrnb"], fmt="amr",
                     kbps=[4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 10.2, 12.2]),                                # C09: 4.75-12.2
}


def _ff(args, data):
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
                          input=data, capture_output=True, check=True).stdout


def _external(x, cmd, sr):
    """Codec esterno: cmd è un comando con {i} (wav di ingresso) e {o} (wav decodificato in uscita)."""
    with tempfile.TemporaryDirectory() as d:
        i, o = f"{d}/in.wav", f"{d}/out.wav"
        sf.write(i, x, sr)
        subprocess.run(cmd.format(i=i, o=o), shell=True, check=True, capture_output=True)
        return sf.read(o, dtype="float32")[0]


def apply_codec(x, name, rng, ext=None, sr=16000):
    """Encode + decode. L'uscita può avere lunghezza e ritardo diversi: va allineata con align()."""
    if ext is not None:
        return _external(x, ext, sr)
    c = CODECS[name]
    kb = c["kbps"][rng.integers(len(c["kbps"]))]
    e = _ff(["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", *c["enc"], "-b:a", f"{kb}k", "-f", c["fmt"], "pipe:1"],
            x.astype("<f4").tobytes())
    return np.frombuffer(_ff(["-i", "pipe:0", "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1"], e), "<f4").copy()


def align(ref, deg, max_lag=2400):
    """Allinea deg a ref (stessa lunghezza, stesso ritardo): i codec introducono ritardo (es. 1105 campioni
    con MP3) e le etichette per frame sono calcolate sul pulito."""
    n = len(ref)
    d = deg[:n] if len(deg) >= n else np.pad(deg, (0, n - len(deg)))
    c = correlate(d, ref, mode="full", method="fft")
    lag = int(np.argmax(c[n - 1 - max_lag: n + max_lag])) - max_lag     # lag>0: deg in ritardo
    out = deg[lag:lag + n] if lag >= 0 else np.pad(deg, (-lag, 0))[:n]
    return (np.pad(out, (0, n - len(out))) if len(out) < n else out), lag


def packet_loss(x, plr, rng, packet=320):
    """Simulatore di perdita di pacchetti, DOPO il codec (Fig. 3 del paper). plr in %. Il paper non descrive il modello:
    qui pacchetti da 20 ms azzerati in modo i.i.d., senza concealment (nostra assunzione)."""
    y = x.copy()
    for i in range(0, len(y) - packet + 1, packet):
        if rng.random() < plr / 100:
            y[i:i + packet] = 0
    return y


def subset_ids(n, k, seed):
    """DA di ADD-C (Fig. 3): il dataset è diviso in k sottoinsiemi di uguale dimensione; il sottoinsieme i usa il codec i."""
    ids = np.empty(n, dtype=np.int64)
    ids[np.random.default_rng(seed).permutation(n)] = np.arange(n) % k
    return ids


class ADDC:
    """Data augmentation di ADD-C: codec (uno per sottoinsieme) seguito da perdita di pacchetti con PLR in {0,1,5,10,20}%.
    Il paper concatena i 5 dataset (uno per PLR): qui il PLR è estratto a caso a ogni lettura (stessa distribuzione).
    Il codec si applica UNA volta per utterance (come nel paper, dove i 5 PLR condividono lo stesso segnale codificato):
    con a.cache (file .npy creato da scripts/build_codec_cache.py) il segnale codificato è letto da disco."""
    def __init__(self, a, n_items, seed, sr=16000, use_cache=True):
        self.a, self.sr = a, sr
        self.ext = {n: getattr(a.external, n, None) for n in a.codecs}
        self.names = []
        t = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)      # tono di 1 s
        for n in a.codecs:
            try:
                y = apply_codec(t, n, np.random.default_rng(0), self.ext[n], sr)
                ya, _ = align(t, y)
                # controllo di coerenza: un encoder che gira ma produce audio sbagliato (es. Speex a 16 kHz in alcuni
                # ffmpeg dà un'uscita lunga il doppio) NON deve entrare nell'augmentation
                if not (0.9 <= len(y) / len(t) <= 1.2 and np.corrcoef(t, ya)[0, 1] > 0.7):
                    raise RuntimeError("uscita incoerente")
                self.names.append(n)
            except Exception:
                warnings.warn(f"ADD-C: codec '{n}' non disponibile o non funzionante: saltato")
        if len(self.names) < len(a.codecs):
            warnings.warn(f"ADD-C: attivi {len(self.names)}/{len(a.codecs)} codec: {self.names} (il paper ne usa 6)")
        self.ids = subset_ids(n_items, max(1, len(self.names)), seed)
        self.packet = int(a.packet_ms * sr / 1000)
        self.cache = np.load(a.cache, mmap_mode="r") if use_cache and getattr(a, "cache", None) else None
        if self.cache is not None:
            assert self.cache.shape[0] == n_items, f"cache incompatibile col manifest: {self.cache.shape[0]} righe vs {n_items}"

    def codec_only(self, x, j, rng, codec=None):
        name = codec or self.names[self.ids[j]]
        return align(x, apply_codec(x, name, rng, self.ext[name], self.sr))[0]

    def __call__(self, x, j, rng, codec=None, plr=None):
        if codec is None and self.cache is not None:
            y = self.cache[j].astype(np.float32) / 32767
        else:
            y = self.codec_only(x, j, rng, codec)
        return packet_loss(y, plr if plr is not None else self.a.plr[rng.integers(len(self.a.plr))], rng, self.packet)