"""Compare an imitation with real recordings using only the audible phrase."""
import math

import numpy as np
import soundfile as sf
from scipy import ndimage, optimize, signal, special

RATE = 16000
STEPS = 64
FEATURES = ("active_duration", "notes", "note_rate", "duty", "modulation",
            "rhythm", "relative_pitch", "pitch_span", "pitch_motion",
            "peak_frequency", "tonality", "bandwidth", "alignment", "birdnet")


def resample(x, sr, target=RATE):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target:
        gcd = math.gcd(int(sr), target)
        x = signal.resample_poly(x, target // gcd, int(sr) // gcd)
    return x


def read_audio(path):
    x, sr = sf.read(path, dtype="float32")
    return resample(x, sr)


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def describe(x):
    """Return acoustic features and an active waveform for BirdNET."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or len(x) < RATE*.1 or not np.isfinite(x).all():
        raise ValueError("Please record a longer, clear imitation.")
    x = signal.sosfilt(signal.butter(3, 90, "highpass", fs=RATE, output="sos"), x)
    if np.max(np.abs(x)) < 1e-5:
        raise ValueError("The clip is silent. Try recording again.")
    # Keep internal pauses. BirdVox trial lengths would leak the target duration.
    hop = 160
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 256), 512)[::hop]
    mag = np.abs(np.fft.rfft(frames * np.hanning(512), n=1024))[:, 7:481]
    power = mag**2
    db = 10 * np.log10(power.sum(1) + 1e-12)
    low, high = np.percentile(db, [12, 98])
    cutoff = max(high - 28, min(low + 9, high - 8))
    active = ndimage.binary_closing(db > cutoff, iterations=2)
    active = ndimage.binary_opening(active, iterations=1)
    on = np.flatnonzero(active)
    if len(on) < 3:
        raise ValueError("Too little audible sound. Try a clearer imitation.")
    lo, hi = on[0], on[-1] + 1
    cropped = x[lo*hop:hi*hop].astype(np.float32)
    db, active, power = db[lo:hi], active[lo:hi], power[lo:hi]
    env = np.clip((db - cutoff + 4) / max(9, high - cutoff + 4), 0, 1)
    env = ndimage.gaussian_filter1d(env, 1.4)
    peaks = signal.find_peaks(np.pad(env, 1), distance=6, prominence=.24)[0]
    duration = len(db)*.01
    # Follow the dominant ridge in octaves relative to its median.
    pitch = np.log2((7 + np.argmax(power, axis=1)) * RATE / 1024)
    pitch = ndimage.median_filter(pitch, 3)
    audible = np.flatnonzero(active)
    center = np.median(pitch[audible])
    relative = np.interp(np.arange(len(db)), audible, pitch[audible]-center)
    motion = np.abs(np.diff(relative))
    spectrum = power[active] / (power[active].sum(1, keepdims=True)+1e-12)
    concentration = np.median(spectrum.max(1))
    freq = np.log2(np.arange(7, 481))
    spread = np.sqrt(np.maximum(0, spectrum @ (freq**2) - (spectrum @ freq)**2))
    grid = np.linspace(0, len(db)-1, STEPS)
    amp = np.interp(grid, np.arange(len(db)), env)
    contour = np.clip(np.interp(grid, np.arange(len(db)), relative), -1.5, 1.5)
    rhythm = np.abs(np.fft.rfft(env-env.mean(), n=max(1024, len(env))))
    mod = np.interp(np.linspace(.4, 16, 48), np.linspace(0, 50, len(rhythm)), rhythm)
    count = max(1, len(peaks))
    stats = [np.log(duration), np.log(count), np.log(count/duration), env.mean(),
             np.ptp(np.percentile(relative[active], [10, 90])), motion.mean(), center,
             np.log(concentration + .001), np.median(spread)]
    return np.r_[stats, amp, contour, unit(mod)].astype(np.float32), cropped


def alignment(q_amp, q_pitch, amps, pitches):
    """Banded dynamic time warping across all references, one diagonal at a time."""
    n = len(q_amp)
    grid = np.arange(n)
    prev = np.full((n+1, len(amps)), np.inf, dtype=np.float32)
    prev[0] = 0
    older = prev.copy()
    for d in range(2, 2*n+1):
        i = grid[(grid < d-1) & (grid >= d-1-n) & (abs(2*grid+2-d) <= n//2)]
        j = d-i-2
        a, b = q_amp[i, None], amps[:, j].T
        pitch = np.minimum(1, np.abs(q_pitch[i, None]-pitches[:, j].T)*2)
        cost = np.abs(a-b) + .65*pitch*np.minimum(a, b)
        new = np.full_like(prev, np.inf)
        new[i+1] = cost + np.minimum(older[i], .065 + np.minimum(prev[i], prev[i+1]))
        older, prev = prev, new
    return -prev[n]/n


def similarities(query, refs, bird_cosine=None):
    delta = -np.abs(query[:9]-refs[:, :9])
    a = slice(9, 9+STEPS)
    p = slice(9+STEPS, 9+2*STEPS)
    qa, ra = query[a], refs[:, a]
    qp, rp = query[p], refs[:, p]
    warp = alignment(qa[::2], qp[::2], ra[:, ::2], rp[:, ::2])
    rhythm = unit(ra-ra.mean(1, keepdims=True)) @ unit(qa-qa.mean())
    pitch = unit(rp*ra) @ unit(qp*qa)
    mod = refs[:, -48:] @ query[-48:]
    cosine = np.zeros(len(refs)) if bird_cosine is None else bird_cosine
    return np.column_stack([delta[:, :4], mod, rhythm, pitch, delta[:, 4:], warp, cosine]).astype(np.float32)


def fit_ranker(blocks, n_features, penalty=.04):
    """Fit nonnegative similarity weights by regularized within-gallery softmax."""
    features = [x[:, :, :n_features].astype(float) for x, _ in blocks]
    scale = np.maximum(.001, np.sqrt(np.mean([x.var((0, 1)) for x in features], 0)))
    centered = [(x-x[np.arange(len(y)), y, None])/scale for x, (_, y) in zip(features, blocks)]
    n = sum(len(x) for x in centered)

    def objective(w):
        loss, grad = 0., np.zeros_like(w)
        for x in centered:
            logits = x @ w
            z = special.logsumexp(logits, axis=1)
            loss += z.sum()
            grad += np.einsum("ij,ijk->k", np.exp(logits-z[:, None]), x)
        return loss/n + .5*penalty*(w@w), grad/n + penalty*w

    result = optimize.minimize(objective, np.zeros(n_features), jac=True,
                               method="L-BFGS-B", bounds=[(0, None)]*n_features)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x/scale


def ranked_labels(scores, labels):
    seen = set()
    for idx in np.argsort(-np.asarray(scores), kind="stable"):
        if labels[idx] not in seen:
            seen.add(labels[idx])
            yield int(idx)


def search(audio, sr, index, gallery, limit=5, encoder=None, candidates=None):
    query, active = describe(resample(audio, sr))
    mask = index["gallery"] == gallery
    if candidates:
        mask &= np.isin(index["label"], list(candidates))
    refs = index["features"][mask]
    if not len(refs):
        raise ValueError("No references available in this collection.")
    if gallery == "songs":
        scores = similarities(query, refs)[:, FEATURES.index("alignment")]
    else:
        if encoder is None:
            raise ValueError("The combined matcher requires a BirdNET encoder.")
        embedding, _ = encoder.encode(active)
        cosine = index["embeddings"][mask] @ embedding
        scores = similarities(query, refs, cosine) @ index["weights"]
    labels = index["label"][mask]
    fields = ("label", "cue", "source", "author", "license", "audio")
    return [{key: str(index[key][mask][i]) for key in fields}
            for i in list(ranked_labels(scores, labels))[:limit]]


def classify_sound(audio, sr, model, encoder):
    descriptor, active = describe(resample(audio, sr))
    embedding, _ = encoder.encode(active)
    x = np.r_[descriptor[:9], embedding]
    score = ((x-model["center"])/model["scale"]) @ model["weights"]
    return model["classes"][np.argsort(-score)].tolist()
