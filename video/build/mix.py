import json, subprocess, numpy as np, imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 48000
P = json.load(open("video/build/plan.json"))
T = P["total"]; N = int(T * SR)
def load(path):
    raw = subprocess.run([FF, "-hide_banner", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)
rng = np.random.default_rng(5)
speech = np.zeros(N)
for seg in P["segments"]:
    x = load(seg["audio"]); s = int(seg["start"] * SR)
    speech[s:s + len(x)] = x[: N - s]
act = np.abs(speech) > 0.01
R = np.sqrt(np.mean(speech[act] ** 2))
tt = np.arange(N) / SR

def env_window(a, b, fade=1.5):
    e = np.zeros(N)
    i0, i1 = int(a * SR), int(b * SR)
    n = i1 - i0; x = np.arange(n) / SR
    e[i0:i1] = np.minimum(1, x / fade) * np.minimum(1, (n / SR - x) / fade)
    return e

# music bed: slow pads per window, instrumental
chords = [(110.0, 130.8, 164.8), (87.3, 110.0, 130.8), (146.8, 174.6, 220.0), (110.0, 130.8, 164.8), (146.8, 174.6, 220.0), (130.8, 164.8, 196.0)]
music = np.zeros(N)
for (a, b), ch in zip(P["windows"], chords):
    e = env_window(a, b)
    seg = np.zeros(N)
    for f in ch:
        for det in (0.996, 1.004):
            seg += np.sin(2 * np.pi * f * det * tt) * 0.5 + np.sin(2 * np.pi * f * 2 * det * tt) * 0.12
    music += seg * e
# gentle pulse
pulse = (np.sin(2 * np.pi * 1.6 * tt) > 0.9) * np.sin(2 * np.pi * 220 * tt) * 0.25
music += pulse * env_window(P["windows"][1][0], T, 2)
music = np.convolve(music, np.ones(200) / 200, mode="same")  # soften
music *= 1.0
# ocean ambience (brown noise)
wn = rng.standard_normal(N)
brown = np.cumsum(wn); brown -= np.convolve(brown, np.ones(4800) / 4800, mode="same"); brown /= np.max(np.abs(brown)) + 1e-9
ocean = brown * 0.8

def whoosh(t0, dur=1.2, amp=1.0):
    n = int(dur * SR); x = rng.standard_normal(n)
    k = np.linspace(0, 1, n)
    env = np.sin(np.pi * k) ** 2
    lp = np.zeros(n); a_ = 0.02 + 0.3 * k
    y = 0.0
    for i in range(n):
        y += a_[i] * (x[i] - y); lp[i] = y
    out = np.zeros(N); i0 = int(t0 * SR)
    m = min(n, N - i0); out[i0:i0 + m] = (lp[:m] * env[:m])
    return out * amp

def boom(t0, amp=1.0):
    n = int(2.5 * SR); x = np.arange(n) / SR
    s = np.sin(2 * np.pi * (60 * np.exp(-x * 2)) * x) * np.exp(-x * 2.2)
    crackle = rng.standard_normal(n) * np.exp(-x * 6) * 0.3
    out = np.zeros(N); i0 = int(t0 * SR); m = min(n, N - i0)
    out[i0:i0 + m] = (s + crackle)[:m]
    return out * amp

def pop(t0, freq=1800, amp=1.0, dur=0.25):
    n = int(dur * SR); x = np.arange(n) / SR
    s = np.sin(2 * np.pi * freq * x) * np.exp(-x * 25)
    out = np.zeros(N); i0 = int(t0 * SR); m = min(n, N - i0); out[i0:i0 + m] = s[:m]
    return out * amp

sfx = np.zeros(N)
for a, _ in P["windows"][1:]:
    sfx += whoosh(a - 0.6, 1.4, 0.7)
sfx += whoosh(P["windows"][5][0] + 4, 1.2, 0.6)
for ft in [146, 149, 152.5, 156, 160, 164, 171, 178, 186]:
    sfx += boom(ft + 0.2, 0.9)
sfx += whoosh(0.0, 0.1, 0)  # placeholder
# splash at push-off
sfx += whoosh(P["windows"][1][0] + 0.2, 0.9, 0.9)
# whistle pulses (SOS)
for k in range(0, 60):
    t0 = 194 + k * 0.5
    if t0 > 222: break
    sfx += pop(t0, 2800, 0.5, 0.22)
# coast guard arrival ding
sfx += pop(P["segments"][5]["start"] + 26, 1200, 0.8, 0.9)
sfx += pop(P["segments"][5]["start"] + 28, 1500, 0.6, 0.9)

def rms(x, mask=None):
    m = act if mask is None else mask
    return np.sqrt(np.mean(x[m] ** 2)) + 1e-9
music *= (0.55 * R) / rms(music, np.abs(music) > 1e-6)
ocean *= (0.6 * R) / rms(ocean)
sfx *= (0.6 * R) / (rms(sfx, np.abs(sfx) > 1e-6))
mix = speech + music + ocean * 0.5 + sfx
# keep ducking-free; normalize peak to -1 dBFS before loudnorm
mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.89
st = np.stack([mix, mix], 1).astype(np.float32)
open("video/build/mix_raw.f32", "wb").write(st.tobytes())
print("R", R, "peak", np.max(np.abs(mix)))
