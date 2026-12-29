"""Bir aday konuşmacıyı VoxCPM2 (Apache-2.0) ile tariften yaratır; en doğru okunan denemeyi seçer."""
import difflib, json, os, re, subprocess, sys, time, unicodedata
import soundfile as sf, torch
from voxcpm import VoxCPM
from faster_whisper import WhisperModel

ID = sys.argv[1]
LANG, DESC, _ = json.load(open("ses/adaylar.json", encoding="utf-8"))[ID]
TEXT = json.load(open("ses/aday_metin.json", encoding="utf-8"))[LANG]
torch.set_num_threads(os.cpu_count() or 4)
os.makedirs("cikti", exist_ok=True)
t0 = time.time()
kw = {}
try:
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
except TypeError as e:
    print("parametre", e, flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
print("model yuklendi", round(time.time() - t0), "s", flush=True)
sr = model.tts_model.sample_rate
asr = WhisperModel("small", device="cpu", compute_type="int8")
if LANG == "ja":
    import pykakasi
    kks = pykakasi.kakasi()

def norm(t):
    if LANG == "ja":
        t = "".join(x["hira"] for x in kks.convert(t))
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t).lower())

best = None
start = time.time()
for k in range(4):
    if best and time.time() - start > 45 * 60:
        break
    t0 = time.time()
    torch.manual_seed(7 + k)
    wav = model.generate(text=f"({DESC}){TEXT}", cfg_value=2.0, inference_timesteps=12)
    sf.write("t.wav", wav, sr)
    heard = "".join(s.text for s in asr.transcribe("t.wav", language=LANG)[0]).strip()
    score = round(difflib.SequenceMatcher(None, norm(TEXT), norm(heard), autojunk=False).ratio(), 3)
    print(ID, k, score, f"{len(wav) / sr:.1f}s ses, {time.time() - t0:.0f}s islem |", heard, flush=True)
    if best is None or score > best["score"]:
        best = {"score": score, "sec": round(len(wav) / sr, 1), "take": k, "heard": heard}
        os.replace("t.wav", "best.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "best.wav", "-af",
                        "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,loudnorm=I=-17:TP=-1.5:LRA=11,apad=pad_dur=0.2",
                        "-ar", "48000", "-ac", "1", "-b:a", "128k", f"cikti/{ID}.mp3"], check=True)
        json.dump(best, open(f"cikti/{ID}.json", "w", encoding="utf-8"), ensure_ascii=False)
    if k >= 1 and best["score"] > 0.97:
        break
