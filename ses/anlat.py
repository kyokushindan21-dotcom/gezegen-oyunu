"""Seçilen masalcı sesiyle (tr4) bütün Türkçe anlatımları kaydeder. Kullanım: anlat.py PARÇA TOPLAM"""
import difflib, json, os, re, subprocess, sys, time, unicodedata
import librosa, numpy as np, soundfile as sf, torch
from voxcpm import VoxCPM
from faster_whisper import WhisperModel

I, TOTAL = int(sys.argv[1]), int(sys.argv[2])
CLIPS = json.load(open("ses/tr_metin.json", encoding="utf-8"))
REF_TEXT = json.load(open("ses/aday_metin.json", encoding="utf-8"))["tr"]
OUT = "cikti"; os.makedirs(OUT, exist_ok=True)

def done(k):  # daha önce iyi kaydedilmiş ve metni değişmemişse atla
    try:
        r = json.load(open(f"ses/anlatim/tr/{k}.json", encoding="utf-8"))
        return r["text"] == CLIPS[k] and r["ok"]
    except (OSError, KeyError, ValueError):
        return False

todo = sorted((k for k in CLIPS if not done(k)), key=lambda k: (-len(CLIPS[k]), k))
mine = [k for j, k in enumerate(todo) if (j % (2 * TOTAL) if j % (2 * TOTAL) < TOTAL else 2 * TOTAL - 1 - j % (2 * TOTAL)) == I]
print(len(mine), "kayıt", flush=True)
if not mine:
    sys.exit()
B = " bir iki üç dört beş altı yedi sekiz dokuz".split(" "); T = " on yirmi otuz kırk elli altmış yetmiş seksen doksan".split(" ")
def num(n):
    if n >= 10**6: return num(n // 10**6) + "milyon" + (num(n % 10**6) if n % 10**6 else "")
    if n >= 1000: return ("" if n // 1000 == 1 else num(n // 1000)) + "bin" + (num(n % 1000) if n % 1000 else "")
    if n >= 100: return ("" if n // 100 == 1 else B[n // 100]) + "yüz" + (num(n % 100) if n % 100 else "")
    return (T[n // 10] + B[n % 10]) if n else "sıfır"
def norm(t):
    t = re.sub(r"(?<=\d)[.,](?=\d{3})", "", t)
    t = re.sub(r"\d{1,9}", lambda m: num(int(m[0])), t)
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t.replace("I", "ı").replace("İ", "i")).lower())
def pitch(y, sr):
    f = librosa.yin(librosa.resample(np.asarray(y, dtype="float32"), orig_sr=sr, target_sr=16000), fmin=60, fmax=400, sr=16000)
    return float(np.median(f[(f > 65) & (f < 390)]))

torch.set_num_threads(os.cpu_count() or 4)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "ses/adaylar/tr4.mp3", "ref.wav"], check=True)
ref, rsr = sf.read("ref.wav"); ref_f0 = pitch(ref, rsr)
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
asr = WhisperModel("small", device="cpu", compute_type="int8")
START = time.time()
for key in mine:
    text, best = CLIPS[key], None
    for k in range(4):
        if time.time() - START > 300 * 60:
            break
        try:
            t0 = time.time(); torch.manual_seed(7 + k)
            wav = np.asarray(model.generate(text=text, reference_wav_path="ref.wav", prompt_wav_path="ref.wav",
                                            prompt_text=REF_TEXT, cfg_value=2.0, inference_timesteps=10))
            sf.write("t.wav", wav, sr); sec = len(wav) / sr
            heard = "".join(s.text for s in asr.transcribe("t.wav", language="tr", condition_on_previous_text=False)[0]).strip()
            score = round(difflib.SequenceMatcher(None, norm(text), norm(heard), autojunk=False).ratio(), 3)
            f0 = pitch(wav, sr); rate = len(text) / sec
            same = abs(12 * np.log2(f0 / ref_f0)) < 4.5 and 6 < rate < 22
        except Exception as e:
            print(key, k, "HATA", repr(e), flush=True); continue
        ok = bool(same and score >= (0.8 if key.startswith("ad-") else 0.92))
        print(key, k, score, f"{sec:.1f}s f0 {f0:.0f}/{ref_f0:.0f} hiz {rate:.1f} islem {time.time()-t0:.0f}s", "OK" if ok else "--", "|", heard, flush=True)
        rank = (ok, bool(same), score)
        if best is None or rank > best:
            best = rank
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "t.wav", "-af",
                            "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,loudnorm=I=-17:TP=-1.5:LRA=11,apad=pad_dur=0.2",
                            "-ar", "48000", "-ac", "1", "-b:a", "96k", f"{OUT}/{key}.mp3"], check=True)
            json.dump(dict(text=text, heard=heard, score=score, sec=round(sec, 1), f0=round(f0), take=k, ok=ok),
                      open(f"{OUT}/{key}.json", "w", encoding="utf-8"), ensure_ascii=False)
        if ok:
            break
