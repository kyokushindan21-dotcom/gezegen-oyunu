"""Seçilen masalcı sesiyle (tr4) bütün Türkçe anlatımları kaydeder. Kullanım: anlat.py PARÇA TOPLAM"""
import difflib, json, os, re, subprocess, sys, time, unicodedata

CLIPS = json.load(open("ses/tr_metin.json", encoding="utf-8"))
REF_TEXT = json.load(open("ses/aday_metin.json", encoding="utf-8"))["tr"]
# Elle bakıldı: okunuş doğru, yalnızca yazıya döken program ismi başka türlü yazıyor
KABUL = set(json.load(open("ses/kabul.json", encoding="utf-8")))

B = " bir iki üç dört beş altı yedi sekiz dokuz".split(" "); T = " on yirmi otuz kırk elli altmış yetmiş seksen doksan".split(" ")
def num(n):
    if n >= 10**6: return num(n // 10**6) + "milyon" + (num(n % 10**6) if n % 10**6 else "")
    if n >= 1000: return ("" if n // 1000 == 1 else num(n // 1000)) + "bin" + (num(n % 1000) if n % 1000 else "")
    if n >= 100: return ("" if n // 100 == 1 else B[n // 100]) + "yüz" + (num(n % 100) if n % 100 else "")
    return (T[n // 10] + B[n % 10]) if n else "sıfır"
def norm(t):
    t = re.sub(r"(?<=\d)[.,](?=\d{3})", "", t)
    t = re.sub(r"-(?=\d)", " eksi ", t).replace("°C", " derece").replace(" km", " kilometre")
    t = re.sub(r"\d{1,9}", lambda m: num(int(m[0])), t)
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t.replace("I", "ı").replace("İ", "i")).lower())
def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
def basi(text, heard):  # ismin geçtiği ilk heceler doğru mu, önüne yabancı hece karışmış mı
    a, b = norm(text)[:14], norm(heard)
    r = max(ratio(a, b[:n]) for n in (len(a) - 2, len(a), len(a) + 2))
    m = difflib.SequenceMatcher(None, a, b[:16], autojunk=False).find_longest_match()
    return round(r - (0.3 if m.size >= 4 and m.a <= 6 and m.b > m.a else 0), 2)
def sonu(text, heard):  # son sözcük yutulmuş mu
    a, b = norm(text), norm(heard)
    return round(max(ratio(a[-12:], b[-n:]) for n in (10, 12, 14)), 2)
def iyi(key, text, heard, score):
    if key.startswith("ad-"):
        return score >= 0.84 and "gezegeninadı" in norm(heard) and basi(text, heard) >= 0.8
    return score >= 0.92 and basi(text, heard) >= 0.8 and sonu(text, heard) >= 0.7
def old(k):
    try:
        r = json.load(open(f"ses/anlatim/tr/{k}.json", encoding="utf-8"))
        return r if r["text"] == CLIPS[k] else None
    except (OSError, KeyError, ValueError):
        return None
def done(k):  # iyi kaydedilmiş ve metni değişmemişse atla
    r = old(k)
    return bool(r and r["ok"] and (k in KABUL or iyi(k, r["text"], r["heard"], r["score"])))

if __name__ == "__main__":
    import librosa, numpy as np, soundfile as sf, torch
    I, TOTAL = int(sys.argv[1]), int(sys.argv[2])
    OUT = "cikti"; os.makedirs(OUT, exist_ok=True)
    todo = sorted((k for k in CLIPS if not done(k)), key=lambda k: (-len(CLIPS[k]), k))
    mine = [k for j, k in enumerate(todo) if (j % (2 * TOTAL) if j % (2 * TOTAL) < TOTAL else 2 * TOTAL - 1 - j % (2 * TOTAL)) == I]
    print(len(todo), "kayıttan", len(mine), "tanesi burada", flush=True)
    torch.set_num_threads(os.cpu_count() or 4)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "ses/adaylar/tr4.mp3", "ref.wav"], check=True)

    # Konuşmacı benzerliği: bütün kayıtlar aynı kişinin sesi gibi mi?
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        enc = VoiceEncoder("cpu", verbose=False)
        emb = lambda f: enc.embed_utterance(preprocess_wav(f))
        ref_emb = emb("ref.wav")
        same_voice = lambda f: round(float(np.dot(ref_emb, emb(f))), 3)
        same_voice("ref.wav")
    except Exception as e:
        print("benzerlik ölçülemiyor", repr(e), flush=True)
        same_voice = lambda f: None
    for j, k in enumerate(sorted(CLIPS)):
        r = old(k)
        if j % TOTAL == I and r and "sim" not in r and k not in mine:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"ses/anlatim/tr/{k}.mp3", "e.wav"], check=True)
            try:
                r["sim"] = same_voice("e.wav")
            except Exception as e:
                print(k, "benzerlik HATA", repr(e), flush=True); continue
            print("eski", k, "benzerlik", r["sim"], flush=True)
            json.dump(r, open(f"{OUT}/{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    if not mine:
        sys.exit()

    def pitch(y, sr):
        f = librosa.yin(librosa.resample(np.asarray(y, dtype="float32"), orig_sr=sr, target_sr=16000), fmin=60, fmax=400, sr=16000)
        return float(np.median(f[(f > 65) & (f < 390)]))
    from voxcpm import VoxCPM
    from faster_whisper import WhisperModel
    ref, rsr = sf.read("ref.wav"); ref_f0 = pitch(ref, rsr)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
    sr = model.tts_model.sample_rate
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    START = time.time()
    for key in mine:
        text, r = CLIPS[key], old(key)
        best = r and (False, bool(r["ok"]), round(r["score"] + basi(text, r["heard"]) + sonu(text, r["heard"]), 3))
        for k in range(7):
            if time.time() - START > 60 * 60:
                break
            try:
                t0 = time.time(); torch.manual_seed(20 + k)
                # Önce yalnızca sesin rengi örnek alınır (başa hece karışmıyor), her üçüncüde konuşmanın devamı gibi okunur
                extra = dict(prompt_wav_path="ref.wav", prompt_text=REF_TEXT) if k % 3 == 2 else {}
                wav = np.asarray(model.generate(text=text, reference_wav_path="ref.wav", cfg_value=2.0, inference_timesteps=10, **extra))
                sf.write("t.wav", wav, sr); sec = len(wav) / sr
                heard = "".join(s.text for s in asr.transcribe("t.wav", language="tr", condition_on_previous_text=False)[0]).strip()
                score = round(ratio(norm(text), norm(heard)), 3)
                f0 = pitch(wav, sr); rate = len(text) / sec; sim = same_voice("t.wav")
                same = abs(12 * np.log2(f0 / ref_f0)) < 4.5 and 5 < rate < 22 and (sim is None or sim >= 0.7)
            except Exception as e:
                print(key, k, "HATA", repr(e), flush=True); continue
            ok = bool(same and iyi(key, text, heard, score))
            print(key, k, score, basi(text, heard), sonu(text, heard), f"benzerlik {sim} {sec:.1f}s f0 {f0:.0f}/{ref_f0:.0f} hiz {rate:.1f} islem {time.time()-t0:.0f}s",
                  "OK" if ok else "--", "|", heard, flush=True)
            rank = (ok, bool(same), round(score + basi(text, heard) + sonu(text, heard), 3))
            if best is None or rank > best:
                best = rank
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "t.wav", "-af",
                                "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,loudnorm=I=-17:TP=-1.5:LRA=11,apad=pad_dur=0.2",
                                "-ar", "48000", "-ac", "1", "-b:a", "96k", f"{OUT}/{key}.mp3"], check=True)
                json.dump(dict(text=text, heard=heard, score=score, sec=round(sec, 1), f0=round(f0), sim=sim, take=20 + k, ok=ok),
                          open(f"{OUT}/{key}.json", "w", encoding="utf-8"), ensure_ascii=False)
            if ok:
                break
