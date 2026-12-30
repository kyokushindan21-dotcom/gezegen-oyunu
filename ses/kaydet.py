"""Bütün anlatımlar: Türkçe, İngilizce ve Japonca. Her kayıt dinletilip yazıya dökülür; yanlış, bozuk ya da başka ses gibi çıkarsa yeniden okunur.
Kullanım: kaydet.py PARÇA TOPLAM"""
import json, os, re, sys, time
sys.path.insert(0, "ses")
from ortak import *

ORNEK = json.load(open("ses/aday_metin.json", encoding="utf-8"))
#        örnek ses, eşik (metin), baş, son, saniyedeki harf aralığı
DIL = {"tr": ("ses/adaylar/tr4.mp3", 0.92, 0.80, 0.70, (5, 22)),
       "en": ("ses/adaylar/en6-0.mp3", 0.93, 0.72, 0.72, (5, 21)),
       "ja": ("ses/adaylar/ja2.mp3", 0.90, 0.60, 0.66, (2.5, 10))}
METIN = {d: json.load(open(f"ses/{d}_metin.json", encoding="utf-8")) for d in DIL}
YENIDEN = set(json.load(open("ses/yeniden.json", encoding="utf-8")))  # elle geri çevrilenler: "en/saturn"


def tamam(d, k):
    try:
        r = json.load(open(f"ses/anlatim/{d}/{k}.json", encoding="utf-8"))
        return r["text"] == METIN[d][k] and f"{d}/{k}" not in YENIDEN and (d == "tr" or r["ok"])
    except (OSError, KeyError, ValueError):
        return False


def benzesme(text, heard, d):
    """Metin, baş ve son uyumu. Japoncada rakamlar tek tek de okunmuş olabilir (444 = よんよんよん)"""
    secenek = [heard]
    if d == "ja" and re.search(r"\d", heard):
        for sifir in ("まる", "ゼロ"):
            secenek.append(re.sub(r"\d", lambda m: [sifir, "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"][int(m[0])], heard))
    return max((round(oran(sade(text, d), sade(h, d)), 3), bas(text, h, d), son(text, h, d), h) for h in secenek)


if __name__ == "__main__":
    import numpy as np, soundfile as sf, torch
    I, TOPLAM = int(sys.argv[1]), int(sys.argv[2])
    OUT = "cikti"
    isler = [(d, k) for d in DIL for k in METIN[d] if not tamam(d, k)]
    agir = lambda q: len(METIN[q[0]][q[1]]) / {"tr": 15, "en": 13, "ja": 6}[q[0]]
    isler.sort(key=lambda q: (-agir(q), q))
    benim = [q for j, q in enumerate(isler) if (j % (2 * TOPLAM) if j % (2 * TOPLAM) < TOPLAM else 2 * TOPLAM - 1 - j % (2 * TOPLAM)) == I]
    benim.sort()  # aynı dil art arda gelsin
    print(len(isler), "kayıttan", len(benim), "tanesi burada", flush=True)
    os.makedirs(OUT, exist_ok=True)
    if not benim: sys.exit()
    hizli = "avx512_bf16" in open("/proc/cpuinfo").read()
    print("işlemci", os.popen("lscpu | grep 'Model name'").read().split(":")[-1].strip(), "bf16" if hizli else "bf16 yok", flush=True)
    model = model_yukle("bfloat16" if hizli else "float32")
    sr = model.tts_model.sample_rate
    from faster_whisper import WhisperModel
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    buyuk = None
    puan = dogallik_kur()
    duy = lambda m, d: "".join(s.text for s in m.transcribe("t.wav", language=d, condition_on_previous_text=False)[0]).strip()
    ayar = {}
    BAS = time.time()
    for d, k in benim:
        text = METIN[d][k]
        ref, esik, eb, es, (yavas, cabuk) = DIL[d]
        if d not in ayar:
            ffmpeg("-i", ref, f"ref_{d}.wav")
            y, rsr = sf.read(f"ref_{d}.wav")
            ayar[d] = (perde(y, rsr), benzerlik_kur(f"ref_{d}.wav"))
        rf0, benzer = ayar[d]
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
        best = None
        for n in range(6):
            if time.time() - BAS > 80 * 60: break
            try:
                t0 = time.time()
                torch.manual_seed(20 + n)
                # Önce yalnızca sesin rengi örnek alınır; her üçüncüde konuşmanın devamı gibi okunur
                ek = dict(prompt_wav_path=f"ref_{d}.wav", prompt_text=ORNEK[d]) if n % 3 == 2 else {}
                wav = np.asarray(model.generate(text=text, reference_wav_path=f"ref_{d}.wav", cfg_value=2.0, inference_timesteps=10, **ek))
                sf.write("t.wav", wav, sr)
                sec = len(wav) / sr
                skor, b, s, heard = benzesme(text, duy(asr, d), d)
                if d != "tr" and not (skor >= esik and b >= eb and s >= es):  # küçük model özel adları yanlış yazabilir: büyüğe de sorulur
                    buyuk = buyuk or WhisperModel("medium", device="cpu", compute_type="int8")
                    skor, b, s, heard = max((skor, b, s, heard), benzesme(text, duy(buyuk, d), d))
                f0, hiz, sim, mos = perde(wav, sr), len(text) / sec, benzer("t.wav"), puan("t.wav")
                ses = abs(12 * np.log2(max(f0, 1) / rf0)) < 6 and yavas < hiz < cabuk and (sim is None or sim >= 0.7)
                ok = bool(ses and skor >= esik and b >= eb and s >= es and (mos is None or mos >= 2.6))
            except Exception as e:
                print(d, k, n, "HATA", repr(e), flush=True)
                continue
            print(d, k, n, skor, b, s, f"mos {mos} benzerlik {sim} {sec:.1f}s f0 {f0:.0f}/{rf0:.0f} hiz {hiz:.1f} islem {time.time() - t0:.0f}s", "OK" if ok else "--", "|", heard, flush=True)
            sira = (ok, bool(ses), round(skor + b + s + (mos or 3) * 0.15, 3))
            if best is None or sira > best:
                best = sira
                mp3("t.wav", f"{OUT}/{d}/{k}.mp3")
                json.dump(dict(text=text, heard=heard, score=skor, bas=b, son=s, sec=round(sec, 1), f0=round(f0), sim=sim, mos=mos, take=20 + n, ok=ok),
                          open(f"{OUT}/{d}/{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
            if ok: break
    print("bitti", round((time.time() - BAS) / 60), "dk", flush=True)
