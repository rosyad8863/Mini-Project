#!/usr/bin/env python3
import os, sys, re, shutil, difflib, tempfile, requests
import numpy as np
import sounddevice as sd
import librosa
import pyfiglet

# Pastikan nama berkas sesuai, format yang disarankan: (nama lagu, artis).mp3
AUDIO_FILE   = "Love Me Not,Ravyn Lenae.wav"   # Letakkan lagu Anda di sini
START_TIME   = 39  # Untuk melewati bagian awal lagu (dalam detik)
END_TIME     = 77  # Lagu berhenti pada waktu ini (dalam detik). 1:15 = 75 detik

LRC_FOLDER       = os.path.expanduser("~/lyrics")
BLOCKSIZE        = 2048
LYRIC_OFFSET     = -0.5

# === PENGATURAN BARU UNTUK TRANSISI LIRIK ===
# Atur kecepatan munculnya lirik blok (karakter per frame).
# Angka lebih besar = lebih cepat.
TRANSITION_SPEED = 2
# ============================================

# Variabel global untuk mengelola status transisi lirik
last_lyric_index = -1
displayed_letters = 0
current_lyric_text = ""
current_lyric_start = 0.0
next_lyric_time = 0.0
current_block_lines = []
typed_char_count = 0
# Variabel transisi lain (displayed_lines, displayed_words, current_words_list) dihapus

def fetch_lrc_from_lrclib(title: str, artist: str = "") -> str | None:
    try:
        r = requests.get("https://lrclib.net/api/search", params={"q": f"{title} {artist}".strip()}, timeout=10)
        r.raise_for_status()
        for item in r.json():
            if item.get("syncedLyrics"):
                return item["syncedLyrics"]
    except Exception as e:
        print("LRCLIB fetch failed:", e)
    return None

def find_closest_lrc(song_title: str, folder: str) -> str | None:
    if not os.path.isdir(folder): return None
    bases = [os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(".lrc")]
    closest = difflib.get_close_matches(song_title, bases, n=1, cutoff=0.4)
    return os.path.join(folder, closest[0] + ".lrc") if closest else None

def parse_lrc(path: str):
    pattern = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)")
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                mins, secs, txt = m.groups()
                t = int(mins)*60 + float(secs) + LYRIC_OFFSET
                out.append((max(0.0, t), txt.strip()))
    return sorted(out)

base = os.path.splitext(os.path.basename(AUDIO_FILE))[0]
artist_guess, title_guess = ("", base)
if "-" in base: artist_guess, title_guess = [x.strip() for x in base.split("-", 1)]

lyrics_path = None
lrc_text = fetch_lrc_from_lrclib(title_guess, artist_guess)
if lrc_text:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".lrc"); tmp.write(lrc_text.encode("utf-8")); tmp.close()
    lyrics_path = tmp.name; print("Fetched synced lyrics from LRCLIB.")
else:
    match = find_closest_lrc(title_guess, LRC_FOLDER)
    if match: lyrics_path = match; print(f"Using closest local match: {match}")
    else: print("No lyrics found online or locally.")

lyrics = parse_lrc(lyrics_path) if lyrics_path else []

try:
    data, samplerate = librosa.load(AUDIO_FILE, sr=None, mono=True)
except FileNotFoundError: print(f"Error: Berkas audio '{AUDIO_FILE}' tidak ditemukan."); sys.exit(1)
except Exception as e: print(f"Error saat memuat berkas audio: {e}"); sys.exit(1)

data = data / np.max(np.abs(data))
start_idx = int(START_TIME * samplerate)
term_columns, _ = shutil.get_terminal_size((200, 80))
columns = min(120, term_columns)
center  = 6
lyric_index = 0
for i, (t, _) in enumerate(lyrics):
    if t >= START_TIME: lyric_index = max(0, i - 1); break

def smooth(vals, window=5):
    if len(vals) < window: return vals
    k = np.ones(window)/window
    return np.convolve(vals, k, mode="same")

def hsv_to_rgb(h,s,v):
    i=int(h*6);f=h*6-i;p=int(255*v*(1-s));q=int(255*v*(1-f*s));t=int(255*v*(1-(1-f)*s));v=int(255*v);i=i%6
    return [(v,t,p),(q,v,p),(p,v,t),(p,q,v),(t,p,v),(v,p,q)][i]

def colorize(text, r,g,b):
    return f"\033[3m\033[38;2;{r};{g};{b}m{text}\033[0m"

def callback(outdata, frames, time_info, status):
    global start_idx, lyric_index, last_lyric_index, displayed_letters, current_lyric_text, current_lyric_start, next_lyric_time
    if status: print(status, file=sys.stderr)

    chunk = data[start_idx:start_idx+frames]
    if len(chunk) < frames: outdata[:len(chunk),0]=chunk; outdata[len(chunk):]=0; raise sd.CallbackStop
    else: outdata[:,0] = chunk

    play_time = start_idx / samplerate
    # Hentikan playback jika mencapai END_TIME
    if play_time >= END_TIME:
        outdata[:] = 0
        raise sd.CallbackStop
    if lyrics:
        while lyric_index + 1 < len(lyrics) and play_time >= lyrics[lyric_index + 1][0]:
            lyric_index += 1

    step = max(1, len(chunk)//columns)
    levels = np.abs(chunk[::step]); levels = smooth(levels, window=6)
    levels = np.interp(np.clip(levels,0,1), [0,1], [0,center-1]).astype(int)
    hue = [0.15,0.3,0.6,0.8][int((play_time*0.2)%4)]; r,g,b = hsv_to_rgb(hue,0.5,0.9)

    screen=[]
    for row in range(center*2):
        line=[]
        for lvl in levels:
            if row==center: line.append(colorize("─",r,g,b))
            elif row<center and (center-row)<=lvl: line.append(colorize("█",r,g,b))
            elif row>center and (row-center)<=lvl: line.append(colorize("█",r,g,b))
            else: line.append(" ")
        screen.append("".join(line))

    # === LOGIKA TRANSISI LIRIK SYNC DENGAN WAKTU DAN JEDA 1 DETIK ===
    if lyrics:
        # 1. Cek apakah lirik telah berganti
        if lyric_index != last_lyric_index:
            last_lyric_index = lyric_index
            current_lyric_start = lyrics[lyric_index][0]
            current_lyric_text = lyrics[lyric_index][1]
            displayed_letters = 0
            if lyric_index + 1 < len(lyrics):
                next_lyric_time = lyrics[lyric_index + 1][0]
            else:
                next_lyric_time = current_lyric_start + 3
        # 2. Durasi typing harus selesai 0.5 detik sebelum lirik berikutnya
        now = play_time
        typing_until = max(current_lyric_start, next_lyric_time - 0.5)  # Finish typing 0.5 detik sblm lirik berikutnya
        duration = typing_until - current_lyric_start
        n_letters = max(1, len(current_lyric_text))
        if duration > 0:
            rel = (now - current_lyric_start) / duration
            rel = min(max(rel, 0.0), 1.0)
            displayed_letters = int(rel * n_letters)
        else:
            displayed_letters = n_letters
        displayed_letters = min(displayed_letters, n_letters)
        lyric_so_far = current_lyric_text[:displayed_letters]
        if displayed_letters < n_letters:
            # Masih efek mengetik
            if lyric_so_far:
                block = pyfiglet.figlet_format(
                    lyric_so_far, font='slant', width=term_columns
                )
            else:
                block = ""
        else:
            # Efek typing selesai, tampilkan block penuh hingga lirik next masuk
            block = pyfiglet.figlet_format(
                current_lyric_text, font='slant', width=columns
            )
        # Apapun hasil block-art, tetap wrap baris & warnai italic (warna RGB dinamis seperti sebelumnya)
        if block:
            block = "\n".join(f"\033[3m\033[38;2;{r};{g};{b}m" + line[:columns] + "\033[0m" for line in block.splitlines())
        screen.append("\n" + block)
    # ===============================================

    sys.stdout.write("\033[H\033[J" + "\n".join(screen)); sys.stdout.flush()
    start_idx += frames

try:
    sys.stdout.write("\033[?25l"); sys.stdout.flush() # Sembunyikan kursor
    with sd.OutputStream(channels=1, samplerate=samplerate, callback=callback, blocksize=BLOCKSIZE, latency="low"):
        # Hitung durasi playback berdasarkan END_TIME
        end_idx = int(END_TIME * samplerate)
        playback_duration = min((len(data) - start_idx) / samplerate, (end_idx - start_idx) / samplerate)
        sd.sleep(int(playback_duration * 1000))
except KeyboardInterrupt: print("\nKeluar.")
finally:
    sys.stdout.write("\033[?25h"); sys.stdout.flush() # Tampilkan lagi kursor
