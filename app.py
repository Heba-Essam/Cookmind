import glob, json, subprocess, tempfile
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from transformers import VideoMAEModel
import yt_dlp
import requests

class CookMindGRU2(nn.Module):
    def __init__(self, num_verbs, num_nouns):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(768, 256, 3, batch_first=True, dropout=0.3)
        self.verb_head = nn.Linear(256, num_verbs)
        self.noun_head = nn.Linear(256, num_nouns)

    def forward(self, x):
        out, _ = self.gru(self.drop(self.norm(x)))
        out = self.drop(out)
        return self.verb_head(out), self.noun_head(out)

@st.cache_resource(show_spinner="Loading models...")
def load_models():
    ck = torch.load("cookmind_Gru2.pt", map_location="cpu")
    gru = CookMindGRU2(ck["num_verbs"], ck["num_nouns"])
    gru.load_state_dict(ck["gru"])
    mae = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
    with open("classes.json") as f:
        names = json.load(f)
    return mae.eval(), gru.eval(), names

def download(url, folder):
    opts = {"format": "bv*[height<=480]/b[height<=480]/b",
            "outtmpl": f"{folder}/video.%(ext)s",
            "noplaylist": True, "max_filesize": 200_000_000}
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([url])
    files = glob.glob(f"{folder}/video.*")
    if not files:
        raise ValueError("Nothing was downloaded (the video may be too large).")
    return files[0]

def read_frames(path, seconds):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-t", str(seconds),
           "-vf", "fps=8,scale=224:224", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 224, 224, 3)

@torch.inference_mode()
def analyze(path, seconds):
    mae, gru, names = load_models()
    frames = read_frames(path, seconds)
    starts = range(0, len(frames) - 15, 8)   # 2 s clips, every 1 s
    if not starts:
        raise ValueError("The video must be at least 2 seconds long.")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    feats, bar = [], st.progress(0.0, "Analyzing...")
    for i, s in enumerate(starts):
        x = torch.from_numpy(frames[s:s + 16].copy()).permute(0, 3, 1, 2)[None].float() / 255
        hs = mae(pixel_values=(x - mean) / std, output_hidden_states=True).hidden_states
        feats.append((sum(hs[-4:]) / 4).mean(1))   # same features as training
        bar.progress((i + 1) / len(starts), "Analyzing...")
    bar.empty()
    lv, ln = gru(torch.cat(feats)[None])
    return lv.sigmoid()[0].numpy(), ln.sigmoid()[0].numpy(), names

def segments(binary, names, min_len=3, max_gap=2):
    segs = []
    for c in range(binary.shape[1]):
        on = np.where(binary[:, c])[0]
        if len(on) == 0:
            continue
        start = prev = on[0]
        for t in list(on[1:]) + [None]:
            if t is None or t - prev > max_gap + 1:
                if prev - start + 1 >= min_len:
                    segs.append((names.get(str(c), str(c)), int(start), int(prev) + 1))
                start = t
            prev = t
    return sorted(segs, key=lambda s: s[1])

def mmss(s):
    return f"{s // 60:02d}:{s % 60:02d}"

@st.cache_data(show_spinner="Writing the summary...")
def summarize(timeline):
    r = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={"Authorization": f"Bearer {st.secrets['GEMINI_API_KEY']}"},
        json={"model": "gemini-3.5-flash-lite",
              "messages": [
                  {"role": "system", "content": "Summarize this cooking video in one short paragraph "
                   "of plain English, using only the detected actions and objects. The detections can "
                   "be wrong, so don't invent a dish or steps, and say 'appears to' when unsure."},
                  {"role": "user", "content": timeline}]},
        timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

st.title("CookMind")
tab1, tab2 = st.tabs(["Upload a video", "Paste a link"])
file = tab1.file_uploader("Cooking video", type=["mp4", "mov", "avi", "mkv", "webm"])
url = tab2.text_input("Video link (YouTube or a direct .mp4 link)")
seconds = st.slider("Seconds to analyze (shorter is faster)", 10, 180, 60)
thr = st.slider("Confidence threshold", 0.1, 0.9, 0.5, 0.05)

if st.button("Analyze", type="primary"):
    st.session_state.pop("result", None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if url.startswith(("http://", "https://")):
                with st.spinner("Downloading..."):
                    path = download(url, tmp)
            elif file:
                path = f"{tmp}/upload"
                with open(path, "wb") as f:
                    f.write(file.getbuffer())
            else:
                st.warning("Upload a video or paste a link first.")
                st.stop()
            st.session_state.result = analyze(path, seconds)
    except Exception as e:
        st.error(f"Could not analyze this video: {e}")

if "result" in st.session_state:
    pv, pn, names = st.session_state.result
    verbs = segments(pv >= thr, names["verbs"])
    nouns = segments(pn >= thr, names["nouns"])
    rows = []
    for v, s, e in verbs:
        objs = sorted({n for n, a, b in nouns if min(e, b) - max(s, a) >= 0.5 * (e - s)})
        rows.append({"Start": mmss(s), "End": mmss(e), "Action": v, "Objects": ", ".join(objs)})
    if rows:
        step = max(1, len(rows) // 80)
        text = "\n".join(f"{r['Start']}-{r['End']} {r['Action']} ({r['Objects']})" for r in rows[::step])
        st.subheader("Summary")
        try:
            st.write(summarize(text))
        except Exception as e:
            st.error(f"Summary unavailable: {e}")
        st.subheader("Timeline")
        st.dataframe(rows, hide_index=True)
    else:
        st.info("No clear actions found. Try lowering the threshold.")
