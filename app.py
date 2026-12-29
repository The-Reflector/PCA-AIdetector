"""PCA AI Camera: detect, track, name and alarm on People, Cars/vehicles and Animals.

Pipeline: upload -> YOLO detection -> ByteTrack IDs -> one entity per ID -> alarm rules -> log.
"""
import hashlib
import os
import tempfile
import threading
import time
from datetime import datetime, timezone

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install at runtime
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")

import cv2
import imageio_ffmpeg
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

# COCO class id -> (category, label). Add a new object type with one line.
PCA_CLASSES = {
    0: ("person", "Person"),
    2: ("vehicle", "Car"),
    3: ("vehicle", "Motorcycle"),
    5: ("vehicle", "Bus"),
    7: ("vehicle", "Truck"),
    15: ("animal", "Cat"),
    16: ("animal", "Dog"),
}
CATEGORIES = list(dict.fromkeys(cat for cat, _ in PCA_CLASSES.values()))
PLURAL = {"person": "People", "vehicle": "Vehicles", "animal": "Animals"}
SEVERITIES = ["Silent Log", "Notification", "Active Deterrent"]
SEVERITY_COLOR = dict(zip(SEVERITIES, ["gray", "orange", "red"]))
MAX_WIDTH, MAX_ENTITIES, MAX_ALARMS, MAX_UPLOAD_MB = 640, 150, 200, 100

st.set_page_config(page_title="PCA AI Camera", page_icon="📷", layout="wide")
torch.set_num_threads(2)


# ---------- Cached resources and session state ----------
@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model(mode):
    """One model per mode, so tracker callbacks never leak into image detection."""
    return YOLO("yolo26n.pt")


@st.cache_resource
def inference_lock():
    """The cached model is shared by all visitors; process one job at a time."""
    return threading.Lock()


def init_state():
    # Plain dicts and lists, easy to move into SQLite tables later
    defaults = {"entities": {}, "counters": {}, "index": {}, "alarms": [],
                "last_fired": {}, "result": None, "nonce": 0}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def clear_session():
    nonce = st.session_state.nonce
    st.session_state.clear()
    st.session_state.nonce = nonce + 1  # new key resets the file uploader


def display_name(e):
    return e["name"] or e["default"]


# ---------- Detection and entity registry ----------
def resize(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_WIDTH / w)
    # H.264 requires even width and height
    size = (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def crop(frame, box):
    x1, y1, x2, y2 = box
    img = Image.fromarray(cv2.cvtColor(frame[y1:y2 + 1, x1:x2 + 1], cv2.COLOR_BGR2RGB))
    img.thumbnail((200, 200))
    return img


def get_entity(key, class_id, frame, box, video_time):
    """key = (file hash, track id). Re-analyzing a file reuses names and alarm settings."""
    s = st.session_state
    eid = s.index.get(key)
    if eid is None:
        if len(s.entities) >= MAX_ENTITIES:
            return None
        category, label = PCA_CLASSES[class_id]
        s.counters[label] = s.counters.get(label, 0) + 1
        eid = s.index[key] = len(s.entities) + 1
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        s.entities[eid] = {
            "id": eid, "category": category, "default": f"{label} #{s.counters[label]}",
            "name": "", "thumb": crop(frame, box), "appearances": 1,
            "seen": stamp + (f" (video {video_time:.1f}s)" if video_time is not None else ""),
            "alarm": False, "severity": "Notification", "cooldown": 30,
        }
    return s.entities[eid]


def draw(frame, box, e):
    x1, y1, x2, y2 = box
    color = (0, 0, 255) if e["alarm"] else (0, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, display_name(e), (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


# ---------- Alarms ----------
def check_alarm(e, frame, box, now, fired, banner):
    """An entity's own alarm overrides its category rule; cooldown applies per entity."""
    s = st.session_state
    cat = e["category"]
    if e["alarm"]:
        severity, cooldown = e["severity"], e["cooldown"]
    elif s.get(f"on_{cat}"):
        severity = s[f"sev_{cat}"]
        cooldown = s[f"min_{cat}"] * 60 + s[f"sec_{cat}"]
    else:
        return
    last = fired.get(e["id"])
    if last is not None and now - last < cooldown:
        return
    fired[e["id"]] = now
    s.alarms.append({"time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                     "eid": e["id"], "severity": severity, "snap": crop(frame, box)})
    del s.alarms[:-MAX_ALARMS]
    message = f"Alarm: {display_name(e)} ({cat}) detected"
    if severity == "Notification":
        st.toast(message, icon="🔔")
    elif severity == "Active Deterrent":
        st.toast(message, icon="🚨")
        banner.error(message, icon="🚨")


def handle(frame, detections, file_hash, now, fired, banner, video_time=None):
    """Register every detection, then raise alarms and draw boxes on the frame."""
    clean, found = frame.copy(), []
    for track_id, class_id, xyxy in detections:
        h, w = frame.shape[:2]
        box = tuple(int(v) for v in np.clip(xyxy, 0, [w - 1, h - 1, w - 1, h - 1]))
        e = get_entity((file_hash, track_id), class_id, clean, box, video_time)
        if e:
            check_alarm(e, clean, box, now, fired, banner)
            draw(frame, box, e)
            found.append((e["id"], box))
    return found


def process_image(data, file_hash, conf, banner):
    img = ImageOps.exif_transpose(Image.open(data)).convert("RGB")
    frame = resize(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    with inference_lock():
        boxes = load_model("image").predict(
            frame, conf=conf, classes=list(PCA_CLASSES), verbose=False)[0].boxes
    detections = [(i, int(c), b) for i, (c, b) in
                  enumerate(zip(boxes.cls.tolist(), boxes.xyxy.tolist()))]
    found = handle(frame.copy(), detections, file_hash, time.time(),
                   st.session_state.last_fired, banner)
    return {"kind": "image", "frame": frame, "boxes": found}


def process_video(upload, file_hash, conf, every_n, banner):
    paths, cap, writer = [], None, None
    progress = st.progress(0.0, "Waiting for the processor...")
    try:
        suffix = os.path.splitext(upload.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as src:
            paths.append(src.name)
            src.write(upload.getbuffer())
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as dst:
            paths.append(dst.name)

        cap = cv2.VideoCapture(paths[0])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fired, last_seen, index = {}, {}, 0
        gap = max(2.0, 3 * every_n / fps)  # absence that counts as a new appearance

        with inference_lock():
            model = load_model("video")
            # Forget the previous video's tracks and restart track IDs
            for tracker in getattr(model.predictor, "trackers", []):
                tracker.reset()
            while cap.grab():
                index += 1
                if (index - 1) % every_n:
                    continue  # skipped frames are never decoded to an image
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                frame, t = resize(frame), (index - 1) / fps
                boxes = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                    conf=conf, classes=list(PCA_CLASSES), verbose=False)[0].boxes
                detections = []
                if boxes.id is not None:
                    detections = list(zip(boxes.id.int().tolist(),
                                          boxes.cls.int().tolist(), boxes.xyxy.tolist()))
                # Alarm cooldowns follow the video's own clock
                for eid, _ in handle(frame, detections, file_hash, t, fired, banner, t):
                    e = st.session_state.entities[eid]
                    if eid not in last_seen:
                        e["appearances"] = 1
                    elif t - last_seen[eid] > gap:
                        e["appearances"] += 1
                    last_seen[eid] = t
                if writer is None:
                    writer = imageio_ffmpeg.write_frames(
                        paths[1], (frame.shape[1], frame.shape[0]), fps=fps / every_n,
                        codec="libx264", pix_fmt_in="bgr24", macro_block_size=2,
                        output_params=["-movflags", "+faststart"])
                    writer.send(None)
                writer.send(np.ascontiguousarray(frame))
                if total > 0:
                    progress.progress(min(index / total, 1.0), f"Frame {index} of {total}")
        if writer is None:
            raise ValueError("No readable frames. Try an H.264 MP4 file.")
        writer.close()
        writer = None
        with open(paths[1], "rb") as f:
            return {"kind": "video", "data": f.read()}
    finally:  # always release handles and delete temp files
        if writer:
            writer.close()
        if cap:
            cap.release()
        for path in paths:
            if os.path.exists(path):
                os.remove(path)
        progress.empty()


# ---------- UI callbacks ----------
def rename(eid):
    st.session_state.entities[eid]["name"] = st.session_state[f"name_{eid}"].strip()


def sync(eid, field):
    st.session_state.entities[eid][field] = st.session_state[f"{field}_{eid}"]


init_state()
s = st.session_state
st.title("PCA AI Camera")
st.caption("Detect, name and watch people, cars and animals in photos and video.")

with st.sidebar:
    st.header("Upload")
    upload = st.file_uploader("Image or video", key=f"up_{s.nonce}",
                              type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])
    run = st.button("Analyze", type="primary", disabled=upload is None)
    st.header("Settings")
    conf = st.slider("Confidence", 0.1, 0.9, 0.35, 0.05)
    every_n = st.slider("Process every Nth frame", 1, 10, 4)
    st.header("Global alarm rules")
    for cat in CATEGORIES:
        with st.expander(f"{PLURAL.get(cat, cat.title())} rule"):
            st.toggle(f"Alert on any {cat.title()}", key=f"on_{cat}")
            st.selectbox("Severity", SEVERITIES, index=1, key=f"sev_{cat}")
            left, right = st.columns(2)
            left.number_input("Cooldown min", 0, 60, 0, key=f"min_{cat}")
            right.number_input("Cooldown sec", 0, 59, 30, key=f"sec_{cat}")

live, gallery, logs = st.tabs(["Live Analysis", "PCA Gallery & Naming", "Alarm Logs"])

with live:
    kpis = st.container()  # filled after processing so the numbers are current
    banner = st.empty()
    if run and upload:
        if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File is over {MAX_UPLOAD_MB} MB. Upload a shorter or smaller clip.")
        else:
            file_hash = hashlib.sha1(upload.getbuffer()).hexdigest()
            s.result = None  # free the old preview before processing
            try:
                if upload.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    s.result = process_image(upload, file_hash, conf, banner)
                else:
                    with st.spinner("Tracking objects..."):
                        s.result = process_video(upload, file_hash, conf, every_n, banner)
            except Exception as error:
                st.error(f"Could not process this file: {error}")

    totals = [("Total unique PCAs", len(s.entities))]
    totals += [(PLURAL.get(c, c.title()), sum(e["category"] == c for e in s.entities.values()))
               for c in CATEGORIES]
    totals.append(("Alarms triggered", len(s.alarms)))
    for col, (label, value) in zip(kpis.columns(len(totals)), totals):
        col.metric(label, value)
    if len(s.entities) >= MAX_ENTITIES:
        st.warning("Entity limit reached. Clear the session to record new ones.")

    if s.result is None:
        st.info("Upload an image or video in the sidebar, then select Analyze.")
    elif s.result["kind"] == "image":
        view = s.result["frame"].copy()  # redrawn each run, so renames show at once
        for eid, box in s.result["boxes"]:
            draw(view, box, s.entities[eid])
        st.image(view, channels="BGR", width="stretch")
        if not s.result["boxes"]:
            st.write("Nothing detected. Try lowering the confidence.")
    else:
        st.video(s.result["data"])
        st.caption("Analyze the same file again to burn new names into the video.")

with gallery:
    if not s.entities:
        st.info("Detected people, vehicles and animals will appear here.")
    columns = st.columns(3)
    for n, (eid, e) in enumerate(s.entities.items()):
        with columns[n % 3].container(border=True):
            st.image(e["thumb"])
            st.subheader(display_name(e))
            st.badge(f"{e['default']} · {e['category']}", color="blue")
            st.caption(f"Appearances: {e['appearances']}. First seen {e['seen']}")
            with st.form(f"form_{eid}", border=False):
                st.text_input("Name", value=e["name"], key=f"name_{eid}",
                              placeholder="Dad's SUV", max_chars=40)
                st.form_submit_button("Save name", on_click=rename, args=(eid,))
            for field in ("alarm", "severity", "cooldown"):
                s.setdefault(f"{field}_{eid}", e[field])
            st.toggle("Alarm Active", key=f"alarm_{eid}", on_change=sync, args=(eid, "alarm"))
            st.selectbox("Severity", SEVERITIES, key=f"severity_{eid}",
                         on_change=sync, args=(eid, "severity"))
            st.number_input("Cooldown (seconds)", 0, 3600, key=f"cooldown_{eid}",
                            on_change=sync, args=(eid, "cooldown"))

with logs:
    st.button("Clear Session", on_click=clear_session)
    if not s.alarms:
        st.info("No alarms yet. Turn on a rule, then analyze a file.")
    for alarm in reversed(s.alarms):  # newest first
        e = s.entities[alarm["eid"]]
        pic, text = st.columns([1, 5])
        pic.image(alarm["snap"], width=100)
        text.write(f"**{display_name(e)}** ({e['category']}) at {alarm['time']}")
        text.badge(alarm["severity"], color=SEVERITY_COLOR[alarm["severity"]])
