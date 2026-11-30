import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from pathlib import Path
from collections import Counter
import base64
import csv
import io
import json
import random
import time
import uuid
import zipfile

# ==========================================
# DRONE VISION AI
# ==========================================

APP_VERSION = "1.4.1"

MIN_FEEDBACK = 4
TRAIN_COOLDOWN = 30
MAX_BATCH = 50

st.set_page_config(
    page_title="Drone Vision AI",
    page_icon="🛰️",
    layout="wide",
)

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "keras_model.h5"
MODEL_LEARNED_PATH = BASE_DIR / "keras_model_learned.h5"
LABELS_PATH = BASE_DIR / "labels.txt"
EXTRA_LABELS_PATH = BASE_DIR / "labels_extra.txt"
LABEL_RENAMES_PATH = BASE_DIR / "label_renames.json"
CAMO_PATH = BASE_DIR / "flecktarn.jpg"
BANNER_PATH = BASE_DIR / "drone_banner.png"

SAVED_IMAGES_DIR = BASE_DIR / "saved_images"
SAVED_IMAGES_DIR.mkdir(exist_ok=True)
SAVED_INDEX_PATH = SAVED_IMAGES_DIR / "index.json"

FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES_DIR = FEEDBACK_DIR / "images"
FEEDBACK_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"
TRAINING_STATS_PATH = FEEDBACK_DIR / "training_stats.json"

FEEDBACK_FIELDS = [
    "id", "timestamp", "image_file", "predicted", "correct",
    "confidence", "hash", "source", "deleted",
]

IMAGE_SIZE = (224, 224)

ACCENTS = {
    "Oliv": ("#89965d", "#bdc98b"),
    "Bernstein": ("#c9963f", "#e8c46a"),
    "Eisblau": ("#5f8fa8", "#9cc6dc"),
    "Signalrot": ("#a85f52", "#d99b8c"),
}


# ==========================================
# HILFSFUNKTIONEN
# ==========================================

def active_model_path() -> Path:

    if MODEL_LEARNED_PATH.exists():
        return MODEL_LEARNED_PATH

    return MODEL_PATH


def clear_prediction_cache():

    for key in list(st.session_state.keys()):

        if key.endswith(("_scores", "_phase", "_corr")):
            st.session_state.pop(key, None)


def confidence_class(value: float) -> str:

    if value >= 70:
        return "conf-high"

    if value >= 40:
        return "conf-mid"

    return "conf-low"


def confidence_color(value: float) -> str:

    if value >= 70:
        return "#a9d472"

    if value >= 40:
        return "#f0b954"

    return "#f08a70"


def image_to_data_uri(image: Image.Image) -> str:

    buffer = io.BytesIO()

    image.convert("RGB").save(buffer, format="JPEG", quality=88)

    return "data:image/jpeg;base64," + base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def load_upright(data: bytes) -> Image.Image:

    image = Image.open(io.BytesIO(data))

    return ImageOps.exif_transpose(image).convert("RGB")


@st.cache_data(show_spinner=False)
def banner_uri() -> str:

    return image_to_data_uri(Image.open(BANNER_PATH))


def model_version() -> str:

    path = active_model_path()

    if not path.exists():
        return "—"

    return time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))


# ==========================================
# FLECKTARN HINTERGRUND
# ==========================================

if CAMO_PATH.exists():

    image_data = base64.b64encode(CAMO_PATH.read_bytes()).decode("utf-8")

    background_css = f"""
        background-image:
            linear-gradient(
                rgba(10, 14, 9, 0.88),
                rgba(10, 14, 9, 0.88)
            ),
            url("data:image/jpeg;base64,{image_data}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """

else:
    background_css = "background-color: #1e241c;"


# ==========================================
# DESIGN
# ==========================================

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --olive: #89965d;
    --olive-bright: #bdc98b;
    --panel: rgba(20, 25, 18, 0.97);
    --text: #f4f6ec;
    --muted: #cbd1bd;
    --line: #5c6849;
}}

.stApp {{
    {background_css}
    color: var(--text);
    font-family: 'Inter', sans-serif;
}}

.block-container {{
    max-width: 1180px;
    padding-top: 1rem;
    padding-bottom: 3rem;
}}

h1, h2, h3 {{
    font-family: 'Barlow Condensed', sans-serif !important;
    letter-spacing: 0.7px;
}}

.hud {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: rgba(12, 16, 10, 0.96);
    border: 1px solid var(--line);
    border-left: 4px solid var(--olive);
    border-radius: 12px;
    padding: 11px 16px;
    margin-bottom: 12px;
}}

.hud-left {{ display: flex; align-items: center; gap: 10px; }}

.hud-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--olive-bright);
    animation: pulse 2.2s infinite;
}}

@keyframes pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(189, 201, 139, 0.6); }}
    70% {{ box-shadow: 0 0 0 9px rgba(189, 201, 139, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(189, 201, 139, 0); }}
}}

.hud-title {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: 2.2px;
    color: #ffffff;
}}

.hud-sub {{
    font-size: 10px;
    letter-spacing: 2px;
    color: #c4cab6;
    font-weight: 600;
}}

.hud-right {{
    display: flex;
    gap: 14px;
    font-size: 10px;
    letter-spacing: 1.5px;
    color: #d2d8c4;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}}

.banner-strip {{
    width: 100%;
    height: 118px;
    object-fit: cover;
    border-radius: 12px;
    border: 1px solid var(--line);
    margin-bottom: 14px;
    display: block;
}}

.status-banner {{
    border-radius: 11px;
    padding: 11px 15px;
    margin-bottom: 13px;
    font-size: 13px;
    font-weight: 700;
}}

.status-banner.error {{
    background: #5a241d;
    border: 1px solid #e07a63;
    color: #ffe6df;
}}

.panel {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,.35);
}}

.panel-title {{
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 12px;
    color: #ffffff;
}}

.panel-title.small {{ font-size: 16px; margin-bottom: 8px; }}

.metric-label {{
    font-size: 11px;
    color: #d5dbc7;
    letter-spacing: 1.6px;
    font-weight: 700;
}}

.prediction {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 38px;
    font-weight: 700;
    color: #e9f3d0;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
    text-shadow: 0 2px 6px rgba(0,0,0,.55);
}}

.prediction.conf-high {{ color: #d6f4a4; }}
.prediction.conf-mid {{ color: #ffd479; }}
.prediction.conf-low {{ color: #ff9d84; }}

.small-note {{
    font-size: 12.5px;
    color: #d3d8c6;
    font-weight: 500;
    line-height: 1.5;
}}

.badge-learned, .badge-confirm, .badge-low, .badge-unsure {{
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

.badge-learned {{
    background: #2f3d1f;
    border: 1px solid #a8c47a;
    color: #e2f2c6;
}}

.badge-confirm {{
    background: #24301d;
    border: 1px solid #8fae66;
    color: #dff0c0;
}}

.badge-low {{
    background: #4a2419;
    border: 1px solid #e07a63;
    color: #ffdcd2;
}}

.badge-unsure {{
    background: #3b3418;
    border: 1px solid #c7a94f;
    color: #f7e9b2;
}}

.frame {{
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--line);
    background: #0f130c;
    margin-bottom: 10px;
}}

.frame img {{ display: block; width: 100%; }}

.corner {{
    position: absolute;
    width: 20px;
    height: 20px;
    border: 2px solid #d3e0ab;
    opacity: 0.95;
}}

.corner.tl {{ top: 10px; left: 10px; border-right: 0; border-bottom: 0; }}
.corner.tr {{ top: 10px; right: 10px; border-left: 0; border-bottom: 0; }}
.corner.bl {{ bottom: 10px; left: 10px; border-right: 0; border-top: 0; }}
.corner.br {{ bottom: 10px; right: 10px; border-left: 0; border-top: 0; }}

.crosshair {{
    position: absolute;
    top: 50%;
    left: 50%;
    width: 26px;
    height: 26px;
    margin: -13px 0 0 -13px;
    border: 1px solid rgba(255, 255, 255, 0.7);
    border-radius: 50%;
}}

.crosshair::before,
.crosshair::after {{
    content: "";
    position: absolute;
    background: rgba(255, 255, 255, 0.7);
}}

.crosshair::before {{ left: 50%; top: -7px; width: 1px; height: 5px; }}
.crosshair::after {{ left: 50%; bottom: -7px; width: 1px; height: 5px; }}

.chip {{
    position: absolute;
    left: 12px;
    bottom: 12px;
    background: rgba(6, 9, 5, 0.95);
    border: 1.5px solid #cfe0a6;
    color: #f6fbe8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.2px;
    padding: 5px 11px;
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
}}

.scanline {{
    position: absolute;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #e4f2bc, transparent);
    box-shadow: 0 0 14px #d3e0ab;
    animation: scan 1.5s linear infinite;
}}

@keyframes scan {{
    0% {{ top: 4%; }}
    50% {{ top: 94%; }}
    100% {{ top: 4%; }}
}}

.bar-row {{ margin-bottom: 11px; }}

.bar-head {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 13px;
    font-weight: 600;
    color: #eef2e3;
    margin-bottom: 4px;
}}

.bar-value {{
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    color: #ffffff;
}}

.bar-track {{
    height: 9px;
    background: #151b12;
    border: 1px solid #3d4632;
    border-radius: 5px;
    overflow: hidden;
}}

.bar-fill {{ height: 100%; border-radius: 4px; }}

.neighbor-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 8px 0 12px 0;
}}

.neighbor {{
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
    background: #0f130c;
}}

.neighbor img {{ display: block; width: 100%; height: 78px; object-fit: cover; }}

.neighbor span {{
    display: block;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 6px;
    color: #e9f0da;
    font-variant-numeric: tabular-nums;
}}

.zone-panel {{
    background: rgba(52, 45, 24, 0.97);
    border: 1px solid #8a7740;
    border-left: 4px solid #e5c46a;
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
}}

.zone-panel .panel-title {{ color: #fff2c9; }}
.zone-panel .small-note {{ color: #ece0c0; }}

.train-zone {{
    background: rgba(52, 45, 24, 0.97);
    border: 1px solid #8a7740;
    border-radius: 14px;
    padding: 16px 18px;
    margin: 4px 0 20px 0;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
}}

.train-metric-label {{
    font-size: 10px;
    letter-spacing: 1.5px;
    color: #e2d3a8;
    font-weight: 700;
}}

.train-metric-value {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 31px;
    font-weight: 700;
    color: #ffdf95;
    line-height: 1.15;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

.dup-flag {{
    display: inline-block;
    background: #4a3f1f;
    border: 1px solid #c7a94f;
    color: #f7e9b2;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 2px 7px;
    border-radius: 5px;
    margin-bottom: 4px;
}}

div[data-testid="stFileUploader"] {{
    background: #1c2219;
    border: 1px dashed #a8bd7c;
    border-radius: 13px;
    padding: 14px;
}}

.stButton > button {{
    background: var(--olive);
    color: #0b0f08;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
}}

.stButton > button:hover {{
    background: var(--olive-bright);
    color: #0b0f08;
}}

div[data-testid="stDownloadButton"] > button {{
    background: var(--olive);
    color: #0b0f08;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
    width: 100%;
}}

div[data-testid="stDownloadButton"] > button:hover {{
    background: var(--olive-bright);
    color: #0b0f08;
}}

div[data-testid="stImage"] img {{ border-radius: 10px; }}

hr {{ border-color: #4d573f; }}

footer {{ visibility: hidden; }}

section[data-testid="stSidebar"] {{
    background: rgba(12, 16, 10, 0.98);
    border-right: 1px solid var(--line);
}}

section[data-testid="stSidebar"] * {{
    color: #e8ecdf;
}}

@media (max-width: 700px) {{

    div[data-testid="stHorizontalBlock"] {{ flex-direction: column; gap: 0.6rem; }}

    .block-container {{ padding-left: 0.7rem; padding-right: 0.7rem; }}

    .hud {{ flex-direction: column; align-items: flex-start; gap: 6px; }}

    .hud-right {{ flex-wrap: wrap; }}

    .banner-strip {{ height: 78px; }}

    .train-zone {{ grid-template-columns: 1fr; }}

    .prediction {{ font-size: 32px; }}

    .neighbor-row {{ grid-template-columns: repeat(2, 1fr); }}
}}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SEITENLEISTE
# ==========================================

with st.sidebar:

    st.markdown("### EINSTELLUNGEN")

    accent_name = st.radio(
        "Akzentfarbe",
        options=list(ACCENTS.keys()),
        index=list(ACCENTS.keys()).index(
            st.session_state.get("accent_name", "Oliv")
        ),
    )

    st.session_state["accent_name"] = accent_name

    st.session_state["auto_analyze"] = st.checkbox(
        "Automatisch analysieren",
        value=st.session_state.get("auto_analyze", False),
        help="Ohne Haken startet die Analyse erst per Knopfdruck."
    )

    st.session_state["learn_threshold"] = st.slider(
        "Empfindlichkeit der Erinnerung",
        min_value=0.70,
        max_value=0.99,
        value=st.session_state.get("learn_threshold", 0.88),
        step=0.01
    )

    with st.expander("Erweitertes Training"):

        st.session_state["train_epochs"] = st.slider(
            "Epochen", 5, 30, st.session_state.get("train_epochs", 14)
        )

        st.session_state["train_lr"] = st.select_slider(
            "Lernrate",
            options=[0.0001, 0.0005, 0.001, 0.002],
            value=st.session_state.get("train_lr", 0.001)
        )

        st.session_state["train_aug"] = st.slider(
            "Varianten pro Bild", 2, 12, st.session_state.get("train_aug", 8)
        )

        st.session_state["train_val_share"] = st.slider(
            "Anteil Prüfbilder", 0.15, 0.4,
            st.session_state.get("train_val_share", 0.25), 0.05
        )

        st.session_state["train_unfreeze"] = st.checkbox(
            "Obere Schichten mitlösen",
            value=st.session_state.get("train_unfreeze", True)
        )

    st.divider()

    st.caption(
        "Korrekturen und trainiertes Modell liegen im Projektordner "
        "und müssen für dauerhafte Speicherung ins Repo."
    )

    st.caption(f"Version {APP_VERSION}")

accent_main, accent_bright = ACCENTS[accent_name]

st.markdown(f"""
<style>
:root {{
    --olive: {accent_main};
    --olive-bright: {accent_bright};
}}
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODELL
# ==========================================

@st.cache_resource
def load_model(path_string):

    return tf.keras.models.load_model(path_string, compile=False)


def last_dense_index(model):

    for index in range(len(model.layers) - 1, -1, -1):

        if isinstance(model.layers[index], tf.keras.layers.Dense):
            return index

    return len(model.layers) - 1


def build_prefix(model, cut, freeze=False):

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))

    x = inputs
    used = []

    for layer in model.layers[:cut]:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        if freeze:
            layer.trainable = False

        x = layer(x)
        used.append(layer)

    return inputs, x, used


@st.cache_resource
def get_embedder(path_string):

    model = load_model(path_string)

    cut = max(last_dense_index(model), 1)

    try:

        inputs, output, _ = build_prefix(model, cut)

        embedder = tf.keras.Model(inputs, output)

        embedder.predict(
            np.zeros((1, 224, 224, 3), dtype=np.float32), verbose=0
        )

        return "deep", embedder

    except Exception:
        return "pixel", None


# ==========================================
# LABELS
# ==========================================

def _read_label_file(path: Path):

    labels = []

    if not path.exists():
        return labels

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split(maxsplit=1)

            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1])
            else:
                labels.append(line)

    return labels


def _load_renames():

    if LABEL_RENAMES_PATH.exists():

        try:
            return json.loads(LABEL_RENAMES_PATH.read_text())
        except Exception:
            return {}

    return {}


def _save_renames(mapping):

    LABEL_RENAMES_PATH.write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2)
    )


def _raw_labels():

    labels = _read_label_file(LABELS_PATH)

    for extra in _read_label_file(EXTRA_LABELS_PATH):

        if extra not in labels:
            labels.append(extra)

    return labels


@st.cache_data(show_spinner=False)
def load_labels():

    renames = _load_renames()

    result = []

    for label in _raw_labels():

        name = renames.get(label, label)

        if name not in result:
            result.append(name)

    return result


def refresh_labels():

    load_labels.clear()


def add_extra_label(label: str):

    if label in load_labels():
        return

    with open(EXTRA_LABELS_PATH, "a", encoding="utf-8") as file:
        file.write(label + "\n")

    refresh_labels()


def rename_label(old, new):

    rows = load_feedback(include_deleted=True)

    for row in rows:

        if row["correct"] == old:
            row["correct"] = new

        if row["predicted"] == old:
            row["predicted"] = new

    rewrite_feedback(rows)

    extras = _read_label_file(EXTRA_LABELS_PATH)

    if old in extras:

        extras[extras.index(old)] = new

        EXTRA_LABELS_PATH.write_text("\n".join(extras) + "\n")

    else:

        mapping = _load_renames()
        mapping[old] = new
        _save_renames(mapping)

    refresh_labels()


def merge_label(source, target):

    rows = load_feedback(include_deleted=True)

    for row in rows:

        if row["correct"] == source:
            row["correct"] = target

    rewrite_feedback(rows)

    extras = _read_label_file(EXTRA_LABELS_PATH)

    if source in extras:

        extras.remove(source)

        EXTRA_LABELS_PATH.write_text(
            "\n".join(extras) + "\n" if extras else ""
        )

    else:

        mapping = _load_renames()
        mapping[source] = target
        _save_renames(mapping)

    refresh_labels()


def remove_label(label):

    extras = _read_label_file(EXTRA_LABELS_PATH)

    if label in extras:

        extras.remove(label)

        EXTRA_LABELS_PATH.write_text(
            "\n".join(extras) + "\n" if extras else ""
        )

        refresh_labels()

        return True

    return False


# ==========================================
# HASH
# ==========================================

def image_dhash(image: Image.Image, size: int = 8) -> str:

    small = image.convert("L").resize((size + 1, size), Image.LANCZOS)

    pixels = np.asarray(small, dtype=np.int16)

    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()

    return np.packbits(bits).tobytes().hex()


def hash_distance(hash_a: str, hash_b: str) -> int:

    try:
        a = bytes.fromhex(hash_a)
        b = bytes.fromhex(hash_b)
    except ValueError:
        return 999

    return sum(bin(x ^ y).count("1") for x, y in zip(a, b))


# ==========================================
# FEEDBACK SPEICHER
# ==========================================

def load_feedback(include_deleted=False):

    if not FEEDBACK_CSV.exists():
        return []

    rows = []

    with open(FEEDBACK_CSV, "r", encoding="utf-8", newline="") as file:

        for row in csv.DictReader(file):

            if not row.get("correct"):
                continue

            if not (FEEDBACK_IMAGES_DIR / row.get("image_file", "")).exists():
                continue

            if not include_deleted and row.get("deleted") == "1":
                continue

            row.setdefault("deleted", "0")
            rows.append(row)

    return rows


def rewrite_feedback(rows):

    with open(FEEDBACK_CSV, "w", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FEEDBACK_FIELDS)
        writer.writeheader()

        for row in rows:

            for field in FEEDBACK_FIELDS:
                row.setdefault(field, "")

            writer.writerow(row)


def append_feedback(row: dict):

    new_file = not FEEDBACK_CSV.exists()

    with open(FEEDBACK_CSV, "a", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FEEDBACK_FIELDS)

        if new_file:
            writer.writeheader()

        writer.writerow(row)


def soft_delete_feedback(feedback_id):

    rows = load_feedback(include_deleted=True)

    for row in rows:

        if row["id"] == feedback_id:
            row["deleted"] = "1"

    rewrite_feedback(rows)


def restore_feedback(feedback_id):

    rows = load_feedback(include_deleted=True)

    for row in rows:

        if row["id"] == feedback_id:
            row["deleted"] = "0"

    rewrite_feedback(rows)


def purge_feedback(feedback_id):

    rows = load_feedback(include_deleted=True)
    keep = []

    for row in rows:

        if row["id"] == feedback_id:
            (FEEDBACK_IMAGES_DIR / row["image_file"]).unlink(missing_ok=True)
        else:
            keep.append(row)

    rewrite_feedback(keep)


def upsert_feedback(image, predicted, correct, confidence, source):

    image_hash = image_dhash(image)

    rows = load_feedback(include_deleted=True)

    for row in rows:

        if row["hash"] == image_hash:

            row["predicted"] = predicted
            row["correct"] = correct
            row["confidence"] = f"{confidence:.2f}"
            row["source"] = source
            row["timestamp"] = str(int(time.time()))
            row["deleted"] = "0"

            rewrite_feedback(rows)

            return row["id"], True

    feedback_id = uuid.uuid4().hex[:12]
    filename = f"fb_{feedback_id}.jpg"

    image.convert("RGB").save(FEEDBACK_IMAGES_DIR / filename, quality=92)

    append_feedback({
        "id": feedback_id,
        "timestamp": str(int(time.time())),
        "image_file": filename,
        "predicted": predicted,
        "correct": correct,
        "confidence": f"{confidence:.2f}",
        "hash": image_hash,
        "source": source,
        "deleted": "0",
    })

    return feedback_id, False


# ==========================================
# GALERIE-INDEX
# ==========================================

def load_saved_index():

    if SAVED_INDEX_PATH.exists():

        try:
            return json.loads(SAVED_INDEX_PATH.read_text())
        except Exception:
            return {}

    return {}


def save_saved_index(index):

    SAVED_INDEX_PATH.write_text(
        json.dumps(index, ensure_ascii=False, indent=2)
    )


def register_saved(filename, label, confidence, image_hash):

    index = load_saved_index()

    index[filename] = {
        "label": label,
        "confidence": round(float(confidence), 2),
        "hash": image_hash,
        "timestamp": int(time.time()),
    }

    save_saved_index(index)


# ==========================================
# VORHERSAGE
# ==========================================

def preprocess(image: Image.Image):

    image = ImageOps.exif_transpose(image).convert("RGB")

    width, height = image.size
    side = min(width, height)

    left = (width - side) // 2
    top = (height - side) // 2

    image = image.crop((left, top, left + side, top + side))
    image = image.resize(IMAGE_SIZE, Image.BICUBIC)

    array = np.asarray(image, dtype=np.float32)

    array = (array / 127.5) - 1.0

    return np.expand_dims(array, axis=0)


def predict_scores(image, model, labels):

    raw = model.predict(preprocess(image), verbose=0)[0]

    scores = np.zeros(len(labels), dtype=np.float32)

    n = min(len(raw), len(labels))
    scores[:n] = raw[:n]

    total = float(scores.sum())

    if total > 0:
        scores = scores / total

    return scores


def fit_to_labels(scores, label_count):

    if len(scores) == label_count:
        return scores

    if len(scores) < label_count:

        return np.concatenate([
            scores, np.zeros(label_count - len(scores), dtype=np.float32)
        ])

    return scores[:label_count]


def pixel_descriptor(image):

    small = image.convert("RGB").resize((32, 32), Image.BILINEAR)

    array = np.asarray(small, dtype=np.float32) / 255.0

    parts = [array.mean(axis=2).flatten()]

    for channel in range(3):

        histogram, _ = np.histogram(
            array[:, :, channel], bins=8, range=(0.0, 1.0)
        )

        histogram = histogram.astype(np.float32)
        total = float(histogram.sum())

        parts.append(histogram / total if total else histogram)

    vector = np.concatenate(parts)
    vector = vector - vector.mean()

    norm = float(np.linalg.norm(vector))

    return vector / norm if norm else vector


def embed_image(image, embedder_kind, embedder):

    if embedder_kind != "deep" or embedder is None:
        return pixel_descriptor(image)

    vector = embedder.predict(preprocess(image), verbose=0)[0]

    vector = np.asarray(vector, dtype=np.float32).flatten()

    norm = float(np.linalg.norm(vector))

    return vector / norm if norm else vector


def lookup_correction(image, embedder_kind, embedder, feedback, threshold):

    if not feedback:
        return None

    if embedder_kind != "deep":
        threshold = max(0.60, threshold - 0.12)

    current_hash = image_dhash(image)

    best_dupe = None

    for row in feedback:

        distance = hash_distance(current_hash, row["hash"])

        if distance <= 8:

            if best_dupe is None or distance < best_dupe[0]:
                best_dupe = (distance, row)

    if best_dupe is not None:

        row = best_dupe[1]

        return {
            "type": "dupe",
            "label": row["correct"],
            "similarity": 1.0,
            "neighbors": [{
                "file": row["image_file"],
                "label": row["correct"],
                "similarity": 1.0,
            }],
        }

    query = embed_image(image, embedder_kind, embedder)

    scored = []

    for row in feedback[:400]:

        path = FEEDBACK_IMAGES_DIR / row["image_file"]

        try:
            other = Image.open(path).convert("RGB")
        except Exception:
            continue

        similarity = float(
            np.dot(query, embed_image(other, embedder_kind, embedder))
        )

        scored.append((similarity, row))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)

    top = scored[:5]

    best_similarity, best_row = top[0]

    if best_similarity < threshold:
        return None

    votes = {}

    for similarity, row in top:

        if similarity < threshold - 0.05:
            continue

        votes[row["correct"]] = votes.get(row["correct"], 0) + similarity

    winner = max(votes, key=votes.get)

    if winner != best_row["correct"]:

        winner_similarity = max(
            similarity for similarity, row in top if row["correct"] == winner
        )

    else:
        winner_similarity = best_similarity

    return {
        "type": "knn",
        "label": winner,
        "similarity": winner_similarity,
        "neighbors": [
            {
                "file": row["image_file"],
                "label": row["correct"],
                "similarity": similarity,
            }
            for similarity, row in top[:3]
        ],
    }


# ==========================================
# TRAINING
# ==========================================

def augment(image: Image.Image, count: int):

    variants = [image]

    width, height = image.size

    for _ in range(count):

        variant = image

        if random.random() < 0.5:
            variant = variant.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() < 0.6:
            variant = variant.rotate(
                random.uniform(-18, 18), resample=Image.BICUBIC
            )

        if random.random() < 0.6:
            factor = random.uniform(0.78, 0.98)
            crop_w = int(width * factor)
            crop_h = int(height * factor)
            left = random.randint(0, width - crop_w)
            top = random.randint(0, height - crop_h)
            variant = variant.crop((left, top, left + crop_w, top + crop_h))
            variant = variant.resize((width, height), Image.BICUBIC)

        if random.random() < 0.5:
            variant = ImageEnhance.Brightness(variant).enhance(
                random.uniform(0.8, 1.2)
            )

        if random.random() < 0.4:
            variant = ImageEnhance.Contrast(variant).enhance(
                random.uniform(0.85, 1.15)
            )

        variants.append(variant.convert("RGB"))

    return variants


def evaluate(model, samples, label_count):

    if not samples:
        return 0.0

    hits = 0

    for image, target_index in samples:

        scores = model.predict(preprocess(image), verbose=0)[0]

        scores = fit_to_labels(
            np.asarray(scores, dtype=np.float32), label_count
        )

        if int(np.argmax(scores)) == target_index:
            hits += 1

    return hits / len(samples)


def finetune(all_labels, feedback, epochs, lr, aug_count, val_share, unfreeze):

    labels = list(all_labels)

    entries = [row for row in feedback if row["correct"] in labels]

    if len(entries) < MIN_FEEDBACK:
        raise ValueError(f"Mindestens {MIN_FEEDBACK} Korrekturen nötig.")

    random.shuffle(entries)

    val_size = max(1, int(round(len(entries) * val_share)))
    val_rows = entries[:val_size]
    train_rows = entries[val_size:]

    if not train_rows:
        train_rows = val_rows
        val_rows = []

    val_samples = []

    for row in val_rows:

        try:
            image = Image.open(
                FEEDBACK_IMAGES_DIR / row["image_file"]
            ).convert("RGB")
        except Exception:
            continue

        val_samples.append((image, labels.index(row["correct"])))

    base_model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)

    dense_index = last_dense_index(base_model)

    inputs, x, frozen_layers = build_prefix(
        base_model, dense_index, freeze=True
    )

    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    output = tf.keras.layers.Dense(len(labels), activation="softmax")(x)

    model = tf.keras.Model(inputs, output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    images, targets = [], []

    for row in train_rows:

        target = labels.index(row["correct"])

        try:
            original = Image.open(
                FEEDBACK_IMAGES_DIR / row["image_file"]
            ).convert("RGB")
        except Exception:
            continue

        for variant in augment(original, aug_count):
            images.append(preprocess(variant)[0])
            targets.append(target)

    if not images:
        raise ValueError("Keine verwertbaren Korrektur-Bilder gefunden.")

    x_train = np.stack(images).astype(np.float32)
    y_train = np.array(targets, dtype=np.int32)

    counts = Counter(targets)

    class_weight = {
        index: len(targets) / (len(counts) * count)
        for index, count in counts.items()
    }

    callbacks = []

    if val_samples:

        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ))

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=min(8, max(2, len(x_train))),
        class_weight=class_weight,
        validation_data=(
            np.stack([preprocess(img)[0] for img, _ in val_samples]),
            np.array([target for _, target in val_samples])
        ) if val_samples else None,
        callbacks=callbacks,
        verbose=0,
    )

    if unfreeze and len(train_rows) >= 8:

        unfrozen = 0

        for layer in reversed(frozen_layers):

            if unfrozen >= 12:
                break

            if layer.__class__.__name__ == "BatchNormalization":
                continue

            layer.trainable = True
            unfrozen += 1

        model.compile(
            optimizer=tf.keras.optimizers.Adam(lr / 100),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        model.fit(
            x_train,
            y_train,
            epochs=4,
            batch_size=min(8, max(2, len(x_train))),
            class_weight=class_weight,
            verbose=0,
        )

    train_accuracy = float(history.history["accuracy"][-1])
    val_after = evaluate(model, val_samples, len(labels))

    original = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    val_before = evaluate(original, val_samples, len(labels))

    model.save(MODEL_LEARNED_PATH)

    TRAINING_STATS_PATH.write_text(json.dumps({
        "train_accuracy": train_accuracy,
        "val_after": val_after,
        "val_before": val_before,
        "val_count": len(val_samples),
        "samples": len(feedback),
        "classes": len(labels),
        "timestamp": int(time.time()),
    }))

    st.cache_resource.clear()

    return {
        "train_accuracy": train_accuracy,
        "val_after": val_after,
        "val_before": val_before,
        "val_count": len(val_samples),
        "train_count": len(x_train),
    }


# ==========================================
# KOPFZEILE
# ==========================================

st.html(f"""
<div class="hud">
    <div class="hud-left">
        <span class="hud-dot"></span>
        <div>
            <div class="hud-title">DRONE VISION AI</div>
            <div class="hud-sub">IMAGE CLASSIFICATION SYSTEM</div>
        </div>
    </div>
    <div class="hud-right">
        <span>MODELL {model_version()}</span>
        <span>{time.strftime("%d.%m.%Y %H:%M")}</span>
    </div>
</div>
""")

if BANNER_PATH.exists():

    st.html(f'<img class="banner-strip" src="{banner_uri()}" alt="">')

status_slot = st.empty()

model_ready = MODEL_PATH.exists()
labels_ready = LABELS_PATH.exists()

if not model_ready:

    status_slot.html(
        '<div class="status-banner error">'
        'keras_model.h5 fehlt im Projektordner. '
        'Ohne Modell ist keine Analyse möglich.</div>'
    )

elif not labels_ready:

    status_slot.html(
        '<div class="status-banner error">'
        'labels.txt fehlt im Projektordner.</div>'
    )


# ==========================================
# HAUPTBEREICH
# ==========================================

tab_single, tab_batch = st.tabs(["Einzelbild", f"Stapel (max. {MAX_BATCH})"])


with tab_single:

    left, right = st.columns([1.05, 1.35], gap="large")

    with left:

        st.html("""
        <div class="panel">
            <div class="panel-title">01 / BILDEINGABE</div>
        </div>
        """)

        st.write(
            "Lade ein Bild hoch, das von deinem "
            "trainierten KI-Modell analysiert werden soll."
        )

        uploaded_file = st.file_uploader(
            "Bild auswählen",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        st.html("""
        <p class="small-note">
            Unterstützte Formate: JPG, JPEG, PNG, WEBP
        </p>
        """)

    with right:

        st.html("""
        <div class="panel">
            <div class="panel-title">02 / ANALYSEERGEBNIS</div>
        </div>
        """)

        if uploaded_file is None:

            st.info("Lade links ein Bild hoch und starte die Analyse.")

        elif not (model_ready and labels_ready):

            st.info("Dateien unvollständig – siehe Hinweis oben.")

        else:

            image = load_upright(uploaded_file.getvalue())

            image_hash = image_dhash(image)

            state_key = f"fb_{image_hash}"
            scores_key = state_key + "_scores"
            phase_key = state_key + "_phase"
            corr_key = state_key + "_corr"
            error_key = state_key + "_error"

            auto_analyze = st.session_state.get("auto_analyze", False)

            if phase_key not in st.session_state:

                st.session_state[phase_key] = (
                    "scan" if auto_analyze and scores_key not in st.session_state
                    else "idle"
                )

            scanning = st.session_state.get(phase_key) == "scan"

            control_a, control_b = st.columns(2)

            if control_a.button("🔍 Bild analysieren", use_container_width=True):

                st.session_state.pop(scores_key, None)
                st.session_state.pop(corr_key, None)
                st.session_state.pop(error_key, None)
                st.session_state[phase_key] = "scan"
                st.rerun()

            if control_b.button("📥 Bild speichern", use_container_width=True):

                extension = Path(uploaded_file.name).suffix.lower()

                if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
                    extension = ".jpg"

                filename = f"image_{uuid.uuid4().hex[:10]}{extension}"

                (SAVED_IMAGES_DIR / filename).write_bytes(
                    uploaded_file.getvalue()
                )

                register_saved(filename, "—", 0.0, image_hash)

                st.toast(f"Gespeichert: {filename}")

            if scanning:

                try:

                    labels = load_labels()

                    scores = predict_scores(
                        image, load_model(str(active_model_path())), labels
                    )

                    try:
                        embedder_kind, embedder = get_embedder(
                            str(active_model_path())
                        )
                    except Exception:
                        embedder_kind, embedder = "pixel", None

                    correction = lookup_correction(
                        image,
                        embedder_kind,
                        embedder,
                        load_feedback(),
                        st.session_state.get("learn_threshold", 0.88)
                    )

                    st.session_state[scores_key] = scores.tolist()
                    st.session_state[corr_key] = correction
                    st.session_state[phase_key] = "done"
                    st.session_state.pop(error_key, None)

                except Exception as error:

                    st.session_state[phase_key] = "done"
                    st.session_state[error_key] = str(error)

                st.rerun()

            scores = None

            if scores_key in st.session_state:

                scores = np.array(
                    st.session_state[scores_key], dtype=np.float32
                )

            final_label = None
            final_confidence = 0.0
            model_label = None
            model_confidence = 0.0
            learned_note = None
            neighbors = []

            if scores is not None and not scanning:

                labels = load_labels()

                scores = fit_to_labels(scores, len(labels))

                model_index = int(np.argmax(scores))
                model_label = labels[model_index]
                model_confidence = float(scores[model_index]) * 100

                final_label = model_label
                final_confidence = model_confidence

                correction = st.session_state.get(corr_key)

                if correction is not None:

                    neighbors = correction.get("neighbors", [])

                    if correction["type"] == "dupe":
                        final_label = correction["label"]
                        final_confidence = 100.0
                        learned_note = "dieses Bild wurde bereits korrigiert"

                    elif correction["label"] != model_label:
                        final_label = correction["label"]
                        final_confidence = correction["similarity"] * 100
                        learned_note = (
                            f"ähnliches Bild gelernt · "
                            f"Ähnlichkeit {correction['similarity'] * 100:.0f}%"
                        )

            frame_html = ['<div class="frame">']
            frame_html.append(f'<img src="{image_to_data_uri(image)}" alt="">')
            frame_html.append('<div class="corner tl"></div><div class="corner tr"></div>')
            frame_html.append('<div class="corner bl"></div><div class="corner br"></div>')
            frame_html.append('<div class="crosshair"></div>')

            if scanning:
                frame_html.append('<div class="scanline"></div>')

            if final_label and not scanning:
                frame_html.append(
                    f'<div class="chip">{final_label} · '
                    f'{final_confidence:.0f}%</div>'
                )

            frame_html.append('</div>')

            st.html("".join(frame_html))

            if error_key in st.session_state:

                st.error(
                    f"Das Modell konnte nicht ausgeführt werden: "
                    f"{st.session_state[error_key]}"
                )

            elif scanning:

                st.caption("Analyse läuft ...")

            elif scores is None:

                st.info("Bereit – klicke auf „Bild analysieren“.")

            if final_label and error_key not in st.session_state:

                conf_class = confidence_class(final_confidence)

                if learned_note:

                    st.html(
                        '<span class="badge-learned">'
                        'AUS DEINER KORREKTUR GELERNT</span>'
                    )

                elif final_confidence < 40:

                    st.html(
                        '<span class="badge-low">'
                        'UNSICHER · BITTE PRÜFEN</span>'
                    )

                else:

                    st.html(
                        '<span class="badge-confirm">'
                        'VORHERSAGE DES MODELLS</span>'
                    )

                st.html("""
                <div class="metric-label">WAHRSCHEINLICHSTE KLASSE</div>
                """)

                st.html(f"""
                <div class="prediction {conf_class}">{final_label}</div>

                <p class="small-note">
                    Konfidenz:
                    <b class="{conf_class}">{final_confidence:.1f}%</b>
                    {f"· {learned_note}" if learned_note else ""}
                </p>
                """)

                if neighbors:

                    cards = "".join(
                        f'<div class="neighbor">'
                        f'<img src="{image_to_data_uri(Image.open(FEEDBACK_IMAGES_DIR / n["file"]).convert("RGB"))}" alt="">'
                        f'<span>{n["label"]} · {n["similarity"] * 100:.0f}%</span>'
                        f'</div>'
                        for n in neighbors
                        if (FEEDBACK_IMAGES_DIR / n["file"]).exists()
                    )

                    if cards:
                        st.html(f'<div class="neighbor-row">{cards}</div>')

                if final_confidence < 40 and not learned_note:

                    st.html("""
                    <p class="small-note">
                        Das Modell ist sich kaum sicher. Korrigiere das Ergebnis,
                        damit die Erinnerung greift.
                    </p>
                    """)

                if learned_note and model_label and model_label != final_label:

                    st.html(f"""
                    <p class="small-note">
                        Das Modell selbst sagte:
                        <b>{model_label}</b> ({model_confidence:.1f}%)
                    </p>
                    """)

                st.divider()

                st.markdown("**War diese Vorhersage richtig?**")

                saved_key = state_key + "_saved"
                wrong_key = state_key + "_wrong"

                if st.session_state.get(saved_key):

                    st.success(
                        f"Danke! Gespeichert als: {st.session_state[saved_key]}"
                    )

                    if st.button("Weiteres Feedback geben"):

                        st.session_state.pop(saved_key, None)
                        st.session_state.pop(wrong_key, None)
                        st.rerun()

                else:

                    top_indices = np.argsort(scores)[::-1][:3]

                    quick_cols = st.columns(3)

                    for position, index in enumerate(top_indices):

                        label = labels[index]

                        if quick_cols[position].button(
                            label,
                            key=f"quick_{image_hash}_{index}",
                            use_container_width=True,
                            help="Direkt als richtige Klasse übernehmen"
                        ):

                            _, updated = upsert_feedback(
                                image, final_label, label,
                                final_confidence, "schnellwahl"
                            )

                            st.session_state.pop(scores_key, None)
                            st.session_state.pop(corr_key, None)
                            st.session_state[phase_key] = "scan"
                            st.session_state[saved_key] = label
                            st.session_state.pop(wrong_key, None)

                            st.toast(
                                "Korrektur aktualisiert" if updated
                                else f"Gespeichert: {label}"
                            )

                            st.rerun()

                    col_yes, col_no, col_unsure = st.columns(3)

                    if col_yes.button("✅ Richtig", use_container_width=True):

                        _, updated = upsert_feedback(
                            image, final_label, final_label,
                            final_confidence, "bestaetigt"
                        )

                        st.session_state[saved_key] = final_label
                        st.session_state.pop(wrong_key, None)

                        st.toast(
                            "Korrektur aktualisiert" if updated
                            else "Bestätigung gespeichert"
                        )

                        st.rerun()

                    if col_no.button("❌ Falsch", use_container_width=True):

                        st.session_state[wrong_key] = True
                        st.rerun()

                    if col_unsure.button("❔ Unsicher", use_container_width=True):

                        upsert_feedback(
                            image, final_label, final_label,
                            final_confidence, "unsicher"
                        )

                        st.session_state[saved_key] = final_label
                        st.session_state.pop(wrong_key, None)

                        st.toast("Als unsicher markiert")
                        st.rerun()

                    if st.session_state.get(wrong_key):

                        options = labels + ["➕ Neue Kategorie anlegen"]

                        default_index = (
                            options.index(final_label)
                            if final_label in options else 0
                        )

                        choice = st.selectbox(
                            "In welche Kategorie gehört das Bild wirklich?",
                            options=options,
                            index=default_index
                        )

                        new_label = ""

                        if choice == "➕ Neue Kategorie anlegen":

                            new_label = st.text_input(
                                "Name der neuen Kategorie",
                                placeholder="z. B. Panzer"
                            )

                        target_label = (
                            new_label.strip()
                            if choice == "➕ Neue Kategorie anlegen"
                            else choice
                        )

                        if st.button(
                            "💾 Korrektur speichern und KI beibringen",
                            use_container_width=True
                        ):

                            if not target_label:

                                st.warning("Bitte einen Kategorienamen eingeben.")

                            else:

                                add_extra_label(target_label)

                                _, updated = upsert_feedback(
                                    image, final_label, target_label,
                                    final_confidence, "korrigiert"
                                )

                                st.session_state.pop(scores_key, None)
                                st.session_state.pop(corr_key, None)
                                st.session_state[phase_key] = "scan"
                                st.session_state[saved_key] = target_label
                                st.session_state.pop(wrong_key, None)

                                st.toast(
                                    "Korrektur aktualisiert" if updated
                                    else "Korrektur gespeichert"
                                )

                                st.rerun()

                st.divider()

                st.markdown("**Wahrscheinlichkeiten aller Klassen**")

                order = np.argsort(scores)[::-1]

                shown = 0

                for index in order:

                    if scores[index] <= 0.0005 or shown >= 8:
                        continue

                    shown += 1

                    percentage = float(scores[index]) * 100

                    st.html(f"""
                    <div class="bar-row">
                        <div class="bar-head">
                            <span>{labels[index]}</span>
                            <span class="bar-value">{percentage:.1f}%</span>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill"
                                 style="width:{max(percentage, 0.6):.1f}%;
                                        background:{confidence_color(percentage)}">
                            </div>
                        </div>
                    </div>
                    """)

                if len(labels) > shown:

                    st.html(f"""
                    <p class="small-note">
                        {len(labels) - shown} weitere Klassen unter 0,05 %
                    </p>
                    """)


with tab_batch:

    st.html("""
    <div class="panel">
        <div class="panel-title">STAPELVERARBEITUNG</div>
        <p class="small-note">
            Mehrere Bilder auf einmal prüfen. Ergebnisse als Tabelle mit
            CSV-Export, ohne dass Korrekturen geschrieben werden.
        </p>
    </div>
    """)

    batch_files = st.file_uploader(
        "Bilder auswählen",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
        label_visibility="collapsed"
    )

    if batch_files and len(batch_files) > MAX_BATCH:

        st.warning(
            f"Es werden nur die ersten {MAX_BATCH} Bilder verarbeitet."
        )

    if batch_files and st.button("Alle analysieren", use_container_width=True):

        if not (model_ready and labels_ready):

            st.error("Dateien unvollständig – siehe Hinweis oben.")

        else:

            with st.spinner("Stapel wird verarbeitet ..."):

                labels = load_labels()
                model = load_model(str(active_model_path()))

                rows = []

                for batch_file in batch_files[:MAX_BATCH]:

                    try:
                        image = load_upright(batch_file.getvalue())

                        scores = predict_scores(image, model, labels)

                        index = int(np.argmax(scores))

                        rows.append({
                            "datei": batch_file.name,
                            "klasse": labels[index],
                            "konfidenz": round(float(scores[index]) * 100, 1),
                        })

                    except Exception:
                        rows.append({
                            "datei": batch_file.name,
                            "klasse": "Fehler",
                            "konfidenz": 0.0,
                        })

                st.session_state["batch_results"] = rows

    batch_results = st.session_state.get("batch_results")

    if batch_results:

        st.dataframe(batch_results, use_container_width=True, hide_index=True)

        csv_buffer = io.StringIO()

        writer = csv.DictWriter(
            csv_buffer, fieldnames=["datei", "klasse", "konfidenz"]
        )
        writer.writeheader()
        writer.writerows(batch_results)

        st.download_button(
            "Ergebnisse als CSV herunterladen",
            data=csv_buffer.getvalue().encode("utf-8"),
            file_name="stapel_ergebnisse.csv",
            mime="text/csv",
            use_container_width=True
        )


# ==========================================
# 03 / GALERIE
# ==========================================

st.divider()

index = load_saved_index()

saved_images = sorted(
    [
        file for file in SAVED_IMAGES_DIR.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ],
    key=lambda file: file.stat().st_mtime,
    reverse=True
)

pruned = {
    name: data for name, data in index.items()
    if (SAVED_IMAGES_DIR / name).exists()
}

if len(pruned) != len(index):
    save_saved_index(pruned)
    index = pruned

hash_counts = Counter(
    data.get("hash", "") for data in index.values() if data.get("hash")
)

bulk = set(st.session_state.get("bulk", set()))
bulk &= {path.name for path in saved_images}

st.html(f"""
<div class="panel">
    <div class="panel-title">03 / GESPEICHERTE BILDER</div>
    <p class="small-note">
        {len(saved_images)} Bilder im App-Speicher.
        Zum Löschen zweimal auf 🗑️ klicken.
    </p>
</div>
""")

filter_col, sort_col, wipe_col = st.columns([2, 2, 1])

known_labels = sorted({
    data.get("label", "—") for data in index.values()
} - {"—"})

filter_label = filter_col.selectbox(
    "Filter", ["Alle"] + known_labels, key="gallery_filter"
)

sort_mode = sort_col.selectbox(
    "Sortierung",
    ["Neueste", "Älteste", "Konfidenz absteigend", "Konfidenz aufsteigend"],
    key="gallery_sort"
)

if wipe_col.button("Alle löschen", use_container_width=True):

    if st.session_state.get("wipe_all"):

        for path in saved_images:
            path.unlink(missing_ok=True)

        save_saved_index({})
        st.session_state.pop("wipe_all", None)
        st.session_state["bulk"] = set()
        st.toast("Alle Bilder gelöscht")
        st.rerun()

    else:

        st.session_state["wipe_all"] = True
        st.toast("Erneut klicken zum Bestätigen")
        st.rerun()

visible = list(saved_images)

if filter_label != "Alle":
    visible = [
        path for path in visible
        if index.get(path.name, {}).get("label") == filter_label
    ]

if sort_mode == "Älteste":
    visible = list(reversed(visible))

elif sort_mode.startswith("Konfidenz"):
    reverse = sort_mode.endswith("absteigend")
    visible.sort(
        key=lambda path: index.get(path.name, {}).get("confidence", 0),
        reverse=reverse
    )

if bulk:

    bulk_col_a, bulk_col_b = st.columns([3, 1])

    bulk_col_a.info(f"{len(bulk)} Bilder ausgewählt")

    if bulk_col_b.button("Auswahl löschen", use_container_width=True):

        for name in bulk:

            (SAVED_IMAGES_DIR / name).unlink(missing_ok=True)

            index.pop(name, None)

        save_saved_index(index)
        st.session_state["bulk"] = set()
        st.toast(f"{len(bulk)} Bilder gelöscht")
        st.rerun()

if not visible:

    st.info(
        "Keine Bilder für diese Auswahl. Lade ein Bild hoch und "
        "klicke auf „Bild speichern“."
    )

else:

    gallery_columns = st.columns(3)

    for position, image_path in enumerate(visible):

        data = index.get(image_path.name, {})
        duplicates = hash_counts.get(data.get("hash", ""), 0) > 1

        with gallery_columns[position % 3]:

            if duplicates:
                st.html('<span class="dup-flag">DUPLIKAT</span>')

            try:
                st.image(str(image_path), use_container_width=True)
            except Exception:
                st.caption("Bild nicht lesbar")

            st.caption(
                f"{data.get('label', '—')} · "
                f"{data.get('confidence', 0):.0f}% · {image_path.name}"
            )

            selected = st.checkbox(
                "Auswählen",
                value=image_path.name in bulk,
                key=f"sel_{image_path.name}",
                label_visibility="collapsed"
            )

            if selected:
                bulk.add(image_path.name)
            else:
                bulk.discard(image_path.name)

            st.session_state["bulk"] = bulk

            armed_key = f"cdel_{image_path.name}"

            if st.button(
                "🗑️ löschen" if st.session_state.get(armed_key) else "🗑️",
                key=f"delimg_{image_path.name}",
                use_container_width=True
            ):

                if st.session_state.get(armed_key):

                    image_path.unlink(missing_ok=True)

                    index.pop(image_path.name, None)
                    save_saved_index(index)

                    st.session_state.pop(armed_key, None)
                    st.session_state["bulk"] = bulk - {image_path.name}
                    st.toast(f"{image_path.name} gelöscht")
                    st.rerun()

                else:

                    st.session_state[armed_key] = True
                    st.rerun()


# ==========================================
# 04 / TRAINING
# ==========================================

st.divider()

st.html("""
<div class="zone-panel">
    <div class="panel-title">04 / KI MIT DEINEN KORREKTUREN TRAINIEREN</div>
    <p class="small-note">
        Korrekturen wirken sofort über die Erinnerung. Das Training
        verallgemeinert zusätzlich: Ein Teil der Korrekturen wird als
        Prüfset abgezweigt und nicht trainiert.
    </p>
</div>
""")

feedback_rows = load_feedback()

if not feedback_rows:

    st.info(
        "Noch keine Korrekturen vorhanden. Analysiere ein Bild und "
        "klicke auf „❌ Falsch“."
    )

else:

    per_class = Counter(row["correct"] for row in feedback_rows)

    st.html(f"""
    <div class="train-zone">
        <div>
            <div class="train-metric-label">KORREKTUREN GESAMT</div>
            <div class="train-metric-value">{len(feedback_rows)}</div>
        </div>
        <div>
            <div class="train-metric-label">KATEGORIEN BETROFFEN</div>
            <div class="train-metric-value">{len(per_class)}</div>
        </div>
        <div>
            <div class="train-metric-label">GELERNTES MODELL</div>
            <div class="train-metric-value">
                {"aktiv" if MODEL_LEARNED_PATH.exists() else "inaktiv"}
            </div>
        </div>
    </div>
    """)

    try:
        active_kind, _ = get_embedder(str(active_model_path()))
    except Exception:
        active_kind = "pixel"

    st.html(f"""
    <p class="small-note">
        Merkmals-Erkennung:
        <b>{"Netz" if active_kind == "deep" else "Pixel-Fallback"}</b>
    </p>
    """)

    last_training_ts = 0

    if TRAINING_STATS_PATH.exists():

        try:
            last_training_ts = json.loads(
                TRAINING_STATS_PATH.read_text()
            ).get("timestamp", 0)
        except Exception:
            pass

    cooldown_left = max(
        0, TRAIN_COOLDOWN - int(time.time() - last_training_ts)
    )

    ready = len(feedback_rows) >= MIN_FEEDBACK and cooldown_left == 0

    hint = []

    if len(feedback_rows) < MIN_FEEDBACK:
        hint.append(f"mindestens {MIN_FEEDBACK} Korrekturen nötig")

    if cooldown_left:
        hint.append(f"noch {cooldown_left} s Abklingzeit")

    if hint:
        st.caption("Training gesperrt: " + ", ".join(hint))

    train_col, export_col = st.columns(2)

    with train_col:

        if st.button(
            "🧠 Modell mit Korrekturen nachtrainieren",
            use_container_width=True,
            disabled=not ready
        ):

            with st.spinner("Modell wird trainiert ..."):

                try:

                    result = finetune(
                        load_labels(),
                        feedback_rows,
                        st.session_state.get("train_epochs", 14),
                        st.session_state.get("train_lr", 0.001),
                        st.session_state.get("train_aug", 8),
                        st.session_state.get("train_val_share", 0.25),
                        st.session_state.get("train_unfreeze", True),
                    )

                    clear_prediction_cache()
                    st.cache_data.clear()

                    st.toast(
                        f"Training fertig · Prüfgenauigkeit "
                        f"{result['val_after'] * 100:.0f}%"
                    )

                    st.rerun()

                except Exception as error:

                    st.error(f"Training fehlgeschlagen: {error}")

    with export_col:

        buffer = io.BytesIO()

        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:

            if FEEDBACK_CSV.exists():
                archive.write(FEEDBACK_CSV, "feedback.csv")

            for row in load_feedback(include_deleted=True):

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    archive.write(path, f"images/{row['image_file']}")

            if MODEL_LEARNED_PATH.exists():
                archive.write(MODEL_LEARNED_PATH, "keras_model_learned.h5")

            if EXTRA_LABELS_PATH.exists():
                archive.write(EXTRA_LABELS_PATH, "labels_extra.txt")

            if LABEL_RENAMES_PATH.exists():
                archive.write(LABEL_RENAMES_PATH, "label_renames.json")

        st.download_button(
            "📦 Alles als ZIP sichern",
            data=buffer.getvalue(),
            file_name="drone_vision_feedback.zip",
            mime="application/zip",
            use_container_width=True
        )

    with st.expander("📥 Sicherung einspielen"):

        import_file = st.file_uploader(
            "ZIP aus einer früheren Sicherung",
            type=["zip"],
            key="import_zip"
        )

        if import_file and st.button("Sicherung einspielen"):

            with zipfile.ZipFile(io.BytesIO(import_file.getvalue())) as archive:

                imported = 0

                for member in archive.namelist():

                    if member.startswith("images/"):

                        target = FEEDBACK_IMAGES_DIR / Path(member).name

                        target.write_bytes(archive.read(member))

                        imported += 1

                    elif member == "feedback.csv":

                        FEEDBACK_CSV.write_bytes(archive.read(member))

                    elif member == "labels_extra.txt":

                        EXTRA_LABELS_PATH.write_bytes(archive.read(member))

                    elif member == "label_renames.json":

                        LABEL_RENAMES_PATH.write_bytes(archive.read(member))

                    elif member == "keras_model_learned.h5":

                        MODEL_LEARNED_PATH.write_bytes(archive.read(member))

            refresh_labels()
            st.cache_resource.clear()
            clear_prediction_cache()

            st.toast(f"{imported} Bilder eingespielt")
            st.rerun()

    if TRAINING_STATS_PATH.exists():

        stats = json.loads(TRAINING_STATS_PATH.read_text())

        before = stats.get("val_before", 0) * 100
        after = stats.get("val_after", 0) * 100
        delta = after - before

        st.html(f"""
        <div class="train-zone">
            <div>
                <div class="train-metric-label">TRAININGS-GENAUIGKEIT</div>
                <div class="train-metric-value">
                    {stats.get("train_accuracy", 0) * 100:.0f}%
                </div>
            </div>
            <div>
                <div class="train-metric-label">VORHER (PRÜFSET)</div>
                <div class="train-metric-value">{before:.0f}%</div>
            </div>
            <div>
                <div class="train-metric-label">NACHHER (PRÜFSET)</div>
                <div class="train-metric-value">
                    {after:.0f}%
                    <span style="font-size:14px;color:#e2d3a8;">
                        ({delta:+.0f})
                    </span>
                </div>
            </div>
        </div>
        """)

        st.html(f"""
        <p class="small-note">
            Prüfset: {stats.get("val_count", 0)} Bilder ·
            {stats.get("samples", 0)} Korrekturen ·
            {stats.get("classes", 0)} Klassen
        </p>
        """)

    with st.expander("Kategorien verwalten"):

        labels_now = load_labels()

        rename_target = st.selectbox(
            "Kategorie", labels_now, key="cat_rename_src"
        )

        new_name = st.text_input("Neuer Name", key="cat_rename_new")

        if st.button("Umbenennen"):

            clean = new_name.strip()

            if not clean:

                st.warning("Bitte einen Namen eingeben.")

            elif clean in labels_now:

                st.warning("Name ist bereits vergeben.")

            else:

                rename_label(rename_target, clean)
                st.toast(f"{rename_target} → {clean}")
                st.rerun()

        st.divider()

        merge_src = st.selectbox("Zusammenführen von", labels_now, key="cat_merge_src")
        merge_dst = st.selectbox("Zusammenführen in", labels_now, key="cat_merge_dst")

        if st.button("Zusammenführen"):

            if merge_src == merge_dst:

                st.warning("Quelle und Ziel sind gleich.")

            else:

                merge_label(merge_src, merge_dst)
                st.toast(f"{merge_src} → {merge_dst}")
                st.rerun()

        st.divider()

        removable = [
            label for label in labels_now
            if label in _read_label_file(EXTRA_LABELS_PATH)
        ]

        if removable:

            remove_target = st.selectbox(
                "Eigene Kategorie entfernen", removable, key="cat_remove"
            )

            if st.button("Entfernen"):

                if remove_label(remove_target):
                    st.toast(f"{remove_target} entfernt")
                    st.rerun()

        else:

            st.caption("Nur selbst angelegte Kategorien sind entfernbar.")

    with st.expander("Verteilung der Korrekturen"):

        for label, count in per_class.most_common():
            st.write(f"{label} — {count}")

    with st.expander(f"Papierkorb ({len(load_feedback(include_deleted=True)) - len(feedback_rows)})"):

        deleted_rows = [
            row for row in load_feedback(include_deleted=True)
            if row.get("deleted") == "1"
        ]

        if not deleted_rows:

            st.caption("Leer.")

        for row in reversed(deleted_rows[-40:]):

            row_col, info_col, act_col = st.columns([1, 3, 2])

            with row_col:

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    st.image(str(path), use_container_width=True)

            with info_col:

                st.write(f"**{row['correct']}**")
                st.caption(f"vorher: {row['predicted']}")

            with act_col:

                if st.button("Wiederherstellen", key=f"res_{row['id']}"):

                    restore_feedback(row["id"])
                    clear_prediction_cache()
                    st.toast("Wiederhergestellt")
                    st.rerun()

                if st.button("Endgültig löschen", key=f"purge_{row['id']}"):

                    purge_feedback(row["id"])
                    st.toast("Endgültig gelöscht")
                    st.rerun()

    with st.expander("Korrekturen ansehen und löschen"):

        for row in reversed(feedback_rows[-60:]):

            row_col, info_col, del_col = st.columns([1, 3, 1])

            with row_col:

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    st.image(str(path), use_container_width=True)

            with info_col:

                st.write(f"**{row['correct']}**")
                st.caption(f"vorher: {row['predicted']} · {row['source']}")

            with del_col:

                if st.button("🗑️", key=f"del_{row['id']}"):

                    soft_delete_feedback(row["id"])
                    clear_prediction_cache()
                    st.toast("In den Papierkorb")
                    st.rerun()

    st.divider()

    if st.button("Alle Korrekturen und gelerntes Modell zurücksetzen"):

        for row in load_feedback(include_deleted=True):
            (FEEDBACK_IMAGES_DIR / row["image_file"]).unlink(missing_ok=True)

        FEEDBACK_CSV.unlink(missing_ok=True)
        MODEL_LEARNED_PATH.unlink(missing_ok=True)
        TRAINING_STATS_PATH.unlink(missing_ok=True)
        EXTRA_LABELS_PATH.unlink(missing_ok=True)
        LABEL_RENAMES_PATH.unlink(missing_ok=True)

        st.cache_resource.clear()
        st.cache_data.clear()
        clear_prediction_cache()

        st.toast("Zurückgesetzt")
        st.rerun()


# ==========================================
# 05 / MODELLSTATUS
# ==========================================

st.divider()

st.html(f"""
<div class="panel">
    <div class="panel-title small">05 / MODELLSTATUS</div>

    <p>
        <span style="color:{accent_bright};">●</span>
        Modell-Datei:
        <b>{"keras_model_learned.h5" if MODEL_LEARNED_PATH.exists() else "keras_model.h5"}</b>
    </p>

    <p>
        <span style="color:{accent_bright};">●</span>
        Aktive Korrekturen: <b>{len(feedback_rows)}</b>
    </p>

    <p>
        <span style="color:{accent_bright};">●</span>
        Klassen: <b>{len(load_labels())}</b>
    </p>

    <p>
        <span style="color:{accent_bright};">●</span>
        Eingabegröße: <b>224 × 224 (mittiger Zuschnitt)</b>
    </p>

    <p class="small-note">
        EXIF-Ausrichtung wird korrigiert, das Seitenverhältnis
        über Zuschnitt erhalten.
    </p>
</div>
""")


# ==========================================
# FOOTER
# ==========================================

last_training = "—"

if TRAINING_STATS_PATH.exists():

    try:
        last_training = time.strftime(
            "%d.%m.%Y",
            time.localtime(
                json.loads(TRAINING_STATS_PATH.read_text())["timestamp"]
            )
        )
    except Exception:
        pass

st.html(f"""
<div style="
    text-align:center;
    color:#c6ccb8;
    font-size:11.5px;
    margin-top:25px;
    letter-spacing:1px;
    font-variant-numeric:tabular-nums;
">
    DRONE VISION AI · V{APP_VERSION} · MODELL {model_version()}
    <br>
    LETZTES TRAINING {last_training}
    <br><br>
    EDUCATIONAL PROJECT · MODEL PREDICTIONS MAY BE INCORRECT
</div>
""")
