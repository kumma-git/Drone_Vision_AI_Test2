import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance
from pathlib import Path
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

APP_VERSION = "1.3.1"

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
CAMO_PATH = BASE_DIR / "flecktarn.jpg"
BANNER_PATH = BASE_DIR / "drone_banner.png"

SAVED_IMAGES_DIR = BASE_DIR / "saved_images"
SAVED_IMAGES_DIR.mkdir(exist_ok=True)

FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES_DIR = FEEDBACK_DIR / "images"
FEEDBACK_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"
TRAINING_STATS_PATH = FEEDBACK_DIR / "training_stats.json"

FEEDBACK_FIELDS = [
    "id",
    "timestamp",
    "image_file",
    "predicted",
    "correct",
    "confidence",
    "hash",
    "source",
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
        return "#9ec06a"

    if value >= 40:
        return "#d3a24f"

    return "#c97362"


def image_to_data_uri(image: Image.Image) -> str:

    buffer = io.BytesIO()

    image.convert("RGB").save(buffer, format="JPEG", quality=88)

    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return "data:image/jpeg;base64," + encoded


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

    image_data = base64.b64encode(
        CAMO_PATH.read_bytes()
    ).decode("utf-8")

    background_css = f"""
        background-image:
            linear-gradient(
                rgba(12, 17, 11, 0.82),
                rgba(12, 17, 11, 0.82)
            ),
            url("data:image/jpeg;base64,{image_data}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """

else:
    background_css = "background-color: #252c22;"


# ==========================================
# DESIGN
# ==========================================

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --olive: #89965d;
    --olive-bright: #bdc98b;
    --panel: rgba(25, 31, 23, 0.96);
    --text: #eef0e7;
    --muted: #a8ad9e;
    --line: #46503b;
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

/* ---------- HUD ---------- */

.hud {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: rgba(16, 21, 14, 0.94);
    border: 1px solid var(--line);
    border-left: 4px solid var(--olive);
    border-radius: 12px;
    padding: 11px 16px;
    margin-bottom: 12px;
}}

.hud-left {{
    display: flex;
    align-items: center;
    gap: 10px;
}}

.hud-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--olive-bright);
    box-shadow: 0 0 0 0 rgba(189, 201, 139, 0.7);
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
    color: #f1f3e8;
}}

.hud-sub {{
    font-size: 10px;
    letter-spacing: 2px;
    color: var(--muted);
}}

.hud-right {{
    display: flex;
    gap: 14px;
    font-size: 10px;
    letter-spacing: 1.5px;
    color: var(--muted);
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

/* ---------- Statusbanner ---------- */

.status-banner {{
    border-radius: 11px;
    padding: 11px 15px;
    margin-bottom: 13px;
    font-size: 13px;
    font-weight: 600;
}}

.status-banner.error {{
    background: rgba(88, 39, 33, 0.95);
    border: 1px solid #a85f52;
    color: #f4d2ca;
}}

.status-banner.warn {{
    background: rgba(78, 62, 26, 0.95);
    border: 1px solid #c9963f;
    color: #f1e0b6;
}}

/* ---------- Panels ---------- */

.panel {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,.25);
}}

.panel-title {{
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 12px;
    color: #f0f2e8;
}}

.panel-title.small {{
    font-size: 16px;
    margin-bottom: 8px;
}}

.metric-label {{
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 1.6px;
    font-weight: 700;
}}

.prediction {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 36px;
    color: var(--olive-bright);
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
}}

.prediction.conf-high {{ color: #b6d489; }}
.prediction.conf-mid {{ color: #e3b96a; }}
.prediction.conf-low {{ color: #d98b78; }}

.small-note {{
    font-size: 12px;
    color: var(--muted);
}}

/* ---------- Badges ---------- */

.badge-learned {{
    display: inline-block;
    background: #3c4a2a;
    border: 1px solid #89965d;
    color: #dbe6b8;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

.badge-confirm {{
    display: inline-block;
    background: #2b3a24;
    border: 1px solid #6f8a4a;
    color: #cfe0a8;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

.badge-low {{
    display: inline-block;
    background: #4a2f26;
    border: 1px solid #a85f52;
    color: #f0cfc4;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

/* ---------- Bildrahmen ---------- */

.frame {{
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--line);
    background: #14180f;
    margin-bottom: 10px;
}}

.frame img {{
    display: block;
    width: 100%;
}}

.corner {{
    position: absolute;
    width: 20px;
    height: 20px;
    border: 2px solid var(--olive-bright);
    opacity: 0.85;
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
    border: 1px solid rgba(238, 240, 231, 0.45);
    border-radius: 50%;
}}

.crosshair::before,
.crosshair::after {{
    content: "";
    position: absolute;
    background: rgba(238, 240, 231, 0.45);
}}

.crosshair::before {{ left: 50%; top: -7px; width: 1px; height: 5px; }}
.crosshair::after {{ left: 50%; bottom: -7px; width: 1px; height: 5px; }}

.chip {{
    position: absolute;
    left: 12px;
    bottom: 12px;
    background: rgba(12, 17, 11, 0.88);
    border: 1px solid var(--olive);
    color: #e7edcf;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    padding: 4px 10px;
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
}}

.scanline {{
    position: absolute;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--olive-bright), transparent);
    box-shadow: 0 0 14px var(--olive-bright);
    animation: scan 1.5s linear infinite;
}}

@keyframes scan {{
    0% {{ top: 4%; }}
    50% {{ top: 94%; }}
    100% {{ top: 4%; }}
}}

/* ---------- Balken ---------- */

.bar-row {{
    margin-bottom: 9px;
}}

.bar-head {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    margin-bottom: 3px;
}}

.bar-value {{
    font-variant-numeric: tabular-nums;
    font-weight: 700;
}}

.bar-track {{
    height: 7px;
    background: #2a3222;
    border-radius: 4px;
    overflow: hidden;
}}

.bar-fill {{
    height: 100%;
    border-radius: 4px;
}}

/* ---------- Trainingszone ---------- */

.zone-panel {{
    background: rgba(48, 42, 24, 0.96);
    border: 1px solid #6f6034;
    border-left: 4px solid #d8b95a;
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,.25);
}}

.zone-panel .panel-title {{ color: #f4e3ac; }}
.zone-panel .small-note {{ color: #bdb197; }}

.train-zone {{
    background: rgba(48, 42, 24, 0.96);
    border: 1px solid #6f6034;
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
    color: #c2b18a;
    font-weight: 700;
}}

.train-metric-value {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 30px;
    font-weight: 700;
    color: #f0d78a;
    line-height: 1.15;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

/* ---------- Widgets ---------- */

div[data-testid="stFileUploader"] {{
    background: #252c22;
    border: 1px dashed var(--olive);
    border-radius: 13px;
    padding: 14px;
}}

.stButton > button {{
    background: var(--olive);
    color: #11150f;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
}}

.stButton > button:hover {{
    background: var(--olive-bright);
    color: #10140e;
}}

div[data-testid="stDownloadButton"] > button {{
    background: var(--olive);
    color: #11150f;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
    width: 100%;
}}

div[data-testid="stDownloadButton"] > button:hover {{
    background: var(--olive-bright);
    color: #10140e;
}}

div[data-testid="stImage"] img {{
    border-radius: 10px;
}}

hr {{
    border-color: #41483a;
}}

footer {{
    visibility: hidden;
}}

section[data-testid="stSidebar"] {{
    background: rgba(16, 21, 14, 0.97);
    border-right: 1px solid var(--line);
}}

/* ---------- Mobil ---------- */

@media (max-width: 700px) {{

    div[data-testid="stHorizontalBlock"] {{
        flex-direction: column;
        gap: 0.6rem;
    }}

    .block-container {{
        padding-left: 0.7rem;
        padding-right: 0.7rem;
    }}

    .hud {{
        flex-direction: column;
        align-items: flex-start;
        gap: 6px;
    }}

    .hud-right {{
        flex-wrap: wrap;
    }}

    .banner-strip {{
        height: 78px;
    }}

    .train-zone {{
        grid-template-columns: 1fr;
    }}

    .prediction {{
        font-size: 30px;
    }}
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
        horizontal=False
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
        step=0.01,
        help=(
            "Niedrig = mehr ähnliche Bilder werden übernommen, "
            "höher = nur sehr ähnliche Bilder."
        )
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
            np.zeros((1, 224, 224, 3), dtype=np.float32),
            verbose=0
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


@st.cache_data(show_spinner=False)
def load_labels():

    labels = _read_label_file(LABELS_PATH)

    for extra in _read_label_file(EXTRA_LABELS_PATH):

        if extra not in labels:
            labels.append(extra)

    return labels


def add_extra_label(label: str):

    if label in load_labels():
        return

    with open(EXTRA_LABELS_PATH, "a", encoding="utf-8") as file:
        file.write(label + "\n")

    load_labels.clear()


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
        bytes_a = bytes.fromhex(hash_a)
        bytes_b = bytes.fromhex(hash_b)
    except ValueError:
        return 999

    return sum(bin(a ^ b).count("1") for a, b in zip(bytes_a, bytes_b))


# ==========================================
# FEEDBACK SPEICHER
# ==========================================

def load_feedback():

    if not FEEDBACK_CSV.exists():
        return []

    rows = []

    with open(FEEDBACK_CSV, "r", encoding="utf-8", newline="") as file:

        for row in csv.DictReader(file):

            if not row.get("correct"):
                continue

            if not (FEEDBACK_IMAGES_DIR / row.get("image_file", "")).exists():
                continue

            rows.append(row)

    return rows


def rewrite_feedback(rows):

    with open(FEEDBACK_CSV, "w", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FEEDBACK_FIELDS)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def append_feedback(row: dict):

    new_file = not FEEDBACK_CSV.exists()

    with open(FEEDBACK_CSV, "a", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FEEDBACK_FIELDS)

        if new_file:
            writer.writeheader()

        writer.writerow(row)


def delete_feedback(feedback_id: str):

    rows = load_feedback()
    keep = []

    for row in rows:

        if row["id"] == feedback_id:
            (FEEDBACK_IMAGES_DIR / row["image_file"]).unlink(missing_ok=True)
        else:
            keep.append(row)

    rewrite_feedback(keep)


def upsert_feedback(image, predicted, correct, confidence, source):

    image_hash = image_dhash(image)

    rows = load_feedback()

    for row in rows:

        if row["hash"] == image_hash:

            row["predicted"] = predicted
            row["correct"] = correct
            row["confidence"] = f"{confidence:.2f}"
            row["source"] = source
            row["timestamp"] = str(int(time.time()))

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
    })

    return feedback_id, False


# ==========================================
# VORHERSAGE
# ==========================================

def preprocess(image: Image.Image):

    resized = image.convert("RGB").resize(IMAGE_SIZE)

    array = np.asarray(resized, dtype=np.float32)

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
            scores,
            np.zeros(label_count - len(scores), dtype=np.float32)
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
        return {
            "type": "dupe",
            "label": best_dupe[1]["correct"],
            "similarity": 1.0,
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
    }


# ==========================================
# TRAINING
# ==========================================

def augment(image: Image.Image, count: int = 8):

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


def finetune(all_labels, feedback, epochs=14):

    labels = list(all_labels)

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
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    images, targets = [], []

    for row in feedback:

        if row["correct"] not in labels:
            continue

        target = labels.index(row["correct"])

        try:
            original = Image.open(
                FEEDBACK_IMAGES_DIR / row["image_file"]
            ).convert("RGB")
        except Exception:
            continue

        for variant in augment(original):
            images.append(preprocess(variant)[0])
            targets.append(target)

    if not images:
        raise ValueError("Keine verwertbaren Korrektur-Bilder gefunden.")

    x_train = np.stack(images).astype(np.float32)
    y_train = np.array(targets, dtype=np.int32)

    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=min(8, max(2, len(x_train))),
        verbose=0,
    )

    accuracy = float(history.history["accuracy"][-1])

    if len(feedback) >= 8:

        unfrozen = 0

        for layer in reversed(frozen_layers):

            if unfrozen >= 12:
                break

            if layer.__class__.__name__ == "BatchNormalization":
                continue

            layer.trainable = True
            unfrozen += 1

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        history = model.fit(
            x_train, y_train,
            epochs=4,
            batch_size=min(8, max(2, len(x_train))),
            verbose=0,
        )

        accuracy = float(history.history["accuracy"][-1])

    model.save(MODEL_LEARNED_PATH)

    TRAINING_STATS_PATH.write_text(json.dumps({
        "accuracy": accuracy,
        "samples": len(feedback),
        "augmented": len(x_train),
        "classes": len(labels),
        "timestamp": int(time.time()),
    }))

    st.cache_resource.clear()

    return accuracy, len(x_train)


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

        st.info(
            "Lade links ein Bild hoch und starte danach die Analyse."
        )

    elif not (model_ready and labels_ready):

        st.info("Dateien unvollständig – siehe Hinweis oben.")

    else:

        image = Image.open(uploaded_file).convert("RGB")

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

            st.toast(f"Gespeichert: {filename}")

        # -------- Analysephase --------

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

        # -------- Rahmen --------

        final_label = None
        final_confidence = 0.0
        model_label = None
        model_confidence = 0.0
        learned_note = None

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

                col_yes, col_no = st.columns(2)

                if col_yes.button("✅ War richtig", use_container_width=True):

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

                if col_no.button("❌ War falsch", use_container_width=True):

                    st.session_state[wrong_key] = True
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

                            # Neu analysieren, damit die Korrektur
                            # sofort sichtbar wird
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


# ==========================================
# 03 / GALERIE
# ==========================================

st.divider()

saved_images = sorted(
    [
        file for file in SAVED_IMAGES_DIR.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ],
    key=lambda file: file.stat().st_mtime,
    reverse=True
)

header_col, wipe_col = st.columns([3, 1])

with header_col:

    confirm_note = (
        " · <b>Löschen bestätigen</b>"
        if st.session_state.get("wipe_all") else ""
    )

    st.html(f"""
    <div class="panel">
        <div class="panel-title">03 / GESPEICHERTE BILDER</div>
        <p class="small-note">
            {len(saved_images)} Bilder im App-Speicher.
            Zum Löschen zweimal auf 🗑️ klicken.{confirm_note}
        </p>
    </div>
    """)

with wipe_col:

    if saved_images:

        if st.button("Alle löschen", use_container_width=True):

            if st.session_state.get("wipe_all"):

                for image_path in saved_images:
                    image_path.unlink(missing_ok=True)

                st.session_state.pop("wipe_all", None)
                st.toast("Alle Bilder gelöscht")
                st.rerun()

            else:

                st.session_state["wipe_all"] = True
                st.toast("Erneut klicken zum Bestätigen")
                st.rerun()

if not saved_images:

    st.info(
        "Noch keine Bilder gespeichert. Lade ein Bild hoch und "
        "klicke auf „Bild speichern“."
    )

else:

    gallery_columns = st.columns(3)

    for index, image_path in enumerate(saved_images):

        with gallery_columns[index % 3]:

            try:
                st.image(str(image_path), use_container_width=True)
            except Exception:
                st.caption("Bild nicht lesbar")

            st.caption(image_path.name)

            armed_key = f"cdel_{image_path.name}"

            if st.button(
                "🗑️ löschen" if st.session_state.get(armed_key) else "🗑️",
                key=f"delimg_{image_path.name}",
                use_container_width=True
            ):

                if st.session_state.get(armed_key):

                    image_path.unlink(missing_ok=True)

                    st.session_state.pop(armed_key, None)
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
        Jede Korrektur wird sofort gespeichert. Gleiche und ähnliche Bilder
        werden ab jetzt richtig erkannt. Mit „Modell nachtrainieren“ passt
        sich zusätzlich der Klassifikator dauerhaft an.
    </p>
</div>
""")

feedback_rows = load_feedback()

if not feedback_rows:

    st.info(
        "Noch keine Korrekturen vorhanden. Analysiere ein Bild und "
        "klicke auf „❌ War falsch“."
    )

else:

    per_class = {}

    for row in feedback_rows:
        per_class[row["correct"]] = per_class.get(row["correct"], 0) + 1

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

    with st.expander("Verteilung der Korrekturen"):

        for label, count in sorted(
            per_class.items(), key=lambda item: item[1], reverse=True
        ):
            st.write(f"{label} — {count}")

    train_col, export_col = st.columns(2)

    with train_col:

        if st.button(
            "🧠 Modell mit Korrekturen nachtrainieren",
            use_container_width=True
        ):

            with st.spinner("Modell wird trainiert ..."):

                try:

                    accuracy, sample_count = finetune(
                        load_labels(), feedback_rows
                    )

                    clear_prediction_cache()
                    st.cache_data.clear()

                    st.toast(
                        f"Training fertig · Genauigkeit {accuracy * 100:.1f}%"
                    )

                    st.rerun()

                except Exception as error:

                    st.error(f"Training fehlgeschlagen: {error}")

    with export_col:

        buffer = io.BytesIO()

        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:

            if FEEDBACK_CSV.exists():
                archive.write(FEEDBACK_CSV, "feedback.csv")

            for row in feedback_rows:

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    archive.write(path, f"images/{row['image_file']}")

            if MODEL_LEARNED_PATH.exists():
                archive.write(MODEL_LEARNED_PATH, "keras_model_learned.h5")

        st.download_button(
            "📦 Korrekturen + Modell als ZIP sichern",
            data=buffer.getvalue(),
            file_name="drone_vision_feedback.zip",
            mime="application/zip",
            use_container_width=True
        )

    if TRAINING_STATS_PATH.exists():

        stats = json.loads(TRAINING_STATS_PATH.read_text())

        st.html(f"""
        <p class="small-note">
            Letztes Training: {stats.get("samples", 0)} Korrekturen ·
            Genauigkeit {stats.get("accuracy", 0) * 100:.1f}% ·
            {stats.get("classes", 0)} Klassen
        </p>
        """)

    with st.expander("Korrekturen ansehen und löschen"):

        for row in reversed(feedback_rows[-60:]):

            row_col, info_col, del_col = st.columns([1, 3, 1])

            with row_col:

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    st.image(str(path), use_container_width=True)

            with info_col:

                st.write(f"**{row['correct']}**")

                st.html(f"""
                <p class="small-note">
                    vorher: {row["predicted"]} · {row["source"]}
                </p>
                """)

            with del_col:

                if st.button("🗑️", key=f"del_{row['id']}"):

                    delete_feedback(row["id"])
                    clear_prediction_cache()
                    st.rerun()

    st.divider()

    if st.button("Alle Korrekturen und gelerntes Modell zurücksetzen"):

        for row in load_feedback():
            (FEEDBACK_IMAGES_DIR / row["image_file"]).unlink(missing_ok=True)

        FEEDBACK_CSV.unlink(missing_ok=True)
        MODEL_LEARNED_PATH.unlink(missing_ok=True)
        TRAINING_STATS_PATH.unlink(missing_ok=True)
        EXTRA_LABELS_PATH.unlink(missing_ok=True)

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
        Gelernte Korrekturen: <b>{len(feedback_rows)}</b>
    </p>

    <p>
        <span style="color:{accent_bright};">●</span>
        Klassen-Datei: <b>labels.txt</b>
    </p>

    <p>
        <span style="color:{accent_bright};">●</span>
        Hintergrund: <b>Flecktarn</b>
    </p>

    <p class="small-note">Eingabegröße: 224 × 224 Pixel</p>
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
    color:#a0a68f;
    font-size:11px;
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
