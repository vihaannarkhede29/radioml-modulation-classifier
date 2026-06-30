"""
RadioML 2018 Modulation Classifier — Streamlit demo app.

Upload a single IQ signal sample of shape (1024, 2) saved as a .npy file and the
app will run inference with a pre-trained TensorFlow/Keras model and report the
predicted modulation scheme along with the full probability distribution.

Run locally with:
    streamlit run app.py
"""

import os
import tempfile
import zipfile
from typing import Optional

import numpy as np
import streamlit as st

# Keep TensorFlow quiet and CPU-friendly for a smooth local demo.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf  # noqa: E402  (import after env setup)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
MODEL_PATH = "rf_model_36pct.keras"
DEMO_PATH = "demo_sample.npy"

# The 24 RadioML 2018.01A modulation classes, in the order the model outputs.
CLASS_NAMES = [
    "32PSK",
    "16APSK",
    "32QAM",
    "FM",
    "GMSK",
    "32APSK",
    "OQPSK",
    "8ASK",
    "BPSK",
    "8PSK",
    "AM-SSB-SC",
    "4ASK",
    "16PSK",
    "64APSK",
    "128QAM",
    "128APSK",
    "AM-DSB-SC",
    "AM-SSB-WC",
    "64QAM",
    "QPSK",
    "256QAM",
    "AM-DSB-WC",
    "OOK",
    "16QAM",
]

EXPECTED_SAMPLE_SHAPE = (1024, 2)


# --------------------------------------------------------------------------- #
# Model loading (cached so it only happens once)
# --------------------------------------------------------------------------- #
def _build_model() -> tf.keras.Model:
    """Recreate the CNN architecture used during training."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=EXPECTED_SAMPLE_SHAPE, name="input_layer"),
            tf.keras.layers.Conv1D(16, 3, activation="relu", name="conv1d"),
            tf.keras.layers.MaxPooling1D(2, name="max_pooling1d"),
            tf.keras.layers.Conv1D(32, 3, activation="relu", name="conv1d_1"),
            tf.keras.layers.MaxPooling1D(2, name="max_pooling1d_1"),
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(64, activation="relu", name="dense"),
            tf.keras.layers.Dense(24, activation="softmax", name="dense_1"),
        ]
    )


@st.cache_resource(show_spinner="Loading model…")
def load_model(path: str) -> tf.keras.Model:
    """Load trained weights into the known architecture (avoids Keras version mismatch)."""
    model = _build_model()
    with zipfile.ZipFile(path) as archive:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights_path = os.path.join(tmpdir, "model.weights.h5")
            with open(weights_path, "wb") as weights_file:
                weights_file.write(archive.read("model.weights.h5"))
            model.load_weights(weights_path)
    return model


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #
def run_inference(model, sample: np.ndarray) -> np.ndarray:
    """Reshape a single (1024, 2) sample to a batch and return class probabilities."""
    batch = sample.reshape(1, *EXPECTED_SAMPLE_SHAPE).astype("float32")
    logits = model.predict(batch, verbose=0)[0]

    # If the model already outputs a softmax, sum ≈ 1 and this is a no-op-ish
    # normalization; otherwise convert raw logits into probabilities.
    if not np.isclose(logits.sum(), 1.0, atol=1e-3) or (logits < 0).any():
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
    else:
        probs = logits
    return probs


def validate_sample(sample: np.ndarray) -> Optional[np.ndarray]:
    """Return a valid (1024, 2) sample or None after showing an error."""
    if sample.ndim == 3 and sample.shape[0] == 1:
        sample = sample[0]

    if sample.shape != EXPECTED_SAMPLE_SHAPE:
        st.error(
            f"Invalid shape **{sample.shape}**. "
            f"Each sample must have shape **{EXPECTED_SAMPLE_SHAPE}** "
            "(1024 time steps × 2 I/Q channels)."
        )
        return None
    return sample


def show_signal(sample: np.ndarray) -> None:
    """Visualize the IQ sample as a time-series and constellation plot."""
    import pandas as pd

    time_axis = np.arange(sample.shape[0])
    waveform = pd.DataFrame(
        {
            "I (in-phase)": sample[:, 0],
            "Q (quadrature)": sample[:, 1],
        },
        index=time_axis,
    )
    constellation = pd.DataFrame(
        {"I": sample[:, 0], "Q": sample[:, 1]},
    )

    wave_col, const_col = st.columns(2)
    with wave_col:
        st.markdown("**IQ waveform**")
        st.caption("I and Q components over 1024 time steps")
        st.line_chart(waveform, height=260, use_container_width=True)
    with const_col:
        st.markdown("**Constellation**")
        st.caption("I vs Q scatter — each point is one time step")
        st.scatter_chart(constellation, x="I", y="Q", height=260, use_container_width=True)


def show_results(sample: np.ndarray, source_label: str, *, show_preview: bool = True) -> None:
    """Run inference and render prediction UI."""
    st.success(
        f"Loaded **{source_label}** — shape {sample.shape}, dtype `{sample.dtype}`."
    )

    if show_preview:
        st.subheader("Signal preview")
        show_signal(sample)

    with st.spinner("Running inference…"):
        probs = run_inference(model, sample)

    top_idx = int(np.argmax(probs))
    top_label = CLASS_NAMES[top_idx]
    top_conf = float(probs[top_idx])

    st.subheader("Prediction")
    col1, col2 = st.columns(2)
    col1.metric("Predicted modulation", top_label)
    col2.metric("Confidence", f"{top_conf * 100:.1f}%")

    st.progress(min(max(top_conf, 0.0), 1.0))

    st.subheader("Probability distribution")
    chart_data = {name: float(p) for name, p in zip(CLASS_NAMES, probs)}
    chart_data = dict(sorted(chart_data.items(), key=lambda kv: kv[1], reverse=True))
    st.bar_chart(chart_data, height=420, use_container_width=True)

    st.subheader("Top 5 predictions")
    order = np.argsort(probs)[::-1][:5]
    top5 = [
        {"Modulation": CLASS_NAMES[i], "Confidence": f"{probs[i] * 100:.2f}%"}
        for i in order
    ]
    st.table(top5)


# --------------------------------------------------------------------------- #
# Page layout
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="RadioML Modulation Classifier",
    page_icon="📡",
    layout="centered",
)

st.title("📡 RadioML Modulation Classifier")
st.markdown(
    """
    Upload a single **IQ signal sample** and this app will predict which of the
    **24 RadioML 2018 modulation schemes** it belongs to.

    - The file must be a NumPy `.npy` array with shape **(1024, 2)** — 1024 time
      steps, each with an in-phase (I) and quadrature (Q) component.
    - The model runs entirely on your machine; nothing is uploaded anywhere.
    """
)

with st.expander("How do I create a compatible .npy file?"):
    st.markdown(
        """
        A valid sample is a NumPy array of shape `(1024, 2)` and dtype float.
        For example:

        ```python
        import numpy as np
        sample = my_iq_signal            # shape (1024, 2)
        np.save("sample.npy", sample)
        ```

        Then upload `sample.npy` below, or click **Try demo sample** to see a live example.
        """
    )

# Load the model up front so any error is surfaced immediately.
if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file `{MODEL_PATH}` was not found next to `app.py`. "
        "Please place the trained model in this folder and reload."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to load the model: {exc}")
    st.stop()


# --------------------------------------------------------------------------- #
# Demo preview (always visible)
# --------------------------------------------------------------------------- #
demo_sample = None
if os.path.exists(DEMO_PATH):
    demo_sample = np.load(DEMO_PATH)
    if demo_sample.shape == EXPECTED_SAMPLE_SHAPE:
        st.subheader("Demo sample")
        st.markdown(
            "This is the bundled **synthetic QPSK** IQ signal the demo uses. "
            "Each row is one time step; column 0 is **I** (in-phase), column 1 is **Q** (quadrature)."
        )
        show_signal(demo_sample)

        with st.expander("View raw sample values (first 10 time steps)"):
            import pandas as pd

            preview = pd.DataFrame(
                demo_sample[:10],
                columns=["I (in-phase)", "Q (quadrature)"],
            )
            preview.index.name = "Time step"
            st.dataframe(preview, use_container_width=True)

# --------------------------------------------------------------------------- #
# Demo + file upload
# --------------------------------------------------------------------------- #
st.subheader("Get started")
demo_col, upload_col = st.columns([1, 2])

with demo_col:
    st.markdown("**Quick demo**")
    st.caption("Classify the demo sample shown above.")
    try_demo = st.button("Classify demo sample", type="primary", use_container_width=True)

with upload_col:
    uploaded = st.file_uploader(
        "Or upload your own IQ sample (.npy, shape 1024 × 2)",
        type=["npy"],
    )

if try_demo:
    if demo_sample is None:
        st.error(
            f"Demo file `{DEMO_PATH}` was not found or has the wrong shape. "
            "Upload your own sample instead."
        )
        st.stop()
    show_results(demo_sample, "demo sample (synthetic QPSK signal)", show_preview=False)
    st.stop()

if uploaded is None:
    st.info("Review the demo sample above, click **Classify demo sample**, or upload your own `.npy` file.")
    st.stop()

try:
    sample = validate_sample(np.load(uploaded))
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read the uploaded file as a NumPy array: {exc}")
    st.stop()

if sample is None:
    st.stop()

show_results(sample, uploaded.name)
