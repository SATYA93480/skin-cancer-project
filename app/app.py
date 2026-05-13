from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "saved_models" / "model.h5"
IMAGE_SIZE = (128, 128)
PREDICTION_THRESHOLD = 0.65


@st.cache_resource
def load_trained_model():
    """Load and cache the trained Keras model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return load_model(MODEL_PATH)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize, normalize, and expand image dimensions for model inference."""
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

        /* ── Reset & Base ────────────────────────────────── */
        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }

        .stApp {
            background: #0b0f1a;
            color: #e2e8f0;
        }

        /* ── Hide default Streamlit chrome ───────────────── */
        #MainMenu, footer, header { visibility: hidden; }
        .block-container {
            padding: 0 !important;
            max-width: 100% !important;
        }

        /* ── Page wrapper ────────────────────────────────── */
        .page-wrapper {
            # min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 3rem 1.5rem 5rem;
            background:
                radial-gradient(ellipse 70% 50% at 20% -10%, rgba(56,189,248,0.07) 0%, transparent 60%),
                radial-gradient(ellipse 60% 40% at 90% 110%, rgba(168,85,247,0.06) 0%, transparent 55%),
                #0b0f1a;
        }

        /* ── Header ──────────────────────────────────────── */
        .app-header {
            width: 100%;
            max-width: 720px;
            margin-bottom: 3rem;
            text-align: center;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(56,189,248,0.1);
            border: 1px solid rgba(56,189,248,0.25);
            color: #38bdf8;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            padding: 5px 14px;
            border-radius: 999px;
            margin-bottom: 1.25rem;
        }

        .app-title {
            font-family: 'DM Serif Display', serif;
            font-size: clamp(2rem, 5vw, 3.25rem);
            font-weight: 400;
            line-height: 1.15;
            color: #f1f5f9;
            margin: 0 0 1rem;
            letter-spacing: -0.01em;
        }

        .app-title em {
            font-style: italic;
            color: #38bdf8;
        }

        .app-subtitle {
            font-size: 0.98rem;
            font-weight: 300;
            color: #94a3b8;
            line-height: 1.7;
            max-width: 520px;
            margin: 0 auto;
        }

        /* ── Card ────────────────────────────────────────── */
        .main-card {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 20px;
            padding: 2.5rem;
            width: 100%;
            max-width: 720px;
            backdrop-filter: blur(12px);
            box-shadow:
                0 0 0 1px rgba(56,189,248,0.04) inset,
                0 32px 64px rgba(0,0,0,0.4);
        }

        /* ── Uploader ────────────────────────────────────── */
        [data-testid="stFileUploader"] {
            border-radius: 14px;
            overflow: hidden;
        }

        [data-testid="stFileUploadDropzone"] {
            background: rgba(56,189,248,0.03) !important;
            border: 1.5px dashed rgba(56,189,248,0.3) !important;
            border-radius: 14px !important;
            padding: 2.5rem 1rem !important;
            transition: all 0.25s ease;
        }

        [data-testid="stFileUploadDropzone"]:hover {
            background: rgba(56,189,248,0.07) !important;
            border-color: rgba(56,189,248,0.6) !important;
        }

        [data-testid="stFileUploadDropzone"] p {
            color: #94a3b8 !important;
            font-size: 0.9rem !important;
        }

        .upload-label {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #64748b;
            margin-bottom: 0.6rem;
        }

        /* ── Divider ─────────────────────────────────────── */
        .divider {
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);
            margin: 2rem 0;
        }

        /* ── Uploaded image container ────────────────────── */
        .image-wrapper {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.08);
            margin-bottom: 1.5rem;
        }

        .image-wrapper img {
            display: block;
            width: 100%;
        }

        .image-meta {
            font-size: 0.78rem;
            color: #475569;
            text-align: center;
            margin-top: 0.5rem;
        }

        /* ── Result cards ────────────────────────────────── */
        .result-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            margin-top: 1.5rem;
        }

        .result-card {
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            border: 1px solid;
        }

        .result-card.malignant {
            background: rgba(239,68,68,0.08);
            border-color: rgba(239,68,68,0.3);
        }

        .result-card.benign {
            background: rgba(34,197,94,0.08);
            border-color: rgba(34,197,94,0.25);
        }

        .result-label {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        .result-card.malignant .result-label { color: #f87171; }
        .result-card.benign   .result-label { color: #4ade80; }

        .result-value {
            font-family: 'DM Serif Display', serif;
            font-size: 1.9rem;
            font-weight: 400;
            line-height: 1;
        }

        .result-card.malignant .result-value { color: #fca5a5; }
        .result-card.benign   .result-value { color: #86efac; }

        .result-sub {
            font-size: 0.8rem;
            color: #64748b;
            margin-top: 0.3rem;
        }

        /* ── Confidence bar ──────────────────────────────── */
        .conf-section {
            margin-top: 1.25rem;
        }

        .conf-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
        }

        .conf-title {
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #64748b;
        }

        .conf-pct {
            font-family: 'DM Serif Display', serif;
            font-size: 1.1rem;
            color: #e2e8f0;
        }

        .conf-track {
            height: 6px;
            background: rgba(255,255,255,0.07);
            border-radius: 999px;
            overflow: hidden;
        }

        .conf-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.8s cubic-bezier(.22,.68,0,1.2);
        }

        .conf-fill.malignant {
            background: linear-gradient(90deg, #f87171, #ef4444);
        }

        .conf-fill.benign {
            background: linear-gradient(90deg, #4ade80, #22c55e);
        }

        /* ── Disclaimer banner ───────────────────────────── */
        .disclaimer {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            background: rgba(234,179,8,0.06);
            border: 1px solid rgba(234,179,8,0.2);
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-top: 2rem;
            font-size: 0.82rem;
            color: #a16207;
            line-height: 1.5;
        }

        .disclaimer-icon { font-size: 1rem; flex-shrink: 0; margin-top: 1px; }

        /* ── Spinner override ────────────────────────────── */
        .stSpinner > div {
            border-top-color: #38bdf8 !important;
        }

        /* ── Error override ──────────────────────────────── */
        .stAlert {
            border-radius: 10px !important;
        }

        /* ── Footer ──────────────────────────────────────── */
        .app-footer {
            margin-top: 3rem;
            text-align: center;
            font-size: 0.75rem;
            color: #334155;
            letter-spacing: 0.04em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_result(prediction: float):
    """Render the prediction result section."""
    is_malignant = prediction >= PREDICTION_THRESHOLD
    confidence = prediction if is_malignant else 1 - prediction
    conf_pct = confidence * 100
    cls = "malignant" if is_malignant else "benign"
    verdict = "Cancer Detected" if is_malignant else "No Cancer Detected"
    risk = "Danger: possible melanoma detected" if is_malignant else "No cancer detected by the model"

    st.markdown(
        f"""
        <div class="result-grid">
            <div class="result-card {cls}">
                <div class="result-label">Diagnosis</div>
                <div class="result-value">{verdict}</div>
                <div class="result-sub">{risk}</div>
            </div>
            <div class="result-card {cls}">
                <div class="result-label">Model Score</div>
                <div class="result-value">{prediction:.3f}</div>
                <div class="result-sub">Raw CNN output (0–1)</div>
            </div>
        </div>
        <div class="conf-section">
            <div class="conf-header">
                <span class="conf-title">Confidence</span>
                <span class="conf-pct">{conf_pct:.1f}%</span>
            </div>
            <div class="conf-track">
                <div class="conf-fill {cls}" style="width:{conf_pct:.1f}%"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="DermAI · Skin Lesion Analysis",
        page_icon="🔬",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    inject_custom_css()

    # ── Page wrapper open ──────────────────────────────────
    st.markdown('<div class="page-wrapper">', unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────
    st.markdown(
        """
        <div class="app-header">
            <div class="badge">🔬 &nbsp;AI-Assisted Dermatology</div>
            <h1 class="app-title">Skin Lesion<br><em>Analysis</em></h1>
            <p class="app-subtitle">
                Upload a dermoscopic image to receive an instant CNN-based assessment
                of potential melanoma. Results are provided for clinical reference only.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Main card open ─────────────────────────────────────
    st.markdown('<div class="main-card">', unsafe_allow_html=True)

    # Upload section
    st.markdown('<p class="upload-label">📁 &nbsp;Select Image</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label="upload",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        try:
            image = Image.open(uploaded_file)
            w, h = image.size

            # Display image
            st.markdown('<div class="image-wrapper">', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="image-meta">{uploaded_file.name} &nbsp;·&nbsp; {w} × {h} px</p>',
                unsafe_allow_html=True,
            )

            # Run inference
            model = load_trained_model()
            with st.spinner("Running neural network analysis…"):
                processed = preprocess_image(image)
                prediction = model.predict(processed, verbose=0)[0][0]

            render_result(prediction)

        except Exception as error:
            st.error(f"Processing failed: {error}")

    # Disclaimer
    st.markdown(
        """
        <div class="disclaimer">
            <span class="disclaimer-icon">⚠️</span>
            <span>
                <strong style="color:#ca8a04;">For informational use only.</strong>
                This tool does not constitute medical advice. Always consult a qualified
                dermatologist or healthcare professional for clinical decisions.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Close main card
    st.markdown("</div>", unsafe_allow_html=True)

    # Footer
    st.markdown(
        '<div class="app-footer">DermAI · Powered by CNN · Not a medical device</div>',
        unsafe_allow_html=True,
    )

    # Close page wrapper
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
