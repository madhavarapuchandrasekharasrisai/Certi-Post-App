import base64
import html
import json
import pathlib
from io import BytesIO

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageEnhance, ImageFilter
from streamlit_lottie import st_lottie

from services import (
    MODEL_PRESETS,
    OpenRouterAuthError,
    build_linkedin_share_url,
    calculate_certification_score,
    compute_content_digest,
    create_openrouter_client,
    extract_text_from_pdf_bytes,
    generate_ai_content,
    get_candidate_models,
    render_pdf_to_images,
    resolve_openrouter_config,
    validate_and_decode_project_file,
)

APP_DIR = pathlib.Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

st.set_page_config(
    page_title="CertiPost — AI Content Generator for Certificates & Projects",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_client(api_key: str, base_url: str):
    return create_openrouter_client(api_key=api_key, base_url=base_url)


@st.cache_data
def load_lottiefile(filepath: str):
    resolved_path = APP_DIR / filepath
    try:
        with open(resolved_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data
def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    try:
        return extract_text_from_pdf_bytes(pdf_bytes)
    except Exception as exc:
        st.error(f"Error extracting text from PDF: {exc}")
        return ""


@st.cache_data
def convert_pdf_to_images(pdf_content: bytes) -> list[bytes]:
    try:
        return render_pdf_to_images(pdf_content)
    except Exception as exc:
        st.error(f"Error converting PDF: {exc}")
        return []


@st.cache_data
def cached_certification_score(extracted_text: str) -> int:
    return calculate_certification_score(extracted_text)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_loading_button(placeholder, label: str) -> None:
    """Display a centered animated loading button inside the given placeholder."""
    safe_label = html.escape(label)
    placeholder.markdown(
        f"""
        <div class="loading-btn-wrapper">
            <div class="certipost-loading-btn" role="status" aria-busy="true">
                <span class="certipost-spinner" aria-hidden="true"></span>
                <span>{safe_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_action_link_button(
    label: str,
    url: str,
    bg_gradient: str,
    hover_gradient: str,
    shadow_rgba: str,
) -> None:
    """Render a centered, touch-friendly external action button styled consistently with app buttons."""
    safe_label = html.escape(label)
    safe_url = html.escape(url, quote=True)
    components.html(
        f"""
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; }}
            body {{
                background: transparent;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }}
            .action-wrap {{
                display: flex;
                justify-content: center;
                align-items: center;
                width: 100%;
                padding: 4px 2px;
            }}
            .action-link {{
                display: block;
                width: 100%;
                text-decoration: none;
            }}
            .action-btn {{
                width: 100%;
                min-height: 48px;
                padding: 12px 22px;
                background: {bg_gradient};
                color: #ffffff;
                border: none;
                border-radius: 12px;
                cursor: pointer;
                font-size: 1rem;
                font-weight: 600;
                letter-spacing: 0.2px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
                box-shadow: 0 6px 16px {shadow_rgba};
                transition: transform 0.22s ease, box-shadow 0.22s ease, background 0.22s ease;
            }}
            .action-btn:hover {{
                background: {hover_gradient};
                transform: translateY(-2px);
                box-shadow: 0 10px 22px {shadow_rgba};
            }}
            .action-btn:active {{
                transform: translateY(0);
            }}
        </style>
        <div class="action-wrap">
            <a class="action-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">
                <button type="button" class="action-btn">{safe_label}</button>
            </a>
        </div>
        """,
        height=78,
    )


def copy_to_clipboard_button(text: str, key: str) -> None:
    """Render a centered cross-browser clipboard copy button matched to the app theme."""
    payload = json.dumps(text)
    components.html(
        f"""
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; }}
            body {{
                background: transparent;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }}
            .copy-wrap {{
                display: flex;
                justify-content: center;
                align-items: center;
                flex-direction: column;
                gap: 6px;
                width: 100%;
                padding: 4px 2px;
            }}
            .copy-btn {{
                width: 100%;
                min-height: 48px;
                padding: 12px 22px;
                background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
                color: #ffffff;
                border: none;
                border-radius: 12px;
                cursor: pointer;
                font-size: 1rem;
                font-weight: 600;
                letter-spacing: 0.2px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
                box-shadow: 0 6px 16px rgba(79, 70, 229, 0.24);
                transition: transform 0.22s ease, box-shadow 0.22s ease, background 0.22s ease;
            }}
            .copy-btn:hover {{
                background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%);
                transform: translateY(-2px);
                box-shadow: 0 10px 22px rgba(79, 70, 229, 0.34);
            }}
            .copy-btn:active {{
                transform: translateY(0);
            }}
            .copy-status {{
                font-size: 0.85rem;
                color: #16a34a;
                min-height: 1.2em;
                text-align: center;
            }}
        </style>
        <div class="copy-wrap">
            <button type="button" id="copy_btn_{key}" class="copy-btn">
                📋 Copy to Clipboard
            </button>
            <span id="copy_status_{key}" class="copy-status"></span>
        </div>
        <script>
            (function() {{
                const textToCopy = {payload};
                const btn = document.getElementById("copy_btn_{key}");
                const status = document.getElementById("copy_status_{key}");

                function fallbackCopy(val) {{
                    const ta = document.createElement("textarea");
                    ta.value = val;
                    ta.style.position = "fixed";
                    ta.style.opacity = "0";
                    document.body.appendChild(ta);
                    ta.focus();
                    ta.select();
                    let ok = false;
                    try {{
                        ok = document.execCommand("copy");
                    }} catch (e) {{
                        ok = false;
                    }}
                    document.body.removeChild(ta);
                    return ok;
                }}

                btn.addEventListener("click", async () => {{
                    let copied = false;
                    if (navigator.clipboard && window.isSecureContext) {{
                        try {{
                            await navigator.clipboard.writeText(textToCopy);
                            copied = true;
                        }} catch (err) {{
                            copied = fallbackCopy(textToCopy);
                        }}
                    }} else {{
                        copied = fallbackCopy(textToCopy);
                    }}

                    if (copied) {{
                        status.style.color = "#16a34a";
                        status.textContent = "✅ Copied to Clipboard!";
                        btn.textContent = "✅ Copied!";
                        setTimeout(() => {{
                            status.textContent = "";
                            btn.textContent = "📋 Copy to Clipboard";
                        }}, 2000);
                    }} else {{
                        status.style.color = "#dc2626";
                        status.textContent = "⚠ Please select text above and press Ctrl+C / Cmd+C.";
                    }}
                }});
            }})();
        </script>
        """,
        height=92,
    )


def get_active_config():
    """Safely resolve OpenRouter configuration without crashing if secrets.toml is absent."""
    secrets_obj = None
    try:
        secrets_obj = st.secrets.to_dict()
    except Exception:
        local_secrets_path = APP_DIR / ".streamlit" / "secrets.toml"
        if local_secrets_path.is_file():
            try:
                import tomllib

                with open(local_secrets_path, "rb") as f:
                    secrets_obj = tomllib.load(f)
            except Exception:
                secrets_obj = None

    return resolve_openrouter_config(
        secrets=secrets_obj,
        override_api_key=st.session_state.get("custom_api_key"),
    )


def render_sidebar() -> None:
    st.markdown(
        '<h3 class="sidebar-brand">Certi Post</h3>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subheading">“Every certificate tells a story — we help you share it beautifully.”</p>',
        unsafe_allow_html=True,
    )

    if st.button("🏠 Homepage", key="sidebar_homepage_btn", use_container_width=True):
        st.session_state.page = "Homepage"
        st.rerun()

    lottie_ani = load_lottiefile("share with friends.json")
    if lottie_ani:
        st_lottie(lottie_ani, height=240, key="sidebar_animation", quality="high")
    else:
        st.warning("⚠ Failed to load animation.")

    config = get_active_config()
    with st.expander("⚙️ AI Model & API Settings", expanded=not config.is_valid):
        preset_options = list(MODEL_PRESETS.keys()) + ["Custom Model ID"]
        selected_preset = st.selectbox(
            "AI Model Mode",
            options=preset_options,
            index=0,
            key="model_preset_choice",
            help="Auto uses reliable free models first and falls back automatically if a model is rate-limited or retired.",
        )
        if selected_preset == "Custom Model ID":
            st.text_input(
                "Custom OpenRouter Model ID",
                key="custom_model_id",
                placeholder="e.g. mistralai/mistral-small-3.2-24b-instruct",
            )

        if not config.is_valid:
            st.warning("Add a valid OpenRouter API key below (or in Streamlit Secrets / `.streamlit/secrets.toml`).")

        st.text_input(
            "Override OpenRouter API Key (optional)",
            type="password",
            key="custom_api_key",
            placeholder="sk-or-v1-...",
            help="Used only for this browser session; overrides .streamlit/secrets.toml if set.",
        )

    settings_sig = (
        get_active_config().api_key,
        st.session_state.get("model_preset_choice"),
        st.session_state.get("custom_model_id", ""),
    )
    if st.session_state.get("last_settings_sig") != settings_sig:
        st.session_state.last_settings_sig = settings_sig
        st.session_state.pop("linkedin_error", None)
        st.session_state.pop("readme_error", None)

    st.markdown(
        """
        <div class="bug-prompt">
            🐞 Found a bug? <a href="mailto:madhavarapuchandrasekhara@gmail.com?subject=Bug Report">Email us</a>
            or report it below
        </div>
        """,
        unsafe_allow_html=True,
    )

    bug_txt = st.text_input(
        "Quick bug report:",
        placeholder="Briefly describe the issue...",
        label_visibility="collapsed",
    )
    if st.button("Report Bug", key="sidebar_report_bug_btn", use_container_width=True):
        if not bug_txt.strip():
            st.error("Please fill the field, or email us if you want to contact.")
        else:
            st.success("Bug noted! Please email us if you'd like a direct follow-up.")


# Enhanced responsive CSS for desktop & mobile
st.markdown(
    """
<style>
    html, body, .stApp {
        overflow-x: hidden;
    }

    div[data-testid="stMainBlockContainer"] {
        max-width: 1120px;
        padding-top: 3.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hero Card */
    .hero-card {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        max-width: 880px;
        margin: 0.75rem auto 2rem auto;
        padding: clamp(1.75rem, 4vw, 3.25rem) clamp(1.25rem, 4vw, 2.75rem);
        border-radius: 24px;
        box-sizing: border-box;
        background: linear-gradient(135deg, #ffffff 0%, #eef2ff 55%, #e0e7ff 100%);
        border: 1px solid rgba(99, 102, 241, 0.16);
        box-shadow: 0 14px 36px rgba(63, 81, 181, 0.09);
        animation: fadeIn 0.7s ease-out;
    }

    .main-heading {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: clamp(1.6rem, 4vw, 2.85rem);
        line-height: 1.22;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.85rem 0;
        animation: fadeInDown 0.7s ease-out;
    }

    .hero-emoji {
        display: inline-block;
        margin-right: 0.2rem;
    }

    .hero-title-text {
        background: linear-gradient(135deg, #312e81 0%, #4f46e5 55%, #6366f1 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }

    .main-subheading {
        font-size: clamp(0.98rem, 2.2vw, 1.22rem);
        line-height: 1.55;
        color: #475569;
        max-width: 650px;
        margin: 0 auto;
        animation: fadeInUp 0.8s ease-out 0.15s;
        opacity: 0;
        animation-fill-mode: forwards;
    }

    /* Sidebar polish */
    .sidebar-brand {
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #4f46e5;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: 0.3px;
        margin-bottom: 0.35rem;
    }

    .subheading {
        text-align: center;
        font-size: 1rem;
        line-height: 1.45;
        color: #64748b;
        margin: 0 auto 1rem auto;
        font-style: italic;
    }

    .bug-prompt {
        text-align: center;
        color: #64748b;
        font-size: 0.92rem;
        margin: 0.75rem 0 0.5rem 0;
    }

    /* Global Button Centering & Styling (all Streamlit buttons & download buttons) */
    div[data-testid="stButton"],
    div[data-testid="stDownloadButton"],
    .stButton,
    .stDownloadButton {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }

    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button,
    .stButton > button,
    .stDownloadButton > button {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0.5rem !important;
        width: 100% !important;
        min-height: 48px !important;
        padding: 0.72rem 1.35rem !important;
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
        color: #ffffff !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.2px !important;
        border: none !important;
        border-radius: 12px !important;
        cursor: pointer !important;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.24) !important;
        transition: transform 0.22s ease, box-shadow 0.22s ease, background 0.22s ease !important;
        margin: 0.25rem 0 !important;
        white-space: nowrap !important;
    }

    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover,
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%) !important;
        color: #ffffff !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 22px rgba(79, 70, 229, 0.34) !important;
    }

    div[data-testid="stButton"] > button:active,
    div[data-testid="stDownloadButton"] > button:active,
    .stButton > button:active,
    .stDownloadButton > button:active {
        transform: translateY(0) !important;
    }

    div[data-testid="stButton"] > button p,
    div[data-testid="stDownloadButton"] > button p {
        margin: 0 !important;
        font-weight: 600 !important;
        color: #ffffff !important;
    }

    /* Animated Loading Button shown immediately after file upload */
    .loading-btn-wrapper {
        display: flex;
        justify-content: center;
        align-items: center;
        width: 100%;
        margin: 1rem 0 1.25rem 0;
    }

    .certipost-loading-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 0.7rem;
        width: 100%;
        max-width: 380px;
        min-height: 50px;
        padding: 0.78rem 1.5rem;
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #7c3aed 100%);
        background-size: 200% 200%;
        color: #ffffff;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 1rem;
        font-weight: 600;
        border: none;
        border-radius: 12px;
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.28);
        cursor: wait;
        opacity: 0.96;
        animation: subtleGradient 2.4s ease infinite;
    }

    .certipost-spinner {
        width: 18px;
        height: 18px;
        border: 2.5px solid rgba(255, 255, 255, 0.35);
        border-top-color: #ffffff;
        border-radius: 50%;
        flex-shrink: 0;
        animation: certipostSpin 0.75s linear infinite;
    }

    /* Uploader & Section Cards */
    .section-title {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: clamp(1.45rem, 3.5vw, 2rem);
        font-weight: 700;
        color: #3730a3;
        text-align: center;
        margin: 0.5rem 0 1rem 0;
    }

    .uploader-container {
        max-width: 820px;
        margin: 0 auto 1rem auto;
        border: 2px dashed #6366f1;
        border-radius: 16px;
        padding: clamp(1rem, 3vw, 1.5rem);
        background: linear-gradient(135deg, #f8faff 0%, #eef2ff 100%);
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }

    .uploader-container:hover {
        border-color: #4338ca;
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.08);
    }

    .upload-instruction {
        font-weight: 600;
        font-size: clamp(0.95rem, 2.3vw, 1.12rem);
        line-height: 1.5;
        color: #1e293b;
        text-align: center;
        margin: 0;
    }

    .score-title {
        font-weight: 700;
        font-size: clamp(1.2rem, 3.2vw, 1.75rem);
        color: #3730a3;
        text-align: center;
        margin: 1rem 0 0.4rem 0;
    }

    .score-desc {
        font-size: 0.92rem;
        color: #475569;
        text-align: center;
        max-width: 780px;
        margin: 0 auto 1.25rem auto;
        line-height: 1.55;
    }

    .footer-note {
        text-align: center;
        font-size: 0.9rem;
        color: #64748b;
        line-height: 1.65;
        padding-top: 0.5rem;
    }

    /* Mobile Responsiveness */
    @media (max-width: 768px) {
        div[data-testid="stMainBlockContainer"] {
            padding-top: 4.5rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .hero-card {
            margin: 0.25rem auto 1.25rem auto;
            border-radius: 18px;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.65rem !important;
        }
        /* Collapse empty spacer columns on stacked mobile screens */
        div[data-testid="stColumn"]:not(:has(button, a, input, textarea, img, iframe, p, h1, h2, h3, [data-testid="stAlert"])) {
            display: none !important;
        }
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {
            min-height: 48px !important;
            font-size: 0.98rem !important;
            white-space: normal !important;
        }
        .stTextArea textarea {
            min-height: 280px !important;
        }
        img {
            max-width: 100% !important;
            height: auto !important;
        }
    }

    @keyframes certipostSpin {
        to { transform: rotate(360deg); }
    }
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    @keyframes subtleGradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
</style>
""",
    unsafe_allow_html=True,
)


def run_ai_generation(
    messages: list[dict],
    require_vision: bool = False,
    max_tokens: int = 2048,
) -> tuple[str, str]:
    """Execute AI generation using resolved config, sidebar preset, and resilient fallback."""
    config = get_active_config()
    if not config.is_valid:
        raise OpenRouterAuthError(
            "OpenRouter API key is missing or still set to a placeholder. "
            "Add your key in the sidebar under '⚙️ AI Model & API Settings', "
            "in `.streamlit/secrets.toml`, or in Streamlit Cloud Secrets."
        )

    client = get_cached_client(config.api_key, config.base_url)
    candidates = get_candidate_models(
        preset_name=st.session_state.get("model_preset_choice", "Auto (Free + Mistral Fallback)"),
        configured_model=config.configured_model,
        custom_model=st.session_state.get("custom_model_id"),
        require_vision=require_vision,
    )
    return generate_ai_content(
        client=client,
        messages=messages,
        candidate_models=candidates,
        require_vision=require_vision,
        max_tokens=max_tokens,
        base_url=config.base_url,
    )


if "page" not in st.session_state:
    st.session_state.page = "Homepage"

with st.sidebar:
    render_sidebar()

if st.session_state.page == "Homepage":
    st.markdown(
        """
        <div class="hero-card">
            <h1 class="main-heading">
                <span class="hero-emoji">🚀</span><span class="hero-title-text">CertiPost: AI Content Generator for Certifications &amp; Projects</span>
            </h1>
            <p class="main-subheading">
                Turn your certificates and project files into engaging LinkedIn posts and GitHub READMEs — effortlessly!
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, col1, col2, _ = st.columns([1.4, 2, 2, 1.4], gap="medium")
    with col1:
        if st.button("✍ LinkedIn Post", key="linkedin_button", use_container_width=True):
            st.session_state.page = "LinkedIn Post"
            st.rerun()
    with col2:
        if st.button("📘 GitHub ReadMe", key="github_button", use_container_width=True):
            st.session_state.page = "GitHub Read Me"
            st.rerun()

else:
    back_col, _ = st.columns([1.3, 6.7])
    with back_col:
        if st.button("← Back", key="back_button", use_container_width=True):
            st.session_state.page = "Homepage"
            st.rerun()

    option = st.session_state.page

    if option == "LinkedIn Post":
        st.markdown('<h2 class="section-title">✍ Generate LinkedIn Post</h2>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="uploader-container">
                <p class="upload-instruction">📄 Upload your certificate PDF and watch it transform into a sleek HD image with a professionally written LinkedIn post — all in one click!</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pdf_file = st.file_uploader(
            label="Upload your PDF certificate",
            type="pdf",
            label_visibility="collapsed",
            help="Upload your PDF certificate here. Supported file size up to 10MB.",
        )

        if pdf_file:
            pdf_content = pdf_file.getvalue()
            if len(pdf_content) > MAX_UPLOAD_BYTES:
                st.error("File size exceeds 10MB limit. Please upload a smaller file.")
            else:
                file_digest = compute_content_digest(pdf_content, pdf_file.name)
                if st.session_state.get("last_pdf_digest") != file_digest:
                    for key_name in ("linkedin_post", "linkedin_model", "market_score", "linkedin_error"):
                        st.session_state.pop(key_name, None)
                    st.session_state.last_pdf_digest = file_digest
                    st.session_state.linkedin_gen_count = st.session_state.get("linkedin_gen_count", 0) + 1

                needs_generation = (
                    "linkedin_post" not in st.session_state
                    and "linkedin_error" not in st.session_state
                )
                loading_slot = st.empty()

                original_name = pathlib.Path(pdf_file.name).stem
                base64_images: list[str] = []
                extracted_text = ""
                has_text = False
                has_images = False

                try:
                    if needs_generation:
                        render_loading_button(loading_slot, "Processing PDF certificate...")

                    images = convert_pdf_to_images(pdf_content)
                    if images:
                        for i, img_data in enumerate(images):
                            try:
                                img = Image.open(BytesIO(img_data))
                                img = img.filter(ImageFilter.SHARPEN)
                                img = ImageEnhance.Contrast(img).enhance(1.3)
                                img_resized = img.copy()
                                img_resized.thumbnail((2048, 2048))
                                png_bytes = pil_to_png_bytes(img_resized)
                                img_name = f"{original_name}.png" if len(images) == 1 else f"{original_name}_page_{i + 1}.png"

                                _, col_center, _ = st.columns([1, 2, 1])
                                with col_center:
                                    st.image(png_bytes, use_container_width=True)
                                    st.download_button(
                                        label=f"⬇ Download {img_name}",
                                        data=png_bytes,
                                        file_name=img_name,
                                        mime="image/png",
                                        key=f"download_cert_img_{i}_{file_digest[:8]}",
                                        use_container_width=True,
                                    )

                                base64_images.append(base64.b64encode(png_bytes).decode())
                            except Exception as exc:
                                st.error(f"Error processing image {i + 1}: {exc}")

                    extracted_text = extract_text_from_pdf(pdf_content)
                    has_text = bool(extracted_text.strip())
                    has_images = bool(base64_images)

                    if has_text or has_images:
                        if has_text:
                            st.session_state.market_score = cached_certification_score(extracted_text)

                        if needs_generation:
                            render_loading_button(loading_slot, "Generating LinkedIn Post...")
                            try:
                                base_instructions = (
                                    "You are a LinkedIn content expert. Given a certificate's content, write a detailed, "
                                    "friendly, and professional LinkedIn post that includes: 1) A catchy title, "
                                    "2) A celebratory statement, 3) 3–5 sentences on what was learned, "
                                    "4) A ✅ bullet list of 4–6 key topics or skills, 5) A motivational paragraph, "
                                    "6) A thank-you message, 7) 📜 Certification date (if visible), "
                                    "8) 🔗 Credential verification (if available), 9) A closing CTA, "
                                    "10) 6–10 hashtags with 15–20 emojis throughout. Also add an inspiring learning quote. "
                                    "Do not include any pre-text like 'Here is your post'."
                                )

                                if has_text:
                                    prompt_text = extracted_text[:3000]
                                    messages = [
                                        {"role": "user", "content": f"{base_instructions}\n\n{prompt_text}"}
                                    ]
                                    post_text, model_used = run_ai_generation(
                                        messages=messages,
                                        require_vision=False,
                                        max_tokens=2048,
                                    )
                                else:
                                    messages = [
                                        {
                                            "role": "user",
                                            "content": [
                                                {
                                                    "type": "text",
                                                    "text": f"{base_instructions}\n\nRead the details directly from this certificate image.",
                                                },
                                                {
                                                    "type": "image_url",
                                                    "image_url": {
                                                        "url": f"data:image/png;base64,{base64_images[0]}"
                                                    },
                                                },
                                            ],
                                        }
                                    ]
                                    post_text, model_used = run_ai_generation(
                                        messages=messages,
                                        require_vision=True,
                                        max_tokens=2048,
                                    )
                                    st.session_state.market_score = cached_certification_score(post_text)

                                st.session_state.linkedin_post = post_text
                                st.session_state.linkedin_model = model_used
                                st.session_state.last_used_model = model_used
                            except Exception as exc:
                                st.session_state.linkedin_error = str(exc)
                                st.session_state.linkedin_post = ""
                finally:
                    loading_slot.empty()

                if has_text or has_images:
                    _, regen_col, _ = st.columns([2, 2.4, 2])
                    with regen_col:
                        if st.button("🔄 Regenerate Post", key="regen_linkedin_btn", use_container_width=True):
                            for key_name in ("linkedin_post", "linkedin_model", "linkedin_error"):
                                st.session_state.pop(key_name, None)
                            st.session_state.linkedin_gen_count = st.session_state.get("linkedin_gen_count", 0) + 1
                            st.rerun()

                    if st.session_state.get("linkedin_error"):
                        st.error(f"OpenRouter API error: {st.session_state.linkedin_error}")

                    linkedin_post = st.session_state.get("linkedin_post", "")
                    market_score = st.session_state.get("market_score", 50)

                    with st.container():
                        st.markdown(
                            f"<p class='score-title'>📊 Certificate Market Value Score: {market_score}/100</p>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            """
                            <p class='score-desc'>
                            This score delivers a data-driven evaluation of your certification's market demand and relevance, informed by key content analysis and issuance timeline to support informed career decisions.
                            It serves as a strategic tool to gauge competitive edge—consider leveraging it to prioritize skill development and networking opportunities.
                            </p>
                            """,
                            unsafe_allow_html=True,
                        )

                    if linkedin_post:
                        st.subheader("✍ Generated LinkedIn Post")
                        if st.session_state.get("linkedin_model"):
                            st.caption(f"Generated with `{st.session_state.linkedin_model}`")

                        gen_id = st.session_state.get("linkedin_gen_count", 0)
                        edited_post = st.text_area(
                            "LinkedIn Post With Your Credentials.",
                            value=linkedin_post,
                            height=440,
                            key=f"linkedin_area_{file_digest[:8]}_{gen_id}",
                        )

                        _, c1, c2, _ = st.columns([0.8, 2, 2, 0.8], gap="medium")
                        with c1:
                            copy_to_clipboard_button(edited_post, f"linkedin_{gen_id}")
                        with c2:
                            linkedin_share_url = build_linkedin_share_url(edited_post)
                            render_action_link_button(
                                label="🔗 Share on LinkedIn",
                                url=linkedin_share_url,
                                bg_gradient="linear-gradient(135deg, #0A66C2 0%, #004182 100%)",
                                hover_gradient="linear-gradient(135deg, #004182 0%, #0A66C2 100%)",
                                shadow_rgba="rgba(10, 102, 194, 0.28)",
                            )

                        _, preview_col, _ = st.columns([2, 2.4, 2])
                        with preview_col:
                            show_preview = st.button(
                                "👀 Preview (See How It Looks Like)",
                                key="preview_linkedin",
                                use_container_width=True,
                            )
                        if show_preview:
                            st.markdown(edited_post)
                    else:
                        st.info("No post generated yet. Try regenerating or check your API settings / upload.")
                else:
                    st.error("Could not extract text or render pages from this PDF. Please verify the file is a valid PDF.")

    elif option == "GitHub Read Me":
        st.markdown('<h2 class="section-title">📘 Generate GitHub README</h2>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="uploader-container">
                <p class="upload-instruction">🗂️ Upload your Main Project File and get a clean, professional GitHub README — generated just for you in seconds!</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        file = st.file_uploader(
            "GitHub Project",
            label_visibility="collapsed",
            help="Upload a source code or text project file (up to 10MB) to generate your README.",
        )

        if file:
            raw_bytes = file.getvalue()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                st.error("File size exceeds 10MB limit. Please upload a smaller project file.")
            else:
                file_digest = compute_content_digest(raw_bytes, file.name)
                if st.session_state.get("last_github_digest") != file_digest:
                    for key_name in ("readme_text", "readme_model", "readme_error"):
                        st.session_state.pop(key_name, None)
                    st.session_state.last_github_digest = file_digest
                    st.session_state.readme_gen_count = st.session_state.get("readme_gen_count", 0) + 1

                needs_generation = (
                    "readme_text" not in st.session_state
                    and "readme_error" not in st.session_state
                )
                loading_slot = st.empty()
                file_text = ""
                was_truncated = False

                try:
                    if needs_generation:
                        render_loading_button(loading_slot, "Analyzing uploaded project file...")
                    try:
                        file_text, was_truncated = validate_and_decode_project_file(raw_bytes)
                    except ValueError as val_err:
                        st.error(str(val_err))
                        file_text = ""
                        was_truncated = False

                    if file_text and needs_generation:
                        render_loading_button(loading_slot, "Generating GitHub README...")
                        try:
                            prompt = (
                                "You are a professional GitHub README writer. Write a clean, comprehensive, emoji-rich README.md "
                                f"in Markdown format based on the uploaded file `{file.name}`. "
                                "Follow this section order: "
                                "1) Title with emoji, 2) 📖 Overview, 3) 📸 Screenshot (placeholder for self-upload later), "
                                "4) ✨ Features, 5) 💡 Enhancements, 6) 🛠 Technologies, 7) 🚀 Getting Started, "
                                "8) 🧑‍💻 Usage, 9) 🔄 Data Handling, 10) 📄 License, 11) 🙏 Acknowledgments. "
                                "Use proper Markdown syntax, 10–15 emojis, clear installation and usage examples, and triple backticks for code blocks. "
                                "Do not invent fake APIs or files not supported by the code, and do not include any pre-text like 'Here is your README'.\n\n"
                                f"{file_text}"
                            )
                            readme_text, model_used = run_ai_generation(
                                messages=[{"role": "user", "content": prompt}],
                                require_vision=False,
                                max_tokens=4096,
                            )
                            st.session_state.readme_text = readme_text
                            st.session_state.readme_model = model_used
                            st.session_state.last_used_model = model_used
                        except Exception as exc:
                            st.session_state.readme_error = str(exc)
                            st.session_state.readme_text = ""
                finally:
                    loading_slot.empty()

                if file_text:
                    if was_truncated:
                        st.info("Large file detected — analyzing the first 24,000 characters for README generation.")

                    _, regen_col, _ = st.columns([2, 2.4, 2])
                    with regen_col:
                        if st.button("🔄 Regenerate README", key="regen_readme_btn", use_container_width=True):
                            for key_name in ("readme_text", "readme_model", "readme_error"):
                                st.session_state.pop(key_name, None)
                            st.session_state.readme_gen_count = st.session_state.get("readme_gen_count", 0) + 1
                            st.rerun()

                    if st.session_state.get("readme_error"):
                        st.error(f"OpenRouter API error: {st.session_state.readme_error}")

                    readme_text = st.session_state.get("readme_text", "")
                    if readme_text:
                        st.subheader("📘 Generated README.md")
                        if st.session_state.get("readme_model"):
                            st.caption(f"Generated with `{st.session_state.readme_model}`")

                        gen_id = st.session_state.get("readme_gen_count", 0)
                        edited_readme = st.text_area(
                            "README",
                            value=readme_text,
                            height=400,
                            key=f"readme_area_{file_digest[:8]}_{gen_id}",
                        )

                        _, c1, c2, _ = st.columns([0.8, 2, 2, 0.8], gap="medium")
                        with c1:
                            copy_to_clipboard_button(edited_readme, f"readme_{gen_id}")
                        with c2:
                            render_action_link_button(
                                label="🚀 Upload to GitHub",
                                url="https://github.com/new",
                                bg_gradient="linear-gradient(135deg, #24292F 0%, #111827 100%)",
                                hover_gradient="linear-gradient(135deg, #111827 0%, #374151 100%)",
                                shadow_rgba="rgba(17, 24, 39, 0.28)",
                            )

                        _, preview_col, download_col, _ = st.columns([0.8, 2, 2, 0.8], gap="medium")
                        with preview_col:
                            show_readme_preview = st.button(
                                "👀 Preview (See How It Looks Like)",
                                key="preview_readme",
                                use_container_width=True,
                            )
                        with download_col:
                            st.download_button(
                                label="⬇ Download README.md",
                                data=edited_readme.encode("utf-8"),
                                file_name="README.md",
                                mime="text/markdown",
                                key=f"download_readme_{file_digest[:8]}_{gen_id}",
                                use_container_width=True,
                            )
                        if show_readme_preview:
                            st.markdown(edited_readme)
                    else:
                        st.info("No README generated yet. Try regenerating or check your API settings / upload.")

    st.markdown("---")

active_model_label = st.session_state.get("last_used_model")
model_attribution = (
    f"✨ Responses generated via OpenRouter AI (<code>{html.escape(active_model_label)}</code>)."
    if active_model_label
    else "✨ Responses powered by OpenRouter AI."
)
st.markdown(
    f"""
    <div class="footer-note">
        Designed &amp; Developed by <strong>Madhavarapu. Chandra Sekhara Sri Sai</strong><br>
        <em>{model_attribution}</em>
    </div>
    """,
    unsafe_allow_html=True,
)
