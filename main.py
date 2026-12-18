import base64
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


def copy_to_clipboard_button(text: str, key: str) -> None:
    """Render a cross-browser clipboard copy button safely without HTML escaping issues."""
    payload = json.dumps(text)
    components.html(
        f"""
        <div style="display: flex; justify-content: center; align-items: center; flex-direction: column; gap: 8px;">
            <button id="copy_btn_{key}"
                style="
                    padding: 12px 24px;
                    background-color: #5c6bc0;
                    color: white;
                    border: none;
                    border-radius: 10px;
                    cursor: pointer;
                    font-weight: 600;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                    transition: background-color 0.3s ease;
                ">
                📋 Copy to Clipboard
            </button>
            <span id="copy_status_{key}" style="font-size: 0.85rem; color: #28a745; font-family: 'Segoe UI', sans-serif; min-height: 1.2em;"></span>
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
                        status.textContent = "✅ Copied to Clipboard!";
                        btn.textContent = "✅ Copied!";
                        setTimeout(() => {{
                            status.textContent = "";
                            btn.textContent = "📋 Copy to Clipboard";
                        }}, 2000);
                    }} else {{
                        status.style.color = "#d9534f";
                        status.textContent = "⚠ Please select text above and press Ctrl+C / Cmd+C.";
                    }}
                }});
            }})();
        </script>
        """,
        height=85,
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
        '<h3 style="text-align: center; font-family:Segoe UI, Tahoma, Geneva, Verdana, sans-serif; color:#5c6bc0; font-size: 2rem; font-weight:700; letter-spacing:0.5px; margin-bottom:10px;">Certi Post</h3>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subheading">“Every certificate tells a story — we help you share it beautifully.”</p>',
        unsafe_allow_html=True,
    )

    if st.button("🏠 Homepage"):
        st.session_state.page = "Homepage"
        st.rerun()

    lottie_ani = load_lottiefile("share with friends.json")
    if lottie_ani:
        st_lottie(lottie_ani, height=260, key="sidebar_animation", quality="high")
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
        <div style='text-align: center; color: #666; font-size: 1em;'>
        🐞 Found a bug? <a href='mailto:madhavarapuchandrasekhara@gmail.com?subject=Bug Report'>Email us</a>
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
    if st.button("Report Bug"):
        if not bug_txt.strip():
            st.error("Please fill the field, or email us if you want to contact.")
        else:
            st.success("Bug noted! Please email us if you'd like a direct follow-up.")


# Enhanced CSS with mobile responsiveness
st.markdown(
    """
<style>
    body {
        background-color: #f8f9fa;
    }
    .main {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        min-height: 40vh;
        text-align: center;
        border-radius: 30px;
        padding: 15px;
        box-sizing: border-box;
        transition: padding 0.4s ease;
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        animation: subtleGradient 10s ease infinite;
    }
    @media (max-width: 768px) {
        .main {
            padding: 10px;
            min-height: auto;
        }
        .main-heading { font-size: 2rem; }
        .main-subheading { font-size: 1.1rem; margin-bottom: 30px; }
        .stButton > button, .stDownloadButton > button {
            width: 100%;
            font-size: 1rem;
            padding: 12px 20px;
            margin: 10px 0;
        }
        .upload-instruction { font-size: 1rem; }
        .uploader-container { padding: 15px; }
        .section-title { font-size: 1.6rem; }
        .stTextArea textarea { height: 300px !important; }
        img { max-width: 100% !important; height: auto; }
        div[data-testid="column"] { width: 100% !important; margin-bottom: 10px; }
        section[data-testid="stSidebar"] { width: 100% !important; }
    }
    .main-heading {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 3rem;
        font-weight: 700;
        color: transparent;
        background: linear-gradient(135deg, #3f51b5 0%, #5c6bc0 100%);
        -webkit-background-clip: text;
        background-clip: text;
        letter-spacing: 1px;
        margin-bottom: 10px;
        animation: fadeInDown 1s ease-out;
    }
    .main-subheading {
        font-size: 1.5rem;
        color: #6c757d;
        margin-bottom: 60px;
        animation: fadeInUp 1s ease-out 0.3s;
        opacity: 0;
        animation-fill-mode: forwards;
    }
    .stButton > button, .stDownloadButton > button {
        background-color: #5c6bc0;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 12px 24px;
        border: none;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        width: 100%;
        margin: 8px 0;
        animation: buttonPulse 2s infinite;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #3f51b5;
        color: white;
        transform: scale(1.02);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .upload-instruction {
        font-weight: 700;
        font-size: 1.2rem;
        color: #333;
        text-align: center;
        margin-bottom: 20px;
        animation: fadeInUp 1s ease-out;
        letter-spacing: 0.5px;
    }
    .uploader-container {
        border: 2px dashed #5c6bc0;
        border-radius: 10px;
        padding: 20px;
        background-color: #f8f9fa;
        transition: border-color 0.3s ease;
        animation: fadeIn 1.5s ease-in-out;
    }
    .uploader-container:hover {
        border-color: #3f51b5;
    }
    .section-title {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 2rem;
        font-weight: 600;
        color: #3f51b5;
        text-align: center;
        margin-bottom: 20px;
        animation: slideInLeft 1s ease-out;
    }
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-50px); }
        to { opacity: 1; transform: translateX(0); }
    }
    @keyframes buttonPulse {
        0% { box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); }
        50% { box-shadow: 0 4px 12px rgba(92, 107, 192, 0.3); }
        100% { box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); }
    }
    @keyframes subtleGradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .subheading {
        text-align: center;
        font-size: 1.25rem;
        color: #666;
        margin-bottom: 10px;
        font-style: italic;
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
    <div class="main">
        <h1 class="main-heading">🚀 CertiPost: AI Content Generator for Certifications & Projects</h1>
        <p class="main-subheading">Turn your certificates and project files into engaging LinkedIn posts and GitHub READMEs — effortlessly!</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("<br><br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✍ LinkedIn Post", key="linkedin_button"):
            st.session_state.page = "LinkedIn Post"
            st.rerun()
    with col2:
        if st.button("📘 GitHub ReadMe", key="github_button"):
            st.session_state.page = "GitHub Read Me"
            st.rerun()

else:
    cols = st.columns([0.15, 0.85])
    with cols[0]:
        if st.button("← Back", key="back_button"):
            st.session_state.page = "Homepage"
            st.rerun()

    option = st.session_state.page

    if option == "LinkedIn Post":
        st.markdown('<h2 class="section-title">✍ Generate LinkedIn Post</h2>', unsafe_allow_html=True)
        st.markdown(
            """
        <div class="uploader-container">
            <p class="upload-instruction">📄 Upload your certificate PDF and watch it transform into a sleek " HD image " with a professionally written LinkedIn post — all in one click!</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.markdown("<br><br>", unsafe_allow_html=True)

        pdf_file = st.file_uploader(
            label="Upload your PDF certificate",
            type="pdf",
            label_visibility="hidden",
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

                original_name = pathlib.Path(pdf_file.name).stem
                images = convert_pdf_to_images(pdf_content)
                base64_images: list[str] = []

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

                            col_left, col_center, col_right = st.columns([1, 2, 1])
                            with col_center:
                                st.image(png_bytes, use_container_width=True)
                                st.download_button(
                                    label=f"⬇ Download {img_name}",
                                    data=png_bytes,
                                    file_name=img_name,
                                    mime="image/png",
                                    key=f"download_cert_img_{i}_{file_digest[:8]}",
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

                    regen_cols = st.columns([0.3, 0.7])
                    with regen_cols[0]:
                        if st.button("🔄 Regenerate Post"):
                            for key_name in ("linkedin_post", "linkedin_model", "linkedin_error"):
                                st.session_state.pop(key_name, None)
                            st.session_state.linkedin_gen_count = st.session_state.get("linkedin_gen_count", 0) + 1
                            st.rerun()

                    if "linkedin_post" not in st.session_state and "linkedin_error" not in st.session_state:
                        with st.spinner("Generating LinkedIn post..."):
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
                                    # Vision fallback for scanned / image-only PDF certificates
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

                    if st.session_state.get("linkedin_error"):
                        st.error(f"OpenRouter API error: {st.session_state.linkedin_error}")

                    linkedin_post = st.session_state.get("linkedin_post", "")
                    market_score = st.session_state.get("market_score", 50)

                    with st.container():
                        st.markdown(
                            f"<p style='font-weight:600; font-size: 1.8rem; color:#3f51b5;'>📊 Certificate Market Value Score: {market_score}/100</p>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            """
                            <p style='font-size: 0.9rem; color:#666;'>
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
                            height=500,
                            key=f"linkedin_area_{file_digest[:8]}_{gen_id}",
                        )

                        action_cols = st.columns([1, 1])
                        with action_cols[0]:
                            copy_to_clipboard_button(edited_post, f"linkedin_{gen_id}")
                        with action_cols[1]:
                            linkedin_share_url = build_linkedin_share_url(edited_post)
                            components.html(
                                f"""
                                <div style='display: flex; justify-content: center; align-items: center;'>
                                    <a href="{linkedin_share_url}" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">
                                        <button style="
                                            padding: 12px 24px;
                                            background-color: #0A66C2;
                                            color: white;
                                            border: none;
                                            border-radius: 10px;
                                            cursor: pointer;
                                            font-weight: 600;
                                            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                                            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                                            transition: background-color 0.4s ease;">
                                            🔗 Share on LinkedIn
                                        </button>
                                    </a>
                                </div>
                                """,
                                height=85,
                            )

                        col_preview, _ = st.columns([1, 1])
                        with col_preview:
                            if st.button("👀 Preview (See How It Looks Like)", key="preview_linkedin"):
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
            <p class="upload-instruction">🗂️ Upload your Main Project File and get a clean, professional GitHub README — generated just for you in seconds! — all in one click!</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.markdown("<br><br>", unsafe_allow_html=True)

        file = st.file_uploader(
            "GitHub Project",
            label_visibility="hidden",
            help="Upload a source code or text project file (up to 10MB) to generate your README.",
        )

        if file:
            raw_bytes = file.getvalue()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                st.error("File size exceeds 10MB limit. Please upload a smaller project file.")
            else:
                try:
                    file_text, was_truncated = validate_and_decode_project_file(raw_bytes)
                except ValueError as val_err:
                    st.error(str(val_err))
                    file_text = ""
                    was_truncated = False

                if file_text:
                    if was_truncated:
                        st.info("Large file detected — analyzing the first 24,000 characters for README generation.")

                    file_digest = compute_content_digest(raw_bytes, file.name)
                    if st.session_state.get("last_github_digest") != file_digest:
                        for key_name in ("readme_text", "readme_model", "readme_error"):
                            st.session_state.pop(key_name, None)
                        st.session_state.last_github_digest = file_digest
                        st.session_state.readme_gen_count = st.session_state.get("readme_gen_count", 0) + 1

                    regen_cols = st.columns([0.3, 0.7])
                    with regen_cols[0]:
                        if st.button("🔄 Regenerate README"):
                            for key_name in ("readme_text", "readme_model", "readme_error"):
                                st.session_state.pop(key_name, None)
                            st.session_state.readme_gen_count = st.session_state.get("readme_gen_count", 0) + 1
                            st.rerun()

                    if "readme_text" not in st.session_state and "readme_error" not in st.session_state:
                        with st.spinner("Generating GitHub README..."):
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

                        action_cols = st.columns([1, 1])
                        with action_cols[0]:
                            copy_to_clipboard_button(edited_readme, f"readme_{gen_id}")
                        with action_cols[1]:
                            github_url = "https://github.com/new"
                            components.html(
                                f"""
                                <div style='display: flex; justify-content: center; align-items: center;'>
                                    <a href='{github_url}' target='_blank' rel='noopener noreferrer' style='text-decoration: none;'>
                                        <button style="
                                            padding: 12px 24px;
                                            background-color: #24292F;
                                            color: white;
                                            border: none;
                                            border-radius: 10px;
                                            cursor: pointer;
                                            font-weight: 600;
                                            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                                            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                                            transition: background-color 0.4s ease;">
                                            🚀 Upload to GitHub
                                        </button>
                                    </a>
                                </div>
                                """,
                                height=85,
                            )

                        preview_col, download_col = st.columns([1, 1])
                        with download_col:
                            st.download_button(
                                label="⬇ Download README.md",
                                data=edited_readme.encode("utf-8"),
                                file_name="README.md",
                                mime="text/markdown",
                                key=f"download_readme_{file_digest[:8]}_{gen_id}",
                            )
                        with preview_col:
                            if st.button("👀 Preview (See How It Looks Like)", key="preview_readme"):
                                st.markdown(edited_readme)
                    else:
                        st.info("No README generated yet. Try regenerating or check your API settings / upload.")

    st.markdown("---", unsafe_allow_html=True)

active_model_label = st.session_state.get("last_used_model")
model_attribution = (
    f"✨ Responses generated via OpenRouter AI (<code>{active_model_label}</code>)."
    if active_model_label
    else "✨ Responses powered by OpenRouter AI."
)
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div style='text-align: center; font-size: 0.9em; color: #888;'>
        Designed & Developed by <strong>Madhavarapu. Chandra Sekhara Sri Sai</strong><br>
        <em>{model_attribution}</em>
    </div>
    """,
    unsafe_allow_html=True,
)
