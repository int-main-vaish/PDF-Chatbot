import streamlit as st
import tempfile
import os
import time

from pdf_processor import extract_text_from_pdf, split_into_chunks
from vector_store import build_faiss_index, retrieve_similar_chunks
from llm import get_gemini_response, check_ollama_available, get_ollama_response

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* ── Background ── */
.stApp {
    background: #0d0f14;
    color: #e8eaf0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #13161e;
    border-right: 1px solid #1e2130;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e8eaf0;
}

/* ── Top header bar ── */
.app-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 28px 0 20px 0;
    border-bottom: 1px solid #1e2130;
    margin-bottom: 28px;
}
.app-header .icon {
    font-size: 2.2rem;
    line-height: 1;
}
.app-header h1 {
    font-size: 1.6rem;
    font-weight: 700;
    margin: 0;
    color: #f0f2f8;
    letter-spacing: -0.02em;
}
.app-header p {
    font-size: 0.82rem;
    color: #6b7280;
    margin: 2px 0 0 0;
    font-weight: 300;
}

/* ── Status badge ── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 20px;
}
.status-badge.ready {
    background: #0f2a1e;
    color: #34d399;
    border: 1px solid #065f46;
}
.status-badge.waiting {
    background: #1a1e2a;
    color: #6b7280;
    border: 1px solid #1e2130;
}
.status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: currentColor;
}

/* ── Chat messages ── */
.chat-wrap {
    display: flex;
    flex-direction: column;
    gap: 16px;
    margin-bottom: 12px;
}
.msg {
    display: flex;
    gap: 12px;
    animation: fadeUp 0.25s ease both;
}
.msg.user { flex-direction: row-reverse; }

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

.avatar {
    width: 34px; height: 34px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}
.avatar.bot  { background: #1a2744; color: #60a5fa; border: 1px solid #1e3a6e; }
.avatar.user { background: #1a1e2a; color: #a78bfa; border: 1px solid #2d2550; }

.bubble {
    max-width: 82%;
    padding: 13px 17px;
    border-radius: 14px;
    font-size: 0.9rem;
    line-height: 1.65;
}
.bubble.bot {
    background: #141824;
    color: #d1d5e8;
    border: 1px solid #1e2338;
    border-top-left-radius: 4px;
}
.bubble.user {
    background: #1c1535;
    color: #ddd6fe;
    border: 1px solid #2d2550;
    border-top-right-radius: 4px;
    text-align: right;
}

/* ── Divider ── */
.chat-divider {
    border: none;
    border-top: 1px solid #1e2130;
    margin: 8px 0 20px 0;
}

/* ── Welcome card ── */
.welcome-card {
    background: #141824;
    border: 1px solid #1e2338;
    border-radius: 16px;
    padding: 28px 28px 24px;
    text-align: center;
    margin: 20px 0 32px 0;
}
.welcome-card .big-icon { font-size: 2.6rem; margin-bottom: 12px; }
.welcome-card h3 {
    font-size: 1.05rem;
    font-weight: 600;
    color: #e8eaf0;
    margin: 0 0 8px 0;
}
.welcome-card p {
    font-size: 0.83rem;
    color: #6b7280;
    margin: 0;
    line-height: 1.6;
}

/* ── Hint chips ── */
.hint-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 16px;
}
.hint-chip {
    background: #1a1e2a;
    border: 1px solid #1e2130;
    border-radius: 999px;
    padding: 5px 13px;
    font-size: 0.75rem;
    color: #9ca3af;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Upload section in sidebar ── */
.upload-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #4b5563;
    margin-bottom: 8px;
}

/* ── File info card ── */
.file-card {
    background: #0f1520;
    border: 1px solid #1e2130;
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 14px;
}
.file-card .fname {
    font-size: 0.82rem;
    font-weight: 600;
    color: #e8eaf0;
    word-break: break-all;
}
.file-card .fmeta {
    font-size: 0.72rem;
    color: #6b7280;
    margin-top: 3px;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Streamlit overrides ── */
.stFileUploader > div { background: #13161e !important; border-color: #1e2130 !important; }
.stFileUploader label { color: #9ca3af !important; }
div[data-testid="stChatInput"] textarea {
    background: #141824 !important;
    border-color: #1e2338 !important;
    color: #e8eaf0 !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 0.9rem !important;
}
div[data-testid="stChatInput"] textarea::placeholder { color: #374151 !important; }

/* hide default streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header { background: transparent !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []        # [{role, content}]
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "pdf_ready" not in st.session_state:
    st.session_state.pdf_ready = False

# New hybrid variables for Ollama/Gemini
if "ollama_choice" not in st.session_state:
    st.session_state.ollama_choice = None              # None, "yes", "no", "yes_not_running", "yes_no_models"
if "wants_ollama_instructions" not in st.session_state:
    st.session_state.wants_ollama_instructions = None  # None, True, False
if "selected_llm_mode" not in st.session_state:
    st.session_state.selected_llm_mode = "Gemini"      # "Gemini" or "Ollama"
if "selected_ollama_model" not in st.session_state:
    st.session_state.selected_ollama_model = None      # String name of active Ollama model
if "user_gemini_key" not in st.session_state:
    st.session_state.user_gemini_key = ""


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 PDF Chatbot")
    st.markdown("<div class='upload-label'>Upload document</div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="pdf_uploader",
        type=["pdf"],
        label_visibility="collapsed",
        help="Upload a PDF to start chatting with it.",
    )

    # ── Process PDF on new upload ──
    if uploaded_file is not None:
        new_file = uploaded_file.name != st.session_state.pdf_name

        if new_file:
            # Reset state for the new document
            st.session_state.messages = []
            st.session_state.faiss_index = None
            st.session_state.chunks = []
            st.session_state.pdf_ready = False
            st.session_state.pdf_name = uploaded_file.name
            
            # Keep AI brain choices unless they want to manually change them later
            st.session_state.pdf_ready = False

            with st.spinner("Reading & indexing PDF…"):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    raw_text = extract_text_from_pdf(tmp_path)
                    chunks = split_into_chunks(raw_text)
                    index = build_faiss_index(chunks)

                    st.session_state.chunks = chunks
                    st.session_state.faiss_index = index
                    st.session_state.pdf_ready = True

                    os.unlink(tmp_path)

                    st.success(f"Indexed {len(chunks)} chunks ✓")
                    time.sleep(0.8)
                    st.rerun()

                except Exception as e:
                    st.error(f"Failed to process PDF: {e}")

    # ── File info card ──
    if st.session_state.pdf_ready:
        n_chunks = len(st.session_state.chunks)
        st.markdown(f"""
        <div class="file-card">
            <div class="fname">📎 {st.session_state.pdf_name}</div>
            <div class="fmeta">{n_chunks} chunks · ready</div>
        </div>
        """, unsafe_allow_html=True)

    # ── AI Brain / Engine Selector in Sidebar ──
    if st.session_state.pdf_ready and st.session_state.ollama_choice is not None:
        st.markdown("---")
        st.markdown("<div class='upload-label'>AI Engine</div>", unsafe_allow_html=True)
        
        # Check active status of Ollama
        is_ollama_alive, ollama_models = check_ollama_available()
        
        # Radio control for selecting AI Brain
        mode_options = ["Google Gemini (Cloud)", "Ollama (Local/Offline)"]
        default_idx = 0 if st.session_state.selected_llm_mode == "Gemini" else 1
        
        mode_selection = st.radio(
            "Select AI Brain",
            mode_options,
            index=default_idx,
            label_visibility="collapsed"
        )
        
        chosen_mode = "Gemini" if "Gemini" in mode_selection else "Ollama"
        if chosen_mode != st.session_state.selected_llm_mode:
            st.session_state.selected_llm_mode = chosen_mode
            if chosen_mode == "Ollama":
                if is_ollama_alive and ollama_models:
                    st.session_state.selected_ollama_model = ollama_models[0]
                else:
                    st.session_state.selected_ollama_model = None
            st.rerun()
            
        # Model Dropdown if Ollama is selected
        if st.session_state.selected_llm_mode == "Ollama":
            if is_ollama_alive:
                if ollama_models:
                    if st.session_state.selected_ollama_model not in ollama_models:
                        st.session_state.selected_ollama_model = ollama_models[0]
                    
                    st.session_state.selected_ollama_model = st.selectbox(
                        "Local Model",
                        ollama_models,
                        index=ollama_models.index(st.session_state.selected_ollama_model)
                    )
                else:
                    st.markdown("<span style='color:#f59e0b;font-size:0.75rem;'>⚠️ No local models pulled yet. Run <code>ollama pull llama3</code> in CMD.</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span style='color:#ef4444;font-size:0.75rem;'>❌ Ollama is not running. Launch it to start local chat.</span>", unsafe_allow_html=True)
        elif st.session_state.selected_llm_mode == "Gemini":
            st.session_state.user_gemini_key = st.text_input(
                "Gemini API Key:",
                type="password",
                value=st.session_state.user_gemini_key,
                placeholder="Paste AIzaSy... here",
                help="Your key is processed securely in memory and is never logged or saved on our servers."
            )

        # Reset button to trigger Setup Wizard again
        if st.button("⚙️ Reset Engine Setup Wizard", use_container_width=True):
            st.session_state.ollama_choice = None
            st.session_state.wants_ollama_instructions = None
            st.session_state.messages = []
            st.rerun()

    # ── Clear chat ──
    if st.session_state.messages:
        st.markdown("---")
        if st.button("🗑 Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("---")
    st.markdown(
        f"<div style='font-size:0.72rem;color:#374151;line-height:1.7'>"
        f"Answers are grounded in the uploaded PDF.<br>"
        f"Active Brain: <b style='color:#4b5563'>{st.session_state.selected_llm_mode}</b>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ── Main area ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div class="icon">💬</div>
    <div>
        <h1>PDF Chatbot</h1>
        <p>Ask anything about your document</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Status badge
if st.session_state.pdf_ready:
    brain_tag = " (Local Ollama)" if st.session_state.selected_llm_mode == "Ollama" else " (Gemini)"
    st.markdown(
        f'<div class="status-badge ready">'
        f'<span class="status-dot"></span>'
        f'{st.session_state.pdf_name}{brain_tag}</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="status-badge waiting">'
        '<span class="status-dot"></span>'
        'No document loaded — upload a PDF to begin</div>',
        unsafe_allow_html=True,
    )

# Determine whether to render the main chat interface or setup wizard
show_chat_interface = True

if st.session_state.pdf_ready:
    
    # ── WIZARD STAGE 1: Check if Ollama is installed ──
    if st.session_state.ollama_choice is None:
        show_chat_interface = False
        
        st.markdown(
            """
            <div style="background-color: #141824; border: 1px solid #1e2338; border-radius: 16px; padding: 28px; margin-bottom: 24px; text-align: center;">
                <div style="font-size: 2.6rem; margin-bottom: 12px;">🧠</div>
                <h3 style="color: #e8eaf0; margin: 0 0 8px 0; font-weight: 600;">Choose Your AI Brain</h3>
                <p style="color: #9ca3af; font-size: 0.85rem; line-height: 1.6; margin: 0;">
                    Before you start chatting with your document, let's configure your AI model.<br>
                    You can use <b>Ollama</b> (local, offline, and free) or <b>Google Gemini</b> (cloud-based, high performance).
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown("<h5 style='text-align: center; margin-bottom: 20px;'>Is Ollama installed on your system?</h5>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🦙 Yes, Ollama is installed", use_container_width=True, type="primary"):
                is_alive, available_models = check_ollama_available()
                if is_alive:
                    if available_models:
                        st.session_state.ollama_choice = "yes"
                        st.session_state.selected_llm_mode = "Ollama"
                        st.session_state.selected_ollama_model = available_models[0]
                        st.success(f"Connected to Ollama successfully! Detected models: {', '.join(available_models)}")
                        time.sleep(1.0)
                        st.rerun()
                    else:
                        st.warning("⚠️ Connected to Ollama, but you don't have any models pulled yet! Please pull a model first.")
                        st.session_state.ollama_choice = "yes_no_models"
                        st.session_state.selected_llm_mode = "Gemini"
                        time.sleep(2.5)
                        st.rerun()
                else:
                    st.error("❌ Ollama doesn't seem to be running in the background. Look for the 🦙 icon in your system tray.")
                    st.session_state.ollama_choice = "yes_not_running"
                    st.session_state.selected_llm_mode = "Gemini"
                    time.sleep(3.0)
                    st.rerun()
                    
        with col2:
            if st.button("🌐 No, Ollama is not installed", use_container_width=True):
                st.session_state.ollama_choice = "no"
                st.rerun()

    # ── WIZARD STAGE 1A: Yes installed, but not running in tray ──
    elif st.session_state.ollama_choice == "yes_not_running":
        show_chat_interface = False
        st.markdown(
            """
            <div style="background-color: #2b1a1a; border: 1px solid #5a1e1e; border-radius: 16px; padding: 28px; margin-bottom: 24px; text-align: center;">
                <div style="font-size: 2.6rem; margin-bottom: 12px;">⚠️</div>
                <h3 style="color: #fca5a5; margin: 0 0 8px 0; font-weight: 600;">Ollama Service Not Active</h3>
                <p style="color: #fca5a5; font-size: 0.85rem; line-height: 1.6; margin: 0;">
                    We detected that Ollama is installed on your computer, but the **Ollama server is not active** right now.<br>
                    Please start Ollama from your desktop or make sure the little llama icon (🦙) is in your Windows System Tray.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Try Connecting Again", use_container_width=True, type="primary"):
                st.session_state.ollama_choice = None
                st.rerun()
        with col2:
            if st.button("☁️ Continue using Gemini", use_container_width=True):
                st.session_state.ollama_choice = "no"
                st.session_state.wants_ollama_instructions = False
                st.session_state.selected_llm_mode = "Gemini"
                st.rerun()

    # ── WIZARD STAGE 1B: Yes installed, running, but has no models ──
    elif st.session_state.ollama_choice == "yes_no_models":
        show_chat_interface = False
        st.markdown(
            """
            <div style="background-color: #2b2515; border: 1px solid #5a4b1e; border-radius: 16px; padding: 28px; margin-bottom: 24px; text-align: center;">
                <div style="font-size: 2.6rem; margin-bottom: 12px;">📥</div>
                <h3 style="color: #fde047; margin: 0 0 8px 0; font-weight: 600;">No Models Found in Ollama</h3>
                <p style="color: #fde047; font-size: 0.85rem; line-height: 1.6; margin: 0;">
                    Ollama is running, but you haven't downloaded any models yet!<br>
                    Open your <b>Command Prompt (CMD)</b> and run this command:
                </p>
                <pre style="background: #0d0f14; color: #a78bfa; padding: 10px 14px; border-radius: 8px; border: 1px solid #2d2550; margin: 12px 0 0 0; font-family: monospace; font-size: 0.85rem; text-align: center;">ollama pull llama3</pre>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Recheck for Pulled Models", use_container_width=True, type="primary"):
                st.session_state.ollama_choice = None
                st.rerun()
        with col2:
            if st.button("☁️ Continue using Gemini", use_container_width=True):
                st.session_state.ollama_choice = "no"
                st.session_state.wants_ollama_instructions = False
                st.session_state.selected_llm_mode = "Gemini"
                st.rerun()

    # ── WIZARD STAGE 2: Ollama NOT installed (advantages explanation) ──
    elif st.session_state.ollama_choice == "no" and st.session_state.wants_ollama_instructions is None:
        show_chat_interface = False
        
        st.markdown(
            """
            <div style="background-color: #141824; border: 1px solid #1e2338; border-radius: 16px; padding: 28px; margin-bottom: 24px;">
                <h3 style="color: #e8eaf0; margin-top: 0; display: flex; align-items: center; gap: 10px;">
                    ✨ Why You Should Install Ollama
                </h3>
                <p style="color: #9ca3af; font-size: 0.88rem; line-height: 1.6; margin-bottom: 20px;">
                    Ollama lets you run state-of-the-art AI models locally on your computer. Integrating it with this PDF Chatbot provides massive advantages over cloud-based APIs:
                </p>
                <div style="display: grid; gap: 16px; text-align: left;">
                    <div style="padding: 12px 16px; background: #0d0f14; border-radius: 8px; border-left: 4px solid #3b82f6;">
                        <b style="color: #f3f4f6;">🔒 100% Private & Secure</b><br>
                        <span style="color: #9ca3af; font-size: 0.82rem;">Your PDF documents and questions are processed locally inside your computer. No data ever leaves your machine or goes to the cloud.</span>
                    </div>
                    <div style="padding: 12px 16px; background: #0d0f14; border-radius: 8px; border-left: 4px solid #10b981;">
                        <b style="color: #f3f4f6;">💸 100% Free Forever</b><br>
                        <span style="color: #9ca3af; font-size: 0.82rem;">Say goodbye to Gemini subscription fees, usage quotas, API key expirations, or billing thresholds. Ask as many questions as your hard drive can handle!</span>
                    </div>
                    <div style="padding: 12px 16px; background: #0d0f14; border-radius: 8px; border-left: 4px solid #f59e0b;">
                        <b style="color: #f3f4f6;">🔌 100% Offline & Independent</b><br>
                        <span style="color: #9ca3af; font-size: 0.82rem;">Use your PDF chatbot on a plane, in a basement, or during internet outages. You don't need any network connection!</span>
                    </div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        st.markdown("<h5 style='text-align: center; margin-bottom: 20px;'>Would you like to install Ollama?</h5>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📦 Yes, show me how to install", use_container_width=True, type="primary"):
                st.session_state.wants_ollama_instructions = True
                st.rerun()
        with col2:
            if st.button("☁️ No, continue using Google Gemini", use_container_width=True):
                st.session_state.wants_ollama_instructions = False
                st.session_state.selected_llm_mode = "Gemini"
                st.rerun()

    # ── WIZARD STAGE 3: Step-by-Step installation instructions ──
    elif st.session_state.wants_ollama_instructions is True:
        show_chat_interface = False
        
        st.markdown(
            """
            <div style="background-color: #141824; border: 1px solid #1e2338; border-radius: 16px; padding: 28px; margin-bottom: 24px;">
                <h3 style="color: #e8eaf0; margin-top: 0; display: flex; align-items: center; gap: 10px;">
                    📦 Step-by-Step Ollama Setup
                </h3>
                <p style="color: #9ca3af; font-size: 0.9rem; line-height: 1.6; margin-bottom: 20px;">
                    Follow these quick and easy steps to set up local AI on your Windows machine:
                </p>
                <div style="display: flex; flex-direction: column; gap: 18px; text-align: left;">
                    <div>
                        <b style="color: #f3f4f6; font-size: 1.05rem;">Step 1: Download Ollama Installer</b><br>
                        <span style="color: #9ca3af; font-size: 0.88rem;">
                            Click and open <a href="https://ollama.com/download" target="_blank" style="color: #60a5fa; font-weight: 600; text-decoration: none;">ollama.com/download</a> in your browser. Download the Windows installer and double-click to install it.
                        </span>
                    </div>
                    <div>
                        <b style="color: #f3f4f6; font-size: 1.05rem;">Step 2: Start the Ollama Service</b><br>
                        <span style="color: #9ca3af; font-size: 0.88rem;">
                            Once the installer finishes, look at your taskbar's system tray (bottom-right next to the clock). If the small llama icon (🦙) is there, the engine is running!
                        </span>
                    </div>
                    <div>
                        <b style="color: #f3f4f6; font-size: 1.05rem;">Step 3: Download your First Model</b><br>
                        <span style="color: #9ca3af; font-size: 0.88rem;">
                            Now, open your <b>Command Prompt (CMD)</b> or <b>PowerShell</b> and run the following command to download the Llama 3 model weights:
                        </span>
                        <pre style="background: #0d0f14; color: #a78bfa; padding: 10px 14px; border-radius: 8px; border: 1px solid #1e2130; margin-top: 6px; font-family: monospace; font-size: 0.85rem;">ollama pull llama3</pre>
                        <span style="color: #6b7280; font-size: 0.78rem;">(This downloads the Llama 3 model (~4.7 GB). The download speed depends on your internet. Once complete, you are fully set!)</span>
                    </div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        st.markdown("<h5 style='text-align: center; margin-bottom: 20px;'>Check your local connection status below:</h5>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Connect local Ollama", use_container_width=True, type="primary"):
                is_alive, available_models = check_ollama_available()
                if is_alive and available_models:
                    st.session_state.ollama_choice = "yes"
                    st.session_state.selected_llm_mode = "Ollama"
                    st.session_state.selected_ollama_model = available_models[0]
                    st.session_state.wants_ollama_instructions = False
                    st.success("Successfully connected to local Ollama!")
                    time.sleep(1.0)
                    st.rerun()
                elif is_alive:
                    st.warning("⚠️ Connected to Ollama server, but no models found pulled. Did you run 'ollama pull llama3' in CMD?")
                else:
                    st.error("❌ Still unable to connect on port 11434. Ensure Ollama is running in your system tray (🦙).")
                    
        with col2:
            if st.button("☁️ Use Gemini in the meantime", use_container_width=True):
                st.session_state.wants_ollama_instructions = False
                st.session_state.ollama_choice = "no"
                st.session_state.selected_llm_mode = "Gemini"
                st.rerun()


    # If the wizard has finished, check if Gemini key is required
    if show_chat_interface and st.session_state.selected_llm_mode == "Gemini" and not st.session_state.user_gemini_key.strip():
        show_chat_interface = False
        
        st.markdown(
            """
            <div style="background-color: #141824; border: 1px solid #1e2338; border-radius: 16px; padding: 28px; margin-bottom: 24px;">
                <h3 style="color: #fbbf24; margin-top: 0; display: flex; align-items: center; gap: 10px;">
                    🔑 Gemini API Key Required
                </h3>
                <p style="color: #d1d5db; font-size: 0.88rem; line-height: 1.6; margin-bottom: 20px;">
                    You selected Google Gemini as your AI engine. To ensure this web app remains 100% free for everyone to host, users are required to provide their own personal Gemini API key.
                </p>
                <div style="display: flex; flex-direction: column; gap: 14px;">
                    <div>
                        <b style="color: #f3f4f6; font-size: 0.95rem;">How to get a free API Key:</b>
                        <ol style="color: #9ca3af; font-size: 0.85rem; padding-left: 20px; margin-top: 6px; line-height: 1.6;">
                            <li>Go to <a href="https://aistudio.google.com/app/apikey" target="_blank" style="color: #60a5fa; font-weight: 600; text-decoration: none;">Google AI Studio</a>.</li>
                            <li>Sign in with any standard Google account (Gmail).</li>
                            <li>Click the blue <b>Create API Key</b> button at the top-left.</li>
                            <li>Select <b>Create API key in new project</b>.</li>
                            <li>Copy the generated key (it starts with <code>AIzaSy...</code>).</li>
                        </ol>
                    </div>
                    <div style="padding: 12px; background: #0f1520; border-radius: 8px; border: 1px solid #1e2130;">
                        <span style="color: #9ca3af; font-size: 0.82rem; line-height: 1.5; display: block;">
                            🔒 <b>Privacy Note:</b> Your key is processed securely in temporary memory and is never logged, stored, or saved on our servers.
                        </span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown("<h6 style='text-align: center; color: #6b7280; margin-bottom: 20px;'>Enter your API key in the sidebar input box to activate the chatbot.</h6>", unsafe_allow_html=True)


# ── CHAT INTERFACE ──
if show_chat_interface:
    
    # ── Welcome screen (no messages yet) ──
    if not st.session_state.messages:
        if st.session_state.pdf_ready:
            st.markdown("""
            <div class="welcome-card">
                <div class="big-icon">🔍</div>
                <h3>Document ready — start asking</h3>
                <p>Type a question below and I'll find the answer from your PDF.</p>
                <div class="hint-row">
                    <span class="hint-chip">Summarize this document</span>
                    <span class="hint-chip">What are the key findings?</span>
                    <span class="hint-chip">List the main topics</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="welcome-card">
                <div class="big-icon">📂</div>
                <h3>Upload a PDF to get started</h3>
                <p>Use the sidebar to upload any PDF.<br>
                I'll index it and let you chat with the content.</p>
                <div class="hint-row">
                    <span class="hint-chip">Research papers</span>
                    <span class="hint-chip">Contracts</span>
                    <span class="hint-chip">Reports</span>
                    <span class="hint-chip">Manuals</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Render conversation history ──
    if st.session_state.messages:
        st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                st.markdown(f"""
                <div class="msg user">
                    <div class="avatar user">🧑</div>
                    <div class="bubble user">{content}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="msg bot">
                    <div class="avatar bot">🤖</div>
                    <div class="bubble bot">{content}</div>
                </div>
                """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<hr class="chat-divider">', unsafe_allow_html=True)


# ── Chat input & LLM Execution ──
if show_chat_interface:
    if st.session_state.pdf_ready:
        user_input = st.chat_input("Ask a question about your PDF…")
    else:
        user_input = st.chat_input("Upload a PDF first to enable chat…", disabled=True)

    if user_input and st.session_state.pdf_ready:
        # Save user message
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Retrieve + generate
        with st.spinner("Thinking…"):
            try:
                relevant_chunks = retrieve_similar_chunks(
                    query=user_input,
                    index=st.session_state.faiss_index,
                    chunks=st.session_state.chunks,
                    top_k=4,
                )
                
                # Retrieve from active engine
                if st.session_state.selected_llm_mode == "Ollama":
                    answer = get_ollama_response(
                        question=user_input,
                        context_chunks=relevant_chunks,
                        model_name=st.session_state.selected_ollama_model or "llama3",
                    )
                else:
                    answer = get_gemini_response(
                        question=user_input,
                        context_chunks=relevant_chunks,
                        api_key=st.session_state.user_gemini_key,
                    )
            except RuntimeError as e:
                err_str = str(e)
                if "OLLAMA_MEMORY_LIMIT" in err_str:
                    import re
                    match = re.search(
                        r"requires more system memory \((.*?)\) than is available \((.*?)\)", 
                        err_str
                    )
                    req_mem = match.group(1) if match else "4.1 GiB"
                    avail_mem = match.group(2) if match else "3.8 GiB"
                    
                    answer = f"""
<div style="text-align: left; margin: 5px 0;">
    <h4 style="color: #fbbf24; margin: 0 0 8px 0; font-weight: 600; font-size: 1.05rem;">
        ⚠️ Ollama Out of Memory (RAM)
    </h4>
    <p style="color: #d1d5db; font-size: 0.85rem; line-height: 1.6; margin: 0 0 12px 0;">
        Your computer currently has <b>{avail_mem}</b> of free system memory, but the selected model (<code>{st.session_state.selected_ollama_model}</code>) requires at least <b>{req_mem}</b> of RAM to run.
    </p>
    <p style="color: #9ca3af; font-size: 0.82rem; line-height: 1.5; margin: 0 0 10px 0;">
        Please install a lighter, high-performance model that fits comfortably in your RAM:
    </p>
    <ul style="color: #cbd5e1; font-size: 0.82rem; margin: 0 0 14px 0; padding-left: 20px; line-height: 1.5;">
        <li><b>Llama 3.2 1B</b> (Meta) - <i>Highly Recommended</i> (Requires ~1.3 GB RAM, very fast)</li>
        <li><b>Gemma 2 2B</b> (Google) - (Requires ~1.6 GB RAM, outstanding reasoning)</li>
    </ul>
    <div style="background: #0d0f14; border: 1px solid #2d2550; border-radius: 8px; padding: 10px; margin-bottom: 12px;">
        <span style="color: #6b7280; font-size: 0.72rem; display: block; margin-bottom: 2px;">Run this command in Command Prompt (CMD) to install:</span>
        <code style="color: #a78bfa; font-family: monospace; font-size: 0.82rem; font-weight: bold;">ollama pull llama3.2:1b</code>
    </div>
    <span style="color: #9ca3af; font-size: 0.8rem; display: block;">After downloading, select <b>llama3.2:1b</b> from the dropdown in the sidebar and try your question again!</span>
</div>
"""
                else:
                    answer = f"⚠️ Error: {e}"
            except ValueError as e:
                err_str = str(e)
                if "GEMINI_API_KEY environment variable is not set" in err_str:
                    answer = """
<div style="text-align: left; margin: 5px 0;">
    <h4 style="color: #fbbf24; margin: 0 0 8px 0; font-weight: 600; font-size: 1.05rem;">
        🔑 Gemini API Key Missing
    </h4>
    <p style="color: #d1d5db; font-size: 0.85rem; line-height: 1.6; margin: 0 0 12px 0;">
        You selected Google Gemini as your AI engine, but the <code>GEMINI_API_KEY</code> environment variable is not set on your computer.
    </p>
    
    <b style="color: #f3f4f6; font-size: 0.88rem; display: block; margin-bottom: 4px;">1. Get a Free Gemini API Key</b>
    <span style="color: #9ca3af; font-size: 0.82rem; display: block; margin-bottom: 12px; line-height: 1.5;">
        Go to <a href="https://aistudio.google.com/app/apikey" target="_blank" style="color: #60a5fa; font-weight: 600; text-decoration: none;">Google AI Studio</a>, log in with your Google account, and click <b>Create API Key</b>.
    </span>

    <b style="color: #f3f4f6; font-size: 0.88rem; display: block; margin-bottom: 4px;">2. Set the Key in Windows (Choose one)</b>
    <div style="display: grid; gap: 8px; margin-bottom: 14px;">
        <div style="background: #0d0f14; border: 1px solid #1e2130; border-radius: 8px; padding: 10px;">
            <span style="color: #10b981; font-weight: 600; font-size: 0.75rem; display: block; margin-bottom: 4px;">Option A: Permanent for all user accounts (Recommended)</span>
            <span style="color: #6b7280; font-size: 0.7rem; display: block; margin-bottom: 4px;">Run this command in PowerShell to set it permanently:</span>
            <code style="color: #a78bfa; font-family: monospace; font-size: 0.78rem; font-weight: bold; word-break: break-all;">[System.Environment]::SetEnvironmentVariable("GEMINI_API_KEY", "your_key_here", "Machine")</code>
            <span style="color: #6b7280; font-size: 0.7rem; display: block; margin-top: 4px;">⚠️ After running, close and restart your VS Code or terminal!</span>
        </div>
        <div style="background: #0d0f14; border: 1px solid #1e2130; border-radius: 8px; padding: 10px;">
            <span style="color: #3b82f6; font-weight: 600; font-size: 0.75rem; display: block; margin-bottom: 4px;">Option B: Temporary in your current terminal</span>
            <span style="color: #6b7280; font-size: 0.7rem; display: block; margin-bottom: 4px;">Run this command in your VS Code PowerShell terminal for immediate testing:</span>
            <code style="color: #a78bfa; font-family: monospace; font-size: 0.78rem; font-weight: bold; word-break: break-all;">$env:GEMINI_API_KEY="your_key_here"</code>
        </div>
    </div>
    
    <span style="color: #9ca3af; font-size: 0.8rem; display: block;">Once set, restart Streamlit and try your question again!</span>
</div>
"""
                else:
                    answer = f"⚠️ ValueError: {e}"
            except Exception as e:
                answer = f"⚠️ Something went wrong: {e}"

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
else:
    # Disable input while setup wizard is active or if key is missing
    if st.session_state.pdf_ready and st.session_state.selected_llm_mode == "Gemini" and not st.session_state.user_gemini_key.strip():
        st.chat_input("Enter your Gemini API key in the sidebar to enable chat…", disabled=True)
    else:
        st.chat_input("Configure your AI Brain above to enable chat…", disabled=True)
