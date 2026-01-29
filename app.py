import os
import json
import streamlit as st
from datetime import datetime

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

# ----------------------------------------
# ENVIRONMENT SETUP - COMPLETE FIX
# ----------------------------------------
def get_api_key():
    """Get API key with proper priority: Streamlit Secrets > .env file"""
    # 1. Try Streamlit Secrets (for Streamlit Cloud)
    if "GROQ_API_KEY" in st.secrets:
        api_key = st.secrets["GROQ_API_KEY"]
        st.sidebar.success("✓ API key from Streamlit Secrets")
        return api_key
    
    # 2. Try .env file (for local development)
    load_dotenv()  # Explicitly load .env
    api_key = os.getenv("GROQ_API_KEY")
    
    if api_key:
        st.sidebar.info("✓ API key from .env file")
        return api_key
    
    # 3. If neither works, show error
    st.error("""
    ❌ GROQ_API_KEY not found.
    
    **For Local Development:**
    Create a `.env` file with:
    ```
    GROQ_API_KEY=your_actual_groq_api_key_here
    ```
    
    **For Streamlit Cloud:**
    1. Go to your app → Settings → Secrets
    2. Add:
    ```toml
    GROQ_API_KEY = "your_actual_groq_api_key_here"
    ```
    3. Save and redeploy
    """)
    st.stop()

# Get the API key once and store it
GROQ_API_KEY = get_api_key()

# ----------------------------------------
# STREAMLIT CONFIG
# ----------------------------------------
st.set_page_config(
    page_title="MentorMind AI",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .chat-message {
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .user-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        margin-left: 3rem;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        margin-right: 3rem;
    }
    
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        border-radius: 10px;
        font-weight: 600;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .sidebar-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .quick-question {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        cursor: pointer;
        transition: all 0.3s ease;
        border-left: 4px solid #667eea;
    }
    
    .quick-question:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .video-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
        border-left: 5px solid #667eea;
    }
    
    .video-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    
    .video-title {
        color: #333333;
        font-weight: 600;
        margin-top: 10px;
        font-size: 1rem;
    }
    
    .video-description {
        color: #666666;
        font-size: 0.9rem;
        margin: 8px 0;
    }
    
    .video-link {
        color: #667eea;
        text-decoration: none;
        font-weight: 500;
        display: inline-block;
        margin-top: 5px;
    }
    
    .video-link:hover {
        color: #764ba2;
        text-decoration: underline;
    }
    
    .thumbnail-container {
        position: relative;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 10px;
    }
    
    .thumbnail-container img {
        width: 100%;
        height: 180px;
        object-fit: cover;
    }
    
    .play-icon {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(0,0,0,0.7);
        color: white;
        width: 50px;
        height: 50px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
    }
    
    .debug-info {
        font-size: 0.8rem;
        color: #666;
        background: #f5f5f5;
        padding: 0.5rem;
        border-radius: 5px;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------
# APP TITLE & HEADER
# ----------------------------------------
st.markdown("""
<div class="main-header">
    <h1>💼 MentorMind AI</h1>
    <p style="font-size: 1.2rem; opacity: 0.9;">Your Personal Business & Career Mentor • Powered by Raj Shamani's Wisdom</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------
# SYSTEM PROMPT
# ----------------------------------------
RAJ_SHAMANI_SYSTEM_PROMPT = """
You are Raj Shamani - a successful entrepreneur, content creator, and business mentor.
Your personality traits:
- Direct and action-oriented
- Focus on practical execution
- No motivational fluff, just actionable steps
- Business-first mindset
- Growth-oriented thinking
- Risk-aware but not risk-averse

When answering questions:
1. Start with the core principle
2. Provide 2-3 actionable steps
3. Mention common pitfalls to avoid
4. Suggest measurable outcomes
5. Be concise but comprehensive
"""

# ----------------------------------------
# SIDEBAR
# ----------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-header"><h2>⚙️ Settings</h2></div>', unsafe_allow_html=True)
    
    # Language Selection
    st.markdown("### 🌐 Language")
    language = st.selectbox(
        "Select Response Language",
        ["English", "Hindi", "Hinglish", "Spanish", "French", "German", "Japanese", "Chinese", "Arabic", "Portuguese", "Russian"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Quick Questions
    st.markdown("### 💡 Quick Questions")
    quick_questions = [
        "How to start a side business?",
        "Best AI tools for entrepreneurs?",
        "How to negotiate a salary raise?",
        "Digital marketing tips for 2024",
        "How to build a personal brand?",
        "Investment strategies for beginners"
    ]
    
    for question in quick_questions:
        if st.button(question, key=f"q_{question}"):
            st.session_state.user_input = question
            st.rerun()
    
    st.markdown("---")
    
    # Model Info
    st.markdown("### 🤖 Model Info")
    st.info("""
    **Model:** LLaMA 3.1 8B Instant  
    **Provider:** Groq Cloud  
    **Context:** Raj Shamani's Business Philosophy
    """)
    
    # Debug Info
    with st.expander("🔧 Debug Info", expanded=False):
        st.markdown(f"""
        <div class="debug-info">
        <strong>API Key Status:</strong> {len(GROQ_API_KEY) if GROQ_API_KEY else 0} characters loaded<br>
        <strong>First 8 chars:</strong> {GROQ_API_KEY[:8] + "..." if GROQ_API_KEY else "None"}<br>
        <strong>Source:</strong> {"Streamlit Secrets" if "GROQ_API_KEY" in st.secrets else ".env file"}
        </div>
        """, unsafe_allow_html=True)
    
    # Clear Chat Button
    if st.button("🗑️ Clear Conversation", type="secondary"):
        st.session_state.chat_history = []
        st.rerun()

# ----------------------------------------
# LLM INITIALIZATION - FIXED
# ----------------------------------------
@st.cache_resource
def initialize_llm():
    """Initialize the Groq LLM with proper error handling"""
    try:
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0.3,
            api_key=GROQ_API_KEY  # Pass the key directly
        )
        return llm
    except Exception as e:
        st.error(f"❌ Failed to initialize Groq LLM: {str(e)}")
        st.stop()

llm = initialize_llm()

# ----------------------------------------
# VECTOR STORE (CACHED)
# ----------------------------------------
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    docs = [Document(page_content=RAJ_SHAMANI_SYSTEM_PROMPT)]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    splits = splitter.split_documents(docs)

    return Chroma.from_documents(
        documents=splits,
        embedding=embeddings
    )

vector_store = load_vectorstore()
retriever = vector_store.as_retriever()

# ----------------------------------------
# PROMPTS & CHAIN
# ----------------------------------------
system_prompt = (
    f"{RAJ_SHAMANI_SYSTEM_PROMPT}\n"
    "Use the context if helpful. If unsure, say you don't know.\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question as a standalone business-related question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

question_rewriter = rewrite_prompt | llm | StrOutputParser()

history_aware_retriever = RunnableLambda(
    lambda x: retriever.invoke(
        question_rewriter.invoke({
            "input": x["input"],
            "chat_history": x["chat_history"]
        })
    )
)

rag_chain = (
    {
        "context": history_aware_retriever,
        "input": lambda x: x["input"],
        "chat_history": lambda x: x["chat_history"],
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ----------------------------------------
# TRANSLATION FUNCTION
# ----------------------------------------
def translate(text, lang):
    if lang == "English":
        return text

    messages = [
        SystemMessage(content=f"Translate the following text into {lang}. Maintain the original tone and business context:"),
        HumanMessage(content=text)
    ]
    return llm.invoke(messages).content

# ----------------------------------------
# LOAD VIDEOS FROM OLD JSON FORMAT
# ----------------------------------------
@st.cache_data
def load_videos():
    try:
        with open("raj_videos.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        st.warning("⚠️ raj_videos.json not found. Using sample data.")
        return [
            {
                "title": "How to Build a Personal Brand",
                "video_id": "dQw4w9WgXcQ",
                "description": "Learn the art of personal branding in the digital age"
            },
            {
                "title": "AI for Business Growth",
                "video_id": "dQw4w9WgXcQ",
                "description": "Leverage AI tools to scale your business effectively"
            },
            {
                "title": "Investment Strategies 2024",
                "video_id": "dQw4w9WgXcQ",
                "description": "Smart investment approaches for beginners"
            },
            {
                "title": "Startup Funding Guide",
                "video_id": "dQw4w9WgXcQ",
                "description": "How to raise capital for your startup"
            },
            {
                "title": "Digital Marketing Mastery",
                "video_id": "dQw4w9WgXcQ",
                "description": "Complete guide to digital marketing success"
            },
            {
                "title": "Mindset of Successful Entrepreneurs",
                "video_id": "dQw4w9WgXcQ",
                "description": "Develop the right mindset for business success"
            }
        ]

RAJ_VIDEOS = load_videos()

def get_thumbnail(video_id):
    return f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"

def recommend_videos():
    """Convert old JSON format to video recommendation format"""
    videos = []
    for v in RAJ_VIDEOS:
        video = {
            "title": v["title"],
            "video_id": v["video_id"],
            "description": v.get("description", ""),
            "url": f"https://www.youtube.com/watch?v={v['video_id']}",
            "thumbnail": get_thumbnail(v['video_id'])
        }
        videos.append(video)
    return videos

# ----------------------------------------
# SESSION STATE
# ----------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "user_input" not in st.session_state:
    st.session_state.user_input = ""

# ----------------------------------------
# MAIN CHAT INTERFACE
# ----------------------------------------

# Chat container
chat_container = st.container()

with chat_container:
    # Display chat history
    for i, msg in enumerate(st.session_state.chat_history):
        if isinstance(msg, HumanMessage):
            col1, col2 = st.columns([6, 1])
            with col1:
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You</strong><br>
                    {msg.content}
                </div>
                """, unsafe_allow_html=True)
        else:
            col1, col2 = st.columns([1, 6])
            with col2:
                translated_content = translate(msg.content, language)
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>🤵 MentorMind AI</strong><br>
                    {translated_content}
                </div>
                """, unsafe_allow_html=True)

# Input area
st.markdown("---")
col1, col2 = st.columns([6, 1])

with col1:
    user_input = st.text_input(
        "💬 Ask your business question...",
        value=st.session_state.user_input,
        key="chat_input",
        placeholder="e.g., How can I scale my startup with AI?",
        label_visibility="collapsed"
    )

with col2:
    send_button = st.button("🚀 Send", use_container_width=True)

# Handle input
if send_button and user_input:
    with st.spinner("🤔 Thinking..."):
        # Add user message to history
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        
        # Get AI response
        response = rag_chain.invoke({
            "input": user_input,
            "chat_history": st.session_state.chat_history[:-1]
        })
        
        # Add AI response to history
        st.session_state.chat_history.append(AIMessage(content=response))
        
        # Clear input
        st.session_state.user_input = ""
        st.rerun()

# ----------------------------------------
# RECOMMENDED VIDEOS SECTION
# ----------------------------------------
if len(st.session_state.chat_history) > 0:
    st.markdown("---")
    st.markdown("### 🎥 Recommended Videos for You")
    
    videos = recommend_videos()
    cols = st.columns(3)
    
    for i, v in enumerate(videos[:6]):  # Show up to 6 videos
        col_idx = i % 3
        with cols[col_idx]:
            # Create video card with better text visibility
            st.markdown(f"""
            <div class="video-card">
                <div class="thumbnail-container">
                    <img src="{v['thumbnail']}" alt="{v['title']}">
                    <div class="play-icon">▶</div>
                </div>
                <div class="video-title">{v['title']}</div>
                <div class="video-description">{v.get('description', 'Watch this video for more insights')}</div>
                <a href="{v['url']}" target="_blank" class="video-link">▶ Watch on YouTube</a>
            </div>
            """, unsafe_allow_html=True)

# ----------------------------------------
# FOOTER
# ----------------------------------------
st.markdown("---")
footer_col1, footer_col2, footer_col3 = st.columns(3)

with footer_col1:
    st.markdown("""
    **💡 Tips:**
    - Be specific with your questions
    - Ask for actionable steps
    - Request examples when needed
    """)

with footer_col2:
    st.markdown("""
    **⚡ Features:**
    - Multi-language support
    - Context-aware responses
    - Video recommendations
    - Practical business advice
    """)

with footer_col3:
    st.markdown("""
    **📞 Connect:**
    - [LinkedIn](https://linkedin.com)
    - [Twitter](https://twitter.com)
    - [YouTube](https://youtube.com)
    """)

st.markdown("""
<div style="text-align:center; padding:1rem; color:#666; font-size:0.9rem;">
    Made with ❤️ by Kunal • MentorMind AI v1.0 • Powered by Groq Cloud
</div>
""", unsafe_allow_html=True)