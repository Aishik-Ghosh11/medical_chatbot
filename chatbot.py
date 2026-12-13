import asyncio
import os
import sys

import streamlit as st
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.llms import CTransformers
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from src.helper import download_hugging_face_embeddings
from src.prompt import PROMPT_TEMPLATE

# Fix for Windows asyncio loop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

VECTOR_STORE_PATH = "vectorstore/medical_faiss"
MODEL_PATH = "model/llama-2-7b-chat.ggmlv3.q4_0.bin"
AVATARS = {"user": ":material/person:", "assistant": ":material/smart_toy:"}
SAMPLE_QUESTIONS = [
    "Symptoms of pneumonia?",
    "Antibiotics for a UTI?",
    "Metformin side effects?",
]

st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1000px;}
      #MainMenu, footer {visibility: hidden;}
      header[data-testid="stHeader"] {background: transparent;}
      [data-testid="stAppDeployButton"] {display: none;}

      .hero {
        display: flex; align-items: center; gap: 18px;
        padding: 24px 28px; margin-bottom: 24px;
        border-radius: 22px;
        border: 1px solid #bae6fd;
        background: linear-gradient(120deg, #e0f2fe 0%, #ccfbf1 55%, #dcfce7 100%);
      }
      .hero-icon {
        width: 60px; height: 60px; border-radius: 18px; flex: none;
        display: grid; place-items: center; color: #ffffff;
        background: linear-gradient(135deg, #0ea5e9, #0d9488);
        box-shadow: 0 10px 24px rgba(13, 148, 136, 0.28);
      }
      .hero-title {font-size: 1.95rem; font-weight: 750; color: #0f172a; margin: 0; letter-spacing: -0.6px;}
      .hero-sub {margin: 4px 0 0; color: #334155; font-size: 0.95rem; line-height: 1.45;}

      div[data-testid="stChatMessage"] {
        border-radius: 16px; padding: 14px 18px; margin-bottom: 12px;
        border: 1px solid #e2e8f0; background: #ffffff;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
      }
      div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #eff6ff; border-color: #bfdbfe;
      }
      div[data-testid="stChatInput"] {
        border-radius: 14px; border: 1px solid #e2e8f0;
        box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
      }
      section[data-testid="stSidebar"] {border-right: 1px solid #e2e8f0;}
      .sidebar-brand {display: flex; align-items: center; gap: 10px; margin-bottom: 6px;}
      .sidebar-brand span {
        width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
        color: #ffffff; background: linear-gradient(135deg, #0ea5e9, #0d9488);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-icon">
        <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="2.2" stroke-linecap="round">
          <path d="M12 5v14M5 12h14"/>
        </svg>
      </div>
      <div>
        <h1 class="hero-title">MediChat</h1>
        <p class="hero-sub">
          Ask about symptoms, medicines and treatments. Every answer is grounded in the
          indexed medical documents.
        </p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_vectorstore():
    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError(
            f"Vector store not found at {VECTOR_STORE_PATH}. Run 'python store_index.py' first."
        )
    embeddings = download_hugging_face_embeddings()
    return FAISS.load_local(
        VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True
    )


@st.cache_resource
def load_chain():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python download_model.py' first."
        )
    llm = CTransformers(
        model=MODEL_PATH,
        model_type="llama",
        config={"max_new_tokens": 512, "temperature": 0.5, "context_length": 2048},
    )
    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "input"])
    retriever = load_vectorstore().as_retriever(search_kwargs={"k": 3})
    return create_retrieval_chain(
        retriever, create_stuff_documents_chain(llm, prompt)
    )


with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <span>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 stroke-width="2.2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
          </span>
          <strong>MediChat</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Answers come only from the indexed PDF documents.")

    st.divider()
    if st.button("New chat"):
        st.session_state.messages = []
        st.rerun()
    if st.button("Reload resources"):
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.markdown("**Resources**")
    st.write(f"Vector store: `{VECTOR_STORE_PATH}`")
    st.write(f"Model: `{MODEL_PATH}`")
    if os.path.exists(VECTOR_STORE_PATH):
        st.success("Vector store found")
    else:
        st.error("Vector store missing")
    if os.path.exists(MODEL_PATH):
        st.success("Model file found")
    else:
        st.error("Model file missing")

    st.divider()
    st.caption(
        "This assistant is not a substitute for professional medical advice, "
        "diagnosis or treatment."
    )

# --- CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"Sources used ({len(message['sources'])})"):
                for source in message["sources"]:
                    page = source.get("page")
                    label = f"{source.get('source', 'unknown')}"
                    if page is not None:
                        label += f" · page {page + 1}"
                    st.markdown(f"**{label}**")
                    if source.get("excerpt"):
                        st.caption(source["excerpt"])

# --- LOAD RESOURCES ---
try:
    with st.spinner("Loading models..."):
        chain = load_chain()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Failed to load resources: {exc}")
    st.stop()

st.markdown("**Try asking:**")
columns = st.columns(len(SAMPLE_QUESTIONS))
for column, question in zip(columns, SAMPLE_QUESTIONS):
    if column.button(question, key=f"sample-{question}"):
        st.session_state.pending_prompt = question

pending_prompt = st.session_state.pop("pending_prompt", None)
prompt = st.chat_input("Ask a medical question...") or pending_prompt

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Thinking..."):
            try:
                response = chain.invoke({"input": prompt})
                answer = (response.get("answer") or "").strip()
                sources = [
                    {
                        "source": doc.metadata.get("source", "unknown"),
                        "page": doc.metadata.get("page"),
                        "excerpt": doc.page_content.strip()[:300],
                    }
                    for doc in (response.get("context") or [])[:3]
                ]

                st.markdown(answer)
                if sources:
                    with st.expander(f"Sources used ({len(sources)})"):
                        for source in sources:
                            page = source.get("page")
                            label = source["source"]
                            if page is not None:
                                label += f" · page {page + 1}"
                            st.markdown(f"**{label}**")
                            if source["excerpt"]:
                                st.caption(source["excerpt"])

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                st.error(f"An error occurred: {exc}")
