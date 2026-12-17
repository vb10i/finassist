
import asyncio
import streamlit as st

from rag.pipeline import load_rag, generate_answer, LANGUAGES
from voice.stt import load_whisper, transcribe_audio
from voice.tts import generate_speech
from voice.listener import ContinuousListener


# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="FinAssist",
    page_icon="💰",
    layout="centered"
)


# ---------------- SESSION STATE ----------------

if "started" not in st.session_state:
    st.session_state.started = False

if "language" not in st.session_state:
    st.session_state.language = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "listening" not in st.session_state:
    st.session_state.listening = False


# ---------------- CACHED RESOURCES ----------------

@st.cache_resource
def get_whisper():
    return load_whisper()


@st.cache_resource
def get_rag():
    return load_rag()


@st.cache_resource
def get_listener():
    return ContinuousListener()


# ---------------- CONVERSATION ----------------

def get_conversation_history():
    previous_messages = st.session_state.messages[:-1][-6:]

    return "\n".join(
        f"{'User' if msg['role'] == 'user' else 'FinAssist'}: "
        f"{msg['content']}"
        for msg in previous_messages
    )


def process_question(question):
    if not question or not question.strip():
        return

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:
        with st.spinner("FinAssist is thinking..."):
            retriever, llm_with_tools = get_rag()

            history = get_conversation_history()

            answer = generate_answer(
                question=question,
                language=st.session_state.language,
                history=history,
                retriever=retriever,
                llm_with_tools=llm_with_tools
            )

        with st.spinner("Preparing voice response..."):
            audio = asyncio.run(
                generate_speech(
                    answer,
                    st.session_state.language
                )
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "audio": audio
        })

    except Exception as e:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Something went wrong: {e}"
        })


# ---------------- LANGUAGE SELECTION ----------------

if not st.session_state.started:

    st.title("💰 FinAssist")
    st.subheader("Welcome! / स्वागत है!")

    st.write("Choose your preferred language to begin.")

    selected_language = st.radio(
        "Select language / भाषा चुनें",
        ["English", "Hindi"],
        horizontal=True
    )

    if st.button(
        "Start conversation / बातचीत शुरू करें",
        type="primary",
        use_container_width=True
    ):
        st.session_state.language = selected_language
        st.session_state.started = True
        st.rerun()

    st.stop()


language = st.session_state.language


# ---------------- MAIN INTERFACE ----------------

st.title("💰 FinAssist")

if language == "Hindi":
    st.caption("आपका AI वित्तीय सहायक")
else:
    st.caption("Your AI-powered financial services assistant")


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("FinAssist")
    st.write(f"Language: **{language}**")

    st.divider()

    st.write("**Capabilities**")
    st.write("✓ Document-based answers")
    st.write("✓ Hindi and English")
    st.write("✓ Continuous voice listening")
    st.write("✓ Automatic speech detection")
    st.write("✓ Spoken responses")
    st.write("✓ Conversation memory")

    st.divider()

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Change language"):
        get_listener().stop()
        st.session_state.listening = False
        st.session_state.messages = []
        st.session_state.started = False
        st.session_state.language = None
        st.rerun()


# ---------------- VOICE CONTROLS ----------------

st.divider()

st.subheader("🎙️ Continuous Voice Assistant")

listener = get_listener()

col1, col2 = st.columns(2)

with col1:
    if st.button(
        "Start listening",
        type="primary",
        disabled=st.session_state.listening,
        use_container_width=True
    ):
        listener.start()
        st.session_state.listening = True
        st.rerun()

with col2:
    if st.button(
        "Stop listening",
        disabled=not st.session_state.listening,
        use_container_width=True
    ):
        listener.stop()
        st.session_state.listening = False
        st.rerun()


if st.session_state.listening:
    st.success("Listening... Speak whenever you're ready.")
    st.caption(
        "FinAssist automatically detects when you finish speaking."
    )
else:
    st.info("Press Start listening to begin.")


# ---------------- CHAT DISPLAY ----------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and message.get("audio"):
            st.audio(
                message["audio"],
                format="audio/mp3"
            )


# ---------------- TEXT INPUT ----------------

if language == "Hindi":
    placeholder = "अपना सवाल पूछें..."
else:
    placeholder = "Ask FinAssist anything..."


question = st.chat_input(placeholder)

if question:
    process_question(question)
    st.rerun()


# ---------------- CONTINUOUS LISTENING PROCESSOR ----------------

@st.fragment(run_every="100ms")
def listen_for_speech():

    if not st.session_state.listening:
        return

    listener = get_listener()

    audio_bytes = listener.get_utterance()

    if audio_bytes is None:
        return

    try:
        with st.spinner("Understanding your speech..."):

            whisper = get_whisper()

            question = transcribe_audio(
                audio_bytes,
                LANGUAGES[language]["code"],
                whisper
            )

        if question.strip():
            st.write(f"**You said:** {question}")

            process_question(question)

            st.rerun()

    except Exception as e:
        st.error(f"Voice processing failed: {e}")


listen_for_speech()
