# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
import queue
import threading
from collections.abc import Coroutine, Iterator
from concurrent.futures import Future

# Third Party Library
import streamlit as st

# Private Library
from relay.llm import (
    BaseLlm,
    DEFAULT_MODEL_TIERS,
    Effort,
    LlmMessage,
    LlmProviderFactory,
    LlmRequest,
    Role,
    SUPPORTED_PROVIDERS,
)

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

@st.cache_resource
def _event_loop() -> asyncio.AbstractEventLoop:
    """Return the one background event loop that runs every provider call.

    Streamlit reruns the script on each interaction, but a provider's connections belong to
    the loop that opened them, so the loop has to outlive the reruns.
    """
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop

def _submit(coroutine: Coroutine) -> Future:
    """Start a coroutine on the background loop."""
    return asyncio.run_coroutine_threadsafe(coroutine, _event_loop())

def _stream_response(llm: BaseLlm, request: LlmRequest) -> Iterator[str]:
    """Bridge async streaming to a sync generator for st.write_stream."""
    chunks: queue.Queue[str | None] = queue.Queue()

    async def _produce() -> None:
        async for chunk in await llm.generate(request, stream=True):
            chunks.put(chunk)

    future = _submit(_produce())
    # Runs on success and on failure, so the loop below always ends.
    future.add_done_callback(lambda _: chunks.put(None))
    try:
        while (chunk := chunks.get()) is not None:
            yield chunk
        future.result()  # Raises if the stream failed
    finally:
        future.cancel()

async def _list_models(provider: str, api_key: str) -> list[str]:
    async with LlmProviderFactory.create(provider, api_key) as llm:
        return await llm.list_models()

def _init_state() -> None:
    defaults = {
        "history":         [],
        "llm":             None,
        "listed_models":   [],
        "listed_provider": None,   # The provider that listed_models came from
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

def _handle_load_models(provider: str, api_key: str) -> None:
    if not api_key:
        st.error("Enter an API key first.")
        return

    with st.spinner("Loading models..."):
        try:
            st.session_state.listed_models   = _submit(_list_models(provider, api_key)).result()
            st.session_state.listed_provider = provider
        except Exception as e:
            st.error(f"Failed to load models: {e}")

def _handle_connect(provider: str, api_key: str, model_name: str) -> None:
    if not api_key:
        st.error("API key is required.")
        return

    try:
        st.session_state.llm = LlmProviderFactory.create(provider, api_key, model_name)
    except Exception as e:
        st.error(f"Failed to connect: {e}")

def _sidebar() -> None:
    with st.sidebar:
        st.markdown("""
        ```
        ██████╗ ███████╗██╗      █████╗ ██╗   ██╗
        ██╔══██╗██╔════╝██║     ██╔══██╗╚██╗ ██╔╝
        ██████╔╝█████╗  ██║     ███████║ ╚████╔╝
        ██╔══██╗██╔══╝  ██║     ██╔══██║  ╚██╔╝
        ██║  ██║███████╗███████╗██║  ██║   ██║
        ╚═╝  ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝   ╚═╝
        ```
        """)
        st.caption("A minimal, typed Python unified interface for native LLM SDKs.")
        st.divider()

        st.subheader("Configuration")

        provider = st.selectbox("Provider", SUPPORTED_PROVIDERS, key="model_provider")
        api_key = st.text_input("API Key", type="password", placeholder=f"{provider} API key", key="api_key").strip()

        if st.button("Load all models"):
            _handle_load_models(provider, api_key)

        # The default models need no lookup; loading adds everything else the provider offers.
        tiers = {name: tier for tier, name in DEFAULT_MODEL_TIERS[provider].items()}
        listed = st.session_state.listed_models if st.session_state.listed_provider == provider else []
        model_name = st.selectbox(
            "Model",
            [*tiers, *(name for name in listed if name not in tiers)],
            format_func=lambda name: f"{name} ({tiers[name]})" if name in tiers else name,
            key="model_name",
        )
        st.selectbox(
            "Effort",
            [None, *Effort],
            format_func=lambda effort: effort or "model default",
            key="effort",
        )

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            connect = st.button("Connect", type="primary")
        with col2:
            if st.button("Clear"):
                st.session_state.history = []
                st.rerun()

        if connect:
            _handle_connect(provider, api_key, model_name)
        if st.session_state.llm:
            st.success(f"Connected: **{st.session_state.llm.model_name}**")

def main() -> None:
    st.set_page_config(page_title="Relay", page_icon="🔁", layout="wide")
    st.markdown("<style>[data-testid='stSidebar']{min-width:475px}</style>", unsafe_allow_html=True)
    _init_state()
    _sidebar()

    st.title("🔁 Relay Chat")
    st.caption("Configure your model in the sidebar, then start chatting.")
    st.divider()

    if not st.session_state.llm:
        st.info("Connect a model using the sidebar to get started.")
        return

    # Render chat history
    for msg in st.session_state.history:
        role = "user" if msg.role == Role.user else "assistant"
        with st.chat_message(role):
            st.markdown(msg.content)

    # Input
    if prompt := st.chat_input("Message..."):
        with st.chat_message("user"):
            st.markdown(prompt)

        st.session_state.history.append(LlmMessage(role=Role.user, content=prompt))
        request = LlmRequest(messages=st.session_state.history, effort=st.session_state.effort)

        with st.chat_message("assistant"):
            try:
                response = st.write_stream(_stream_response(st.session_state.llm, request))
            except Exception as e:
                st.session_state.history.pop()
                st.error(f"Error: {e}")
                return

        st.session_state.history.append(LlmMessage(role=Role.assistant, content=response))

if __name__ == "__main__":
    main()
