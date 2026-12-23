# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from pathlib import Path

# Third Party Library
import pytest

# Private Library
from relay.llm import Effort, LlmProviderFactory
from relay.llm.base import BaseLlm

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[2] / "examples" / "streamlit_app.py"


class FakeLlm(BaseLlm):
    """Offline provider that streams a fixed reply, or fails part-way through it."""

    error: Exception | None = None
    requests: list = []

    def __init__(self, api_key, model_name=None):
        super().__init__("openai", api_key, model_name)

    def _create_client(self, api_key): return None
    async def _close_client(self): ...
    def _payload(self, request): return {}
    async def _call(self, request): ...
    def _to_response(self, raw, request): ...
    def _convert_messages(self, messages): return []
    async def _list_models(self): return ["listed-model"]

    async def _raw_stream(self, request):
        self.requests.append(request)
        yield "Hello "
        if self.error:
            raise self.error
        yield "there"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setitem(LlmProviderFactory._PROVIDER_REGISTRY, "openai", FakeLlm)
    monkeypatch.setattr(FakeLlm, "requests", [])
    app = AppTest.from_file(str(APP), default_timeout=20)
    app.session_state["llm"] = FakeLlm("fake-key", "fake-model")
    return app.run()


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def test_reply_is_streamed_and_kept(app):
    app.chat_input[0].set_value("Hi").run()
    assert not app.exception and not app.error
    assert [message.content for message in app.session_state["history"]] == ["Hi", "Hello there"]


def test_failed_stream_shows_the_error(app, monkeypatch):
    # The error used to be lost in the background thread, which left the page waiting forever.
    monkeypatch.setattr(FakeLlm, "error", RuntimeError("model is down"))
    app.chat_input[0].set_value("Hi").run()
    assert "model is down" in app.error[0].value
    assert app.session_state["history"] == []


def test_connects_to_a_listed_model_with_the_chosen_effort(app):
    app.selectbox(key="model_provider").select("openai").run()
    app.text_input(key="api_key").input("fake-key").run()
    _button(app, "Load all models").click().run()
    app.selectbox(key="model_name").select("listed-model").run()
    app.selectbox(key="effort").select(Effort.high).run()
    _button(app, "Connect").click().run()
    app.chat_input[0].set_value("Hi").run()
    assert not app.exception and not app.error
    assert app.session_state["llm"].model_name == "listed-model"
    assert FakeLlm.requests[-1].effort == Effort.high
