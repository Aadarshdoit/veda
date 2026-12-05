from typing import Sequence

from veda.conversation import (
    MAX_CONVERSATION_HISTORY_TURNS,
    ConversationService,
)
from veda.llm import LLMMessage, LLMResponse


class _FakeProvider:
    provider_name = "fake"
    model_id = "fake-model"

    def __init__(self) -> None:
        self.calls: list[list[LLMMessage]] = []
        self.response_content = "A helpful answer."

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_format=None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(
            content=self.response_content,
            model=self.model_id,
            provider=self.provider_name,
        )


def test_conversation_has_no_history_on_first_turn_and_bounds_saved_turns() -> None:
    provider = _FakeProvider()
    service = ConversationService(provider)

    service.respond("session", "first question")
    assert [message.role for message in provider.calls[0]] == ["system", "user"]

    for turn in range(1, MAX_CONVERSATION_HISTORY_TURNS + 2):
        service.respond("session", f"question {turn}")

    latest_call = provider.calls[-1]
    assert len(latest_call) == 2 + MAX_CONVERSATION_HISTORY_TURNS * 2
    assert latest_call[-1].content == f"question {MAX_CONVERSATION_HISTORY_TURNS + 1}"
    assert "first question" not in [message.content for message in latest_call]
    assert service.respond("other-session", "isolated question") == "A helpful answer."
    assert [message.role for message in provider.calls[-1]] == ["system", "user"]


def test_conversation_sanitizes_messages_and_provider_responses() -> None:
    provider = _FakeProvider()
    service = ConversationService(provider)
    secret = "gsk_sensitive_token_0123456789"
    provider.response_content = f"API_KEY={secret}"

    answer = service.respond("session", f"Please inspect {secret}")

    assert secret not in answer
    assert secret not in provider.calls[0][-1].content
