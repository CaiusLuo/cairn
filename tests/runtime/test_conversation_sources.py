"""Citation cards keep attaching to the reply that produced them."""

from cairn.conversation.models import ConversationSource, Run, RunStatus
from cairn.conversation.service import ConversationService


def _run(**metadata: object) -> Run:
    return Run(
        conversation_id="conversation-1",
        workspace_id="workspace-1",
        status=RunStatus.COMPLETED,
        source=ConversationSource.WEB,
        prompt="question",
        result="answer",
        metadata=dict(metadata),
    )


def test_run_fact_messages_carry_both_source_cards() -> None:
    run = _run(
        knowledge_sources=[{"document_id": "doc-1", "chunk_id": 2}],
        web_sources=[{"url": "https://example.com/a", "title": "A"}],
    )
    messages = ConversationService._run_fact_messages((run,), True, True)
    reply = messages[-1]
    assert reply["knowledge"] == {
        "run_id": run.run_id,
        "references": [{"document_id": "doc-1", "chunk_id": 2}],
    }
    assert reply["web"] == {
        "run_id": run.run_id,
        "sources": [{"url": "https://example.com/a", "title": "A"}],
    }


def test_source_message_uses_shared_offset_and_legacy_knowledge_offset() -> None:
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    current = _run(sources_message_offset=1)
    legacy = _run(knowledge_message_offset=1)
    assert ConversationService._source_message(messages, current) is messages[1]
    assert ConversationService._source_message(messages, legacy) is messages[1]


def test_source_message_ignores_an_offset_that_no_longer_matches() -> None:
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "a different reply"},
    ]
    assert (
        ConversationService._source_message(messages, _run(sources_message_offset=1))
        is None
    )
