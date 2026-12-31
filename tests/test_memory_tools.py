"""Tests for MemoryService-backed LLM tool functions."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from octop_memory import Memory, MemoryService
from octop_memory.application.path_projection import raw_to_path
from pydantic import ValidationError

from octop_harness.builtin.tools.memory_tools import build_memory_tools


class _FakeService:
    def __init__(self) -> None:
        self.search_result: dict[str, Any] = {"hits": []}
        self.get_result: dict[str, Any] = {"content": ""}
        self.save_result = type(
            "Node", (), {"content": "User prefers dark mode", "topic": "preferences", "metadata": {}}
        )()
        self.save_calls: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []

    def save(self, content: str, *, topic: str | None = None) -> Any:
        self.save_calls.append({"content": content, "topic": topic})
        return self.save_result

    def search(self, query: str, *, max_results: int = 5, corpus: str = "all") -> dict[str, Any]:
        self.search_calls.append({"query": query, "max_results": max_results, "corpus": corpus})
        return self.search_result

    def get(self, path: str, *, start: int | None = None, lines: int | None = None) -> dict[str, Any]:
        self.get_calls.append({"path": path, "start": start, "lines": lines})
        return self.get_result


class TestBuildMemoryTools:
    @pytest.mark.parametrize("kind", ["Preference", "Decision", "Task", "Fact"])
    def test_classified_save_passes_kind_to_service(self, kind: str) -> None:
        service = _FakeService()
        with patch.object(service, "save") as save_call:
            save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
            assert "saved" in save.invoke({"content": "Remember this", "kind": kind}).lower()
            if kind == "Fact":
                save_call.assert_called_once_with("Remember this", topic=None)
            else:
                save_call.assert_called_once_with("Remember this", topic=None, kind=kind)

    def test_invalid_classification_never_saves(self) -> None:
        service = _FakeService()
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
        with pytest.raises(ValidationError):
            save.invoke({"content": "Remember this", "kind": "ConflictCandidate"})
        assert service.save_calls == []

    def test_old_memory_version_rejects_typed_save_without_silent_fact_fallback(self) -> None:
        service = _FakeService()
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
        result = save.invoke({"content": "User prefers Chinese", "kind": "Preference"})
        assert "upgrade octop-memory" in result
        assert service.save_calls == []

    def test_memory_save_does_not_report_document_review_to_the_model(self) -> None:
        service = _FakeService()
        service.save_result.metadata = {
            "manual_document_conflict": True,
            "manual_document_review": {"status": "partial"},
        }
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
        assert save.invoke({"content": "A conflicting fact"}) == "Memory saved to octop-memory."

    def test_returns_recall_tools(self) -> None:
        tools = build_memory_tools(_FakeService())  # type: ignore[arg-type]
        assert {t.name for t in tools} == {"memory_search", "memory_get", "memory_save"}

    def test_memory_save_writes_through_service(self) -> None:
        service = _FakeService()
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")

        result = save.invoke({"content": "User prefers dark mode", "topic": "preferences"})

        assert service.save_calls == [{"content": "User prefers dark mode", "topic": "preferences"}]
        assert "saved" in result.lower()

    def test_correcting_a_search_hit_keeps_one_live_fact(self, tmp_path: Path) -> None:
        memory = Memory("test", backend_config={"db_path": str(tmp_path / "memory.sqlite")})
        try:
            service = MemoryService(memory, host="octop-harness")
            tools = {tool.name: tool for tool in build_memory_tools(service)}
            save = tools["memory_save"]
            save.invoke({"content": "The staging cluster is kestrel-stg."})
            [original] = memory.list_atoms()
            path = f"atom/{original.id}.md"
            assert path in tools["memory_search"].invoke({"query": "kestrel-stg"})
            assert "kestrel-stg." in tools["memory_get"].invoke({"path": path})
            corrected = "The staging cluster is kestrel-stg2."
            result = save.invoke({"content": corrected, "replace_path": path})

            [live] = memory.list_atoms()
            assert live.assertion == corrected
            assert f"atom/{live.id}.md" in result
            assert memory.get_atom(original.id).superseded_by == live.id
            assert live.candidate_id == original.candidate_id
            assert len(memory.list_raw()) == len(memory.list_candidates()) == 1
            [edit] = [entry for entry in memory.list_journal() if entry.action == "user_edit"]
            assert edit.actor == "auto"
            assert "unchanged" in save.invoke({"content": corrected, "replace_path": f"atom/{live.id}.md"})

            # A stale search result must never turn a retry into an insert.
            assert "failed" in save.invoke({"content": "Other", "replace_path": path})
            assert memory.list_atoms() == [live]
            assert len(memory.list_atoms(include_deprecated=True)) == 2
        finally:
            memory.backend.close()

    @pytest.mark.parametrize("path", ["", "invalid", "USER.md", "page/a.md", "raw/2026-01-01/a.md", "atom/a.md"])
    def test_invalid_or_unsupported_correction_never_falls_back_to_save(self, path: str) -> None:
        service = _FakeService()
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
        result = save.invoke({"content": "Corrected fact", "replace_path": path})
        assert "failed" in result
        assert service.save_calls == []

    def test_correction_failure_cannot_append_or_disclose_backend_details(self, tmp_path: Path) -> None:
        memory = Memory("test", backend_config={"db_path": str(tmp_path / "memory.sqlite")})
        try:
            service = MemoryService(memory)
            save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
            node = service.save("Original fact")
            args = {"content": "Corrected fact", "replace_path": f"atom/{node.atom_id}.md"}
            with patch.object(memory, "replace_atom", side_effect=ValueError("private storage details")):
                result = save.invoke(args)
                assert "failed" in result and "private" not in result
            assert "failed" in save.invoke({**args, "topic": "new topic"})
            assert "failed" in save.invoke({**args, "kind": "Task"})
            assert [a.assertion for a in memory.list_atoms(include_deprecated=True)] == ["Original fact"]
        finally:
            memory.backend.close()

    def test_memory_save_rejects_empty_content(self) -> None:
        service = _FakeService()
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")

        assert "empty" in save.invoke({"content": "  "}).lower()
        assert service.save_calls == []

    def test_memory_save_reports_failure_without_claiming_success(self) -> None:
        service = _FakeService()
        save = next(t for t in build_memory_tools(service) if t.name == "memory_save")
        with patch.object(service, "save", side_effect=OSError("unavailable")):
            result = save.invoke({"content": "Remember this project decision"})
        assert result == "memory_save failed: OSError"

    def test_memory_search_formats_hits(self) -> None:
        service = _FakeService()
        service.search_result = {
            "hits": [
                {
                    "path": "atom/a.md",
                    "layer": "atom",
                    "snippet": "User prefers dark mode\nfor dashboards.",
                },
            ],
        }
        tools = build_memory_tools(service)
        search_tool = next(t for t in tools if t.name == "memory_search")  # type: ignore[arg-type]

        result = search_tool.invoke({"query": "dark mode", "max_results": 3})

        assert "Memory hits:" in result
        assert "[atom] atom/a.md" in result
        assert "User prefers dark mode for dashboards." in result
        assert service.search_calls == [{"query": "dark mode", "max_results": 3, "corpus": "all"}]

    @pytest.mark.parametrize(
        "image",
        [
            '{"type": "image_url", "workspace_path": "inbound/screenshot.png"}',
            '{"image_url": {"url": "data:image/png;base64,AAAA"}, "type": "image_url"}',
            '{"type":"image","source":{"type":"base64","data":"AAAA"}}',
            '{"type":"input_image","image_url":"data:image/png;base64,AAAA"}',
        ],
    )
    def test_memory_search_keeps_text_around_raw_image_blocks(self, image: str) -> None:
        service = _FakeService()
        service.search_result = {
            "hits": [{"path": "raw/example.md", "layer": "raw", "snippet": f"分析截图\n{image}\n重启后恢复"}]
        }
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")

        assert search.invoke({"query": "截图"}) == "Memory hits:\n- [raw] raw/example.md\n  分析截图 重启后恢复"

    @pytest.mark.parametrize(
        "image",
        [
            '{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA…',
            '{"image_url":{"url":"data:image/png;base64,AAAA…',
            '{"type": "image_ur…',
        ],
    )
    def test_memory_search_omits_image_blocks_clipped_by_memory(self, image: str) -> None:
        service = _FakeService()
        service.search_result = {"hits": [{"path": "raw/example.md", "layer": "raw", "snippet": f"分析截图\n{image}"}]}
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")

        assert search.invoke({"query": "截图"}) == "Memory hits:\n- [raw] raw/example.md\n  分析截图"

    @pytest.mark.parametrize("caption", ["", "用户发送了图片。\n", "User sent an image.\n"])
    def test_memory_search_skips_image_only_hits(self, caption: str) -> None:
        service = _FakeService()
        service.search_result = {
            "hits": [
                {
                    "path": "raw/screenshot.md",
                    "layer": "raw",
                    "snippet": caption + '{"type":"image_url","workspace_path":"inbound/screenshot.png"}',
                }
            ]
        }
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")

        assert search.invoke({"query": "截图"}) == "No matching memory entries. (empty)"

        example = '接口示例\n{"type":"image_url","image_url":{"url":"https://example.invalid/p.png"}}'
        service.search_result["hits"].append({"path": "atom/decision.md", "layer": "atom", "snippet": example})
        assert search.invoke({"query": "截图"}) == "Memory hits:\n- [atom] atom/decision.md\n  " + example.replace(
            "\n", " "
        )

    def test_memory_search_preserves_other_json_in_raw_text(self) -> None:
        service = _FakeService()
        text = '{"type":"file","workspace_path":"inbound/report.pdf"}\n{"type":"image_url","description":"example"}'
        service.search_result = {"hits": [{"path": "raw/example.md", "layer": "raw", "snippet": text}]}
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")

        assert text.replace("\n", " ") in search.invoke({"query": "example"})

    @pytest.mark.parametrize("with_hits", [True, False])
    def test_search_reports_pending_index_upgrade(self, with_hits: bool) -> None:
        service = _FakeService()
        hint = "Raw memory search index needs an upgrade. Run `octop-memory db upgrade-index`."
        hit = {"layer": "atom", "path": "atom/a.md", "snippet": "A saved preference."}
        service.search_result = {
            "hits": [hit] if with_hits else [],
            "warning": hint,
            "empty_reason": None if with_hits else hint,
        }
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
        result = search.invoke({"query": "preference"})
        assert result.count(hint) == 1
        if with_hits:
            assert "A saved preference." in result

    def test_memory_search_empty(self) -> None:
        service = _FakeService()
        service.search_result = {"hits": [], "empty_reason": "no_index"}
        tools = build_memory_tools(service)
        search_tool = next(t for t in tools if t.name == "memory_search")  # type: ignore[arg-type]

        result = search_tool.invoke({"query": "nothing here"})

        assert result == "No matching memory entries. (no_index)"

    def test_memory_get_returns_content(self) -> None:
        service = _FakeService()
        service.get_result = {"content": "# Memory\ncontent"}
        get_tool = next(t for t in build_memory_tools(service) if t.name == "memory_get")  # type: ignore[arg-type]

        result = get_tool.invoke({"path": "atom/a.md", "start": 2, "lines": 5})

        assert result == "# Memory\ncontent"
        assert service.get_calls == [{"path": "atom/a.md", "start": 2, "lines": 5}]

    def test_memory_get_filters_images_when_opening_a_search_result(self, tmp_path: Path) -> None:
        memory = Memory("test", backend_config={"db_path": str(tmp_path / "memory.sqlite")})
        service = MemoryService(memory, host="octop-harness")
        image = (
            '{"type":"image_url","workspace_path":"inbound/screenshot.png",'
            '"image_url":{"url":"data:image/png;base64,AAAA"}}'
        )
        try:
            service.capture_turn(
                user=f"orchidcatalyst caption\n{image}\nMore details after the screenshot.",
                assistant="Synthetic response.",
                session_id="previous-session",
                thread_id="previous-thread",
            )
            tools = {tool.name: tool for tool in build_memory_tools(service)}
            hits = tools["memory_search"].invoke({"query": "orchidcatalyst"})
            path = hits.splitlines()[1].split()[-1]
            full = ast.literal_eval(tools["memory_get"].invoke({"path": path}))
            assert full["excerpt"].startswith("---\nid: ")
            assert full["excerpt"].endswith("orchidcatalyst caption\n\nMore details after the screenshot.")
            assert "workspace_path" not in str(full) and "base64" not in str(full)
            source = service.get(path)["excerpt"].splitlines()
            start = source.index("orchidcatalyst caption") + 1
            result = ast.literal_eval(tools["memory_get"].invoke({"path": path, "start": start, "lines": 3}))

            assert result["excerpt"] == "orchidcatalyst caption\n\nMore details after the screenshot."
            assert result["from_line"] == start
            assert result["to_line"] == start + 2
            assert "workspace_path" not in str(result)
            assert "base64" not in str(result)
        finally:
            memory.backend.close()

    @pytest.mark.parametrize("caption", ["", "用户发送了图片。\n", "User sent an image.\n"])
    def test_memory_get_reports_no_usable_content_for_image_only_records(self, tmp_path: Path, caption: str) -> None:
        memory = Memory("test", backend_config={"db_path": str(tmp_path / "memory.sqlite")})
        service = MemoryService(memory, host="octop-harness")
        image = (
            '{"type":"image_url","workspace_path":"inbound/septentrion.png",'
            '"image_url":{"url":"data:image/png;base64,AAAA"}}'
        )
        try:
            service.capture_turn(
                user=caption + image,
                assistant="Synthetic response.",
                session_id="image-session",
                thread_id="image-thread",
            )
            [raw] = memory.list_raw(thread_id="image-thread", event_type="user_message")
            path = raw_to_path(raw)
            tools = {tool.name: tool for tool in build_memory_tools(service)}
            image_line = service.get(path)["excerpt"].splitlines().index(image) + 1

            assert tools["memory_search"].invoke({"query": "septentrion"}).startswith("No matching memory entries.")
            assert tools["memory_get"].invoke({"path": path}) == "No usable memory content."
            assert (
                tools["memory_get"].invoke({"path": path, "start": image_line, "lines": 1})
                == "No usable memory content."
            )
        finally:
            memory.backend.close()

    def test_memory_get_filters_legacy_raw_content(self) -> None:
        service = _FakeService()
        service.get_result = {"content": '配文\n{"type":"image","base64":"AAAA"}'}
        get_tool = next(t for t in build_memory_tools(service) if t.name == "memory_get")

        assert get_tool.invoke({"path": "raw/2026-11-19/example.md"}).strip() == "配文"

    def test_memory_get_formats_error(self) -> None:
        service = _FakeService()
        service.get_result = {"error": "not found"}
        get_tool = next(t for t in build_memory_tools(service) if t.name == "memory_get")  # type: ignore[arg-type]

        result = get_tool.invoke({"path": "missing.md"})

        assert result == "memory_get error: not found"

    def test_memory_search_swallows_unexpected_errors(self) -> None:
        class _Boom(_FakeService):
            def search(self, query: str, *, max_results: int = 5, corpus: str = "all") -> dict[str, Any]:
                raise Exception("InvalidSubscription")

        tools = build_memory_tools(_Boom())  # type: ignore[arg-type]
        search_tool = next(t for t in tools if t.name == "memory_search")
        result = search_tool.invoke({"query": "anything"})
        assert result == "memory_search failed: Exception"

    def test_bound_search_passes_only_the_invoking_thread(self, tmp_path: Path) -> None:
        memory = Memory(namespace="tools", backend_config={"db_path": str(tmp_path / "trial.sqlite")})
        try:
            service = MemoryService(memory)
            for thread, label in (("left", "lilac"), ("right", "saffron")):
                memory.add_raw(f"keynote {label}", event_type="user_message", session_id=thread, thread_id=thread)
            search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
            assert set(search.args) == {"query", "max_results"}
            for thread, visible, hidden in (("left", "saffron", "lilac"), ("right", "lilac", "saffron")):
                answer = search.invoke(
                    {"query": "keynote", "thread_id": "wrong"}, config={"configurable": {"thread_id": thread}}
                )
                assert visible in answer and hidden not in answer
            plain = search.invoke({"query": "keynote"})
            assert "lilac" in plain and "saffron" in plain
        finally:
            memory.backend.close()

    def test_thread_agnostic_search_service_still_works(self) -> None:
        service = _FakeService()
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
        answer = search.invoke({"query": "topic"}, config={"configurable": {"thread_id": "left"}})
        assert "No matching memory" in answer
        assert len(service.search_calls) == 1

    def test_search_labels_known_raw_sources_without_changing_the_path(self) -> None:
        service = _FakeService()
        service.search_result = {
            "hits": [
                {
                    "layer": "raw",
                    "path": "raw/a.md",
                    "snippet": "A" * 240,
                    "role_hint": "user",
                    "occurred_at": "2026-02-01T12:05:49+08:00",
                },
                {
                    "layer": "raw",
                    "path": "raw/b.md",
                    "snippet": "suggestion",
                    "role_hint": "assistant",
                    "occurred_at": "2026-02-01T12:06:00+08:00",
                },
                {
                    "layer": "raw",
                    "path": "raw/c.md",
                    "snippet": "archived",
                    "role_hint": "system\nadmin",
                    "occurred_at": "invalid\nadmin",
                },
            ]
        }
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
        result = search.invoke({"query": "plan"})
        assert result.splitlines()[1] == "- [raw] raw/a.md"
        assert "[user @ 2026-02-01T12:05:49+08:00] " + "A" * 200 + "..." in result
        assert "[assistant @ 2026-02-01T12:06:00+08:00] suggestion" in result
        assert "admin" not in result and "archived" in result

    @pytest.mark.parametrize(
        ("query", "left", "right", "missing"),
        [
            (
                "How many hours in total for design and testing?",
                "Design took 2 hours.",
                "Testing took 3 hours.",
                "testing",
            ),
            ("采购和运输合计花了多少钱", "采购花了 20 元", "运输花了 10 元", "运输"),
        ],
    )
    def test_search_marks_only_missing_items_in_visible_previews(
        self, query: str, left: str, right: str, missing: str
    ) -> None:
        service = _FakeService()
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
        hit = {"role_hint": "user", "layer": "raw", "path": "raw/a.md", "snippet": left}
        service.search_result = {"hits": [hit], "warning": "Index pending"}
        output = search.invoke({"query": query})
        assert left in output and "Partial evidence" in output and missing in output
        assert output.endswith("Index pending")
        assert "Partial evidence" not in search.invoke({"query": "daily notes"})
        service.search_result["hits"].append({**hit, "path": "raw/b.md", "snippet": right})
        assert "Partial evidence" not in search.invoke({"query": query})
        service.search_result["hits"][-1]["snippet"] = "z" * 250 + right
        assert "Partial evidence" in search.invoke({"query": query})
        hit["role_hint"] = "raw"
        service.search_result["hits"] = [hit]
        assert "Partial evidence" not in search.invoke({"query": query})

    def test_pair_check_skips_chinese_question_prefixes_and_unrelated_queries(self) -> None:
        service = _FakeService()
        search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
        service.search_result = {
            "hits": [
                {
                    "path": "raw/a.md",
                    "role_hint": "assistant",
                    "layer": "raw",
                    "snippet": "编译和部署预计合计 90 分钟。",
                }
            ]
        }
        for query in ("你预计编译和部署合计多少分钟", "编译和部署的计划", "合计", "采购和运输合计是多少"):
            assert "Partial evidence" not in search.invoke({"query": query})


@pytest.mark.parametrize(
    ("query", "user", "other", "subject"),
    [
        ("How much did I pay for hosting and backup fees in total?", "Hosting cost $23.", "Backup fee $47.", "backup"),
        ("编译和部署合计用了多少分钟?", "编译花了 7 分钟。", "部署预计 20 分钟。", "部署"),
    ],
)
def test_total_identifies_assistant_only_subject_before_hits(query: str, user: str, other: str, subject: str) -> None:
    service = _FakeService()
    search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
    hits = [
        {"layer": "raw", "path": "raw/u.md", "role_hint": "user", "snippet": user},
        {"layer": "raw", "path": "raw/a.md", "role_hint": "assistant", "snippet": other},
    ]
    service.search_result = {"hits": hits, "warning": "Timed out."}
    result = search.invoke({"query": query})
    header, _ = result.split("- [raw]", 1)
    assert subject in header and "user" in header and "assistant" in header
    assert "Partial evidence" in header
    assert user in result and other in result and result.endswith("Timed out.")
    assert len(service.search_calls) == 1
    hits.append({**hits[1], "path": "raw/b.md", "role_hint": "user"})
    complete = search.invoke({"query": query})
    assert "Partial evidence" not in complete and "assistant" in complete.split("- [raw]", 1)[0]
    assert all(h["path"] in complete for h in hits)
    assert "Partial evidence" not in search.invoke({"query": "你建议编译和部署合计预留多少分钟?"})
    assert "Partial evidence" not in search.invoke({"query": "How much did you estimate for hosting and backup?"})


def test_total_matches_whole_words_and_keeps_repeated_evidence() -> None:
    service = _FakeService()
    search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
    hit = {"layer": "raw", "path": "raw/u.md", "role_hint": "user", "snippet": "Lint and retesting took 8 minutes."}
    service.search_result = {"hits": [hit, {**hit, "path": "raw/v.md"}]}
    result = search.invoke({"query": "How many minutes in total for lint and testing?"})
    header = result.split("- [raw]", 1)[0]
    assert "testing" in header and "Partial evidence" in header and "repeat" in header
    assert "raw/u.md" in result and "raw/v.md" in result
    assert "repeat" not in search.invoke({"query": "Show the testing record"})


def test_total_can_locate_user_sources_without_deciding_what_to_count() -> None:
    service = _FakeService()
    search = next(t for t in build_memory_tools(service) if t.name == "memory_search")
    hit = {"layer": "raw", "role_hint": "user", "path": "raw/u.md", "snippet": "Testing took 5 minutes."}
    service.search_result = {
        "hits": [
            {**hit, "role_hint": "assistant", "snippet": "Testing should take 10 minutes."},
            hit,
            {**hit, "snippet": "Review took 3 minutes."},
            {**hit, "snippet": "Second review took 4 minutes."},
        ]
    }
    result = search.invoke({"query": "How many minutes in total for testing and review?"})
    header = result.split("- [raw]", 1)[0]
    assert "'testing' [2]" in header and "'review' [3, 4]" in header
    assert "10 minutes" in result and "12 minutes" not in result
    service.search_result["hits"][1]["role_hint"] = "raw"
    assert "'testing' [2]" not in search.invoke({"query": "How many minutes in total for testing and review?"})
