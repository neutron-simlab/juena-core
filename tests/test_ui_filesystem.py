"""Python bridge contracts; browser navigation is exercised by Playwright."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from juena_core.ui import filesystem
from juena_core.ui.run_stream import StreamController


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


@pytest.fixture
def bridge(monkeypatch, tmp_path):
    (tmp_path / "filesystem.js").write_text("export default () => {}")
    monkeypatch.setattr(filesystem, "_ASSETS", tmp_path)
    state = State(thread_id="one")
    component = Mock()
    component.side_effect = lambda **kwargs: SimpleNamespace(ask=state.get(kwargs["key"], {}).get("ask"))
    st = SimpleNamespace(session_state=state, rerun=Mock(), error=Mock())
    monkeypatch.setattr(filesystem, "st", st)
    monkeypatch.setattr(filesystem, "_component", lambda: component)
    controller = StreamController()
    monkeypatch.setattr(filesystem, "get_stream_controller", lambda: controller)
    state.controller = controller  # Not read by the bridge; lets tests reach it.

    def render(thread="one", scope="opaque", analysis=False):
        state.thread_id = thread
        filesystem.render_filesystem.__wrapped__(
            api_url="https://public.example/api/", thread_id=thread, session_scope=scope,
            refresh_generation=3, analysis=analysis,
        )
        return component.call_args.kwargs
    return state, st, render


def test_bridge_uses_only_public_configuration_and_stable_identity(bridge):
    state, st, render = bridge
    first = render()
    assert first["data"] == {
        "apiUrl": "https://public.example/api", "threadId": "one",
        "sessionScope": "opaque", "refreshGeneration": 3, "initialView": None,
    }
    assert render()["key"] == first["key"]
    assert render("two")["key"] != first["key"]
    st.rerun.assert_not_called()


def test_drafts_are_partitioned_by_conversation_and_reset_on_session_change(bridge):
    state, st, render = bridge
    first = render()
    draft = {"cwd": "/workspace", "draft": {"text": "unsaved"}}
    state[first["key"]] = {"view": draft}
    first["on_view_change"]()
    assert render("two")["data"]["initialView"] is None
    assert render("one")["data"]["initialView"] == draft
    assert render(scope="new session")["data"]["initialView"] is None


def test_composer_event_is_consumed_once_and_old_conversation_events_are_ignored(bridge):
    state, st, render = bridge
    args = render()
    event = {"id": "unique", "thread_id": "one", "path": "/workspace/code.py"}
    state[args["key"]] = {"ask": [event]}
    args["on_ask_change"]()
    st.rerun.assert_not_called()  # Streamlit disallows reruns inside callbacks.
    render()
    assert state.pop("filesystem_mention") == event
    st.rerun.assert_called_once_with(scope="app")
    args["on_ask_change"]()
    render()
    st.rerun.assert_called_once()
    state.thread_id = "two"
    state[args["key"]]["ask"] = [event, {**event, "id": "late"}]
    args["on_ask_change"]()
    assert "filesystem_mention" not in state


def test_auth_loss_clears_preserved_views_and_queued_paths(bridge):
    state, st, render = bridge
    args = render()
    state.filesystem_views["one"] = {"draft": "private"}
    state.filesystem_mention = {"path": "private"}
    args["on_auth_lost_change"]()
    assert not state.filesystem_views
    assert "filesystem_mention" not in state


SCAN, FIT, BACKGROUND = "/workspace/uploads/scan.csv", "/workspace/fit.py", "/workspace/uploads/background.csv"


def _use_in_analysis(state, render, path, revision, event_id):
    """Choose Use in analysis in the Files panel of chat "one"."""
    args = render(analysis=True)
    state[args["key"]] = {"ask": [{"id": event_id, "thread_id": "one", "path": path, "revision": revision}]}
    render(analysis=True)


def test_a_file_chosen_in_files_after_send_survives_the_acknowledgement(bridge):
    state, st, render = bridge
    render()
    controller = StreamController()
    # Sent with nothing selected; the server accepts the upload.
    controller.push({"type": "analysis_files", "thread_id": "one", "files": {SCAN: "a" * 64}})
    _use_in_analysis(state, render, FIT, "f" * 64, "after-send")
    filesystem.apply_selection_events(controller)
    assert state.analysis_selection["one"] == {FIT: "f" * 64, SCAN: "a" * 64}


def test_a_newer_revision_chosen_after_send_is_not_downgraded(bridge):
    state, st, render = bridge
    render()
    state.analysis_selection["one"] = {FIT: "1" * 64}
    controller = StreamController()
    # The message carried revision 1; the user then saved and re-selected it.
    controller.push({"type": "analysis_files", "thread_id": "one", "files": {FIT: "1" * 64, SCAN: "a" * 64}})
    _use_in_analysis(state, render, FIT, "2" * 64, "newer")
    filesystem.apply_selection_events(controller)
    assert state.analysis_selection["one"] == {FIT: "2" * 64, SCAN: "a" * 64}


def test_a_refused_message_keeps_its_upload_and_offers_the_changed_file_again(bridge):
    state, st, render = bridge
    render()
    state.analysis_selection["one"] = {SCAN: "1" * 64, FIT: "f" * 64}
    controller = StreamController()
    controller.push({"type": "analysis_files_stale", "thread_id": "one", "changed": [SCAN, FIT],
                     "files": {BACKGROUND: "b" * 64, SCAN: "2" * 64, FIT: None}})
    filesystem.apply_selection_events(controller)
    # The old revisions stay until the user decides; the upload joins.
    assert state.analysis_selection["one"] == {SCAN: "1" * 64, FIT: "f" * 64, BACKGROUND: "b" * 64}
    assert state.analysis_changed["one"] == {SCAN: "2" * 64, FIT: None}

    # "Use updated version" for scan.csv, × for the file that is gone.
    filesystem.select_analysis_file("one", SCAN, state.analysis_changed["one"][SCAN])
    filesystem.remove_analysis_file("one", FIT)
    assert state.analysis_selection["one"] == {SCAN: "2" * 64, BACKGROUND: "b" * 64}
    assert state.analysis_changed["one"] == {}


def test_use_in_analysis_selects_the_revision_and_clears_its_changed_mark(bridge):
    state, st, render = bridge
    render()
    state.analysis_selection["one"] = {SCAN: "1" * 64}
    state.analysis_changed = {"one": {SCAN: "2" * 64}}
    _use_in_analysis(state, render, SCAN, "3" * 64, "reselect")
    assert state.analysis_selection["one"] == {SCAN: "3" * 64}
    assert state.analysis_changed["one"] == {}
    assert "filesystem_mention" not in state


def test_a_new_session_or_lost_sign_in_clears_selections_and_marks(bridge):
    state, st, render = bridge
    args = render()
    state.analysis_selection["one"] = {SCAN: "1" * 64}
    state.analysis_changed = {"one": {SCAN: "2" * 64}}
    args["on_auth_lost_change"]()
    assert state.analysis_selection == {} and state.analysis_changed == {}
    state.analysis_selection["one"] = {SCAN: "1" * 64}
    render(scope="refreshed page")
    assert state.analysis_selection == {} and state.analysis_changed == {}


def test_two_quick_picks_are_both_applied_once(bridge):
    state, st, render = bridge
    args = render(analysis=True)
    picks = [{"id": str(index), "thread_id": "one", "path": path, "revision": str(index) * 64}
             for index, path in enumerate((SCAN, FIT))]
    state[args["key"]] = {"ask": picks}
    render(analysis=True)
    assert state.analysis_selection["one"] == {SCAN: "0" * 64, FIT: "1" * 64}
    st.rerun.assert_called_once_with(scope="app")
    state[args["key"]] = {"ask": [*picks, {"id": "2", "thread_id": "one", "path": BACKGROUND, "revision": "2" * 64}]}
    state.analysis_selection["one"].pop(SCAN)  # Removed with ×; an old pick must not bring it back.
    render(analysis=True)
    assert state.analysis_selection["one"] == {FIT: "1" * 64, BACKGROUND: "2" * 64}
    assert st.rerun.call_count == 2


def test_the_picker_gets_this_chats_current_selection_and_is_off_during_a_run(bridge):
    state, st, render = bridge
    assert "composer" not in render()["data"]
    state.controller.push({"type": "analysis_files", "thread_id": "one", "files": {SCAN: "a" * 64}})
    assert render(analysis=True)["data"]["composer"] == {"enabled": True, "selected": [SCAN]}
    state.analysis_selection["two"] = {FIT: "b" * 64}
    assert render("two", analysis=True)["data"]["composer"]["selected"] == [FIT]
    state.controller.done = False  # A response is being read.
    assert render(analysis=True)["data"]["composer"]["enabled"] is False
