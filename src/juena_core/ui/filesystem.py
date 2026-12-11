"""React browser for the shared conversation filesystem, behind core's ui extra."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from juena_core.ui.run_stream import get_stream_controller

__all__ = [
    "apply_selection_events",
    "remove_analysis_file",
    "render_filesystem",
    "select_analysis_file",
]
_ASSETS = Path(__file__).with_name("filesystem_dist")


def select_analysis_file(thread_id: str, path: str, revision: str) -> None:
    """Give one file revision to the chat's later analysis messages.

    Args:
        thread_id: The chat.
        path: The file's ``/workspace`` path.
        revision: The SHA-256 of the content to analyse.
    """
    st.session_state.setdefault("analysis_selection", {}).setdefault(thread_id, {})[path] = revision
    st.session_state.setdefault("analysis_changed", {}).get(thread_id, {}).pop(path, None)


def remove_analysis_file(thread_id: str, path: str) -> None:
    """Leave a file out of the chat's next messages. It stays in Files.

    Args:
        thread_id: The chat.
        path: The file's ``/workspace`` path.
    """
    st.session_state.get("analysis_selection", {}).get(thread_id, {}).pop(path, None)
    st.session_state.get("analysis_changed", {}).get(thread_id, {}).pop(path, None)


def apply_selection_events(controller) -> None:
    """Fold the server's file acknowledgements into each chat's selection.

    A selection lasts for its chat during this browser session. An accepted
    upload joins it. A path the user already chose keeps the user's revision,
    which may be newer than the one the message was sent with. A message
    refused because selected files changed still saved its uploads; they
    join the selection, and the changed files are marked with their current
    revision (None when gone) until the user selects or removes them.

    Args:
        controller: The session's stream controller.
    """
    for event in controller.take_selection_events():
        thread_id = event.get("thread_id")
        selection = st.session_state.setdefault("analysis_selection", {}).setdefault(thread_id, {})
        changed = st.session_state.setdefault("analysis_changed", {}).setdefault(thread_id, {})
        stale = set(event.get("changed") or ()) if event.get("type") == "analysis_files_stale" else set()
        for path, revision in (event.get("files") or {}).items():
            if path in stale:
                changed[path] = revision
            elif revision is not None:
                selection.setdefault(path, revision)
                changed.pop(path, None)


@st.cache_resource
def _component():
    return st.components.v2.component(
        "juena_filesystem",
        js=(_ASSETS / "filesystem.js").read_text(),
        # An interior newline keeps minified CSS from being mistaken for a glob.
        css="/* Conversation explorer */\n" + (_ASSETS / "filesystem.css").read_text(),
    )


@st.fragment
def render_filesystem(*, api_url: str, thread_id: str, session_scope: str,
                      refresh_generation: int = 0, analysis: bool = False) -> None:
    """Mount before consuming chat SSE; file requests run entirely in the browser.

    Only view bookkeeping and explicit composer handoffs cross the Python bridge.
    Its fragment reruns queue safely while the foreground stream is being consumed.

    With ``analysis``, the same component also offers the composer's ``@``
    picker: typing ``@scan`` in the chat input lists this conversation's files,
    and choosing one selects it exactly as *Use in analysis* does.

    Args:
        api_url: The API's address as the browser reaches it.
        thread_id: The conversation whose files are shown.
        session_scope: Names the signed-in browser session; a new value forgets
            the saved views.
        refresh_generation: Increase it to make the panel reload its listing.
        analysis: Allow the user to select workspace file revisions for analysis.
    """
    if not (_ASSETS / "filesystem.js").is_file():
        st.error("Build juena-core's explorer: cd frontend/filesystem && npm ci && npm run build")
        return
    if st.session_state.get("filesystem_scope") != session_scope:
        st.session_state.filesystem_scope = session_scope
        st.session_state.filesystem_views = {}
        st.session_state.filesystem_seen_events = set()
        st.session_state.analysis_selection = {}
        st.session_state.analysis_changed = {}
        st.session_state.pop("filesystem_mention", None)
    views = st.session_state.filesystem_views
    key = f"filesystem:{session_scope}:{thread_id}"
    controller = get_stream_controller()
    # The picker leaves out files already selected, so it needs the latest.
    apply_selection_events(controller)
    composer = {
        "enabled": not controller.active,
        "selected": sorted(st.session_state.get("analysis_selection", {}).get(thread_id, {})),
    }

    def remember_view():
        value = st.session_state.get(key, {}).get("view")
        if value is not None:
            views[thread_id] = value

    def auth_lost():
        views.clear()
        st.session_state.analysis_selection = {}
        st.session_state.analysis_changed = {}
        st.session_state.pop("filesystem_mention", None)

    result = _component()(
        data={**({"analysis": True, "composer": composer} if analysis else {}),
              "apiUrl": api_url.rstrip("/"), "threadId": thread_id,
              "sessionScope": session_scope, "refreshGeneration": refresh_generation,
              "initialView": views.get(thread_id)},
        key=key, default={"view": views.get(thread_id), "ask": None},
        on_view_change=remember_view, on_ask_change=lambda: None,
        on_auth_lost_change=auth_lost,
    )
    # Keep the events as component state until acknowledged: transient triggers
    # can be coalesced with view updates while Python is consuming SSE. The
    # component sends its last few events, so two quick picks both arrive.
    seen = st.session_state.filesystem_seen_events
    fresh = [event for event in result.ask or ()
             if event.get("thread_id") == st.session_state.get("thread_id") and event["id"] not in seen]
    for event in fresh:
        seen.add(event["id"])
        if analysis and event.get("revision"):
            select_analysis_file(thread_id, event["path"], event["revision"])
        else:
            st.session_state.filesystem_mention = event
    if fresh:
        st.rerun(scope="app")
