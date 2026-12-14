"""Everything a fresh process writes to stderr after ``configure_logging``.

In-process tests can only read handlers they know about. These run the real
startup in a new interpreter and read all of its stderr, so a handler some
library or earlier setup installed cannot write an unredacted copy unseen.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

SENTINEL = "SENTINELSTARTUPTOKEN"


def stderr_lines(script: str) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert result.stdout == ""
    return result.stderr.splitlines()


def test_a_console_handler_installed_first_writes_no_second_copy() -> None:
    lines = stderr_lines(
        f"""
        import logging
        logging.basicConfig()
        from juena_core.log import configure_logging
        configure_logging("INFO")
        logging.getLogger("somelibrary").warning("upstream said token={SENTINEL}")
        """
    )

    assert len(lines) == 1, lines
    assert "WARNING - upstream said token=[REDACTED] [req=- user=-]" in lines[0]
    assert SENTINEL not in lines[0]


@pytest.mark.parametrize("propagate", [True, False])
def test_a_library_with_its_own_console_handler_writes_one_redacted_line(
    propagate: bool,
) -> None:
    lines = stderr_lines(
        f"""
        import logging
        library = logging.getLogger("chattylibrary")
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        library.addHandler(handler)
        library.propagate = {propagate}
        from juena_core.log import configure_logging
        configure_logging("INFO")
        library.info("chatty detail")
        library.warning("upstream said token={SENTINEL}")
        """
    )

    assert len(lines) == 1, lines
    assert "chattylibrary - WARNING - upstream said token=[REDACTED] [req=- user=-]" in lines[0]


def test_loggers_created_before_startup_follow_the_configured_level() -> None:
    """Modules obtain loggers at import, before the application configures."""

    lines = stderr_lines(
        """
        import logging
        from juena_core.server.api import endpoints
        library = logging.getLogger("verboselibrary")
        library.setLevel(logging.INFO)
        from juena_core.log import configure_logging, get_logger
        configure_logging("ERROR")
        import sys
        print("configured", file=sys.stderr, flush=True)
        endpoints.logger.info("core info")
        endpoints.logger.warning("core warning")
        endpoints.logger.error("core error")
        library.info("library info")
        library.warning("library warning")
        library.error("library error")
        get_logger("juena_core.later").info("later info")
        get_logger("juena_core.later").error("later error")
        """
    )

    after = lines[lines.index("configured") + 1 :]
    assert [line.split(" - ", 1)[1] for line in after] == [
        "juena_core.server.api.endpoints - ERROR - core error [req=- user=-]",
        "verboselibrary - ERROR - library error [req=- user=-]",
        "juena_core.later - ERROR - later error [req=- user=-]",
    ]


def test_security_events_stay_at_info_whoever_creates_their_logger_first() -> None:
    lines = stderr_lines(
        """
        from juena_core.log import SECURITY_LOGGER, configure_logging, get_logger, security_event
        get_logger(SECURITY_LOGGER)
        configure_logging("WARNING")
        security_event("login.success", user_id="user-1")
        """
    )

    assert len(lines) == 1, lines
    assert "juena.security - INFO - login.success user_id=user-1 [req=- user=-]" in lines[0]


@pytest.mark.parametrize("silence_first", [False, True])
def test_a_silenced_librarys_child_with_its_own_handler_writes_nothing(
    silence_first: bool,
) -> None:
    """A SAML library's prose can name a person even after redaction."""

    steps = ['configure_logging("DEBUG")', 'silence("fakesaml")']
    if silence_first:
        steps.reverse()
    lines = stderr_lines(
        f"""
        import logging
        child = logging.getLogger("fakesaml.response")
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        child.addHandler(handler)
        child.propagate = False
        from juena_core.log import configure_logging, silence
        {steps[0]}
        {steps[1]}
        child.warning("subject Ada Lovelace signed in")
        child.error("verification failed for Ada Lovelace")
        logging.getLogger("fakesaml").error("parent: Ada Lovelace")
        logging.getLogger("fakesaml.response.deeper").error("grandchild: Ada Lovelace")
        """
    )

    assert lines == []
