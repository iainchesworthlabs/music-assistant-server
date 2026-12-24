"""Tests for a Sendspin session that sends its item undecoded to members with the coded role."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from music_assistant.providers.sendspin import playback
from music_assistant.providers.sendspin.coded import CODED_ITEM_ADVANCE_DELAY_S
from music_assistant.providers.sendspin.ma_role import role as iclforge_role
from music_assistant.providers.sendspin.playback import (
    SendspinPlaybackSession,
    _players_output_delays_us,
)
from music_assistant.providers.sendspin.player import SendspinBasePlayer, SendspinPlayer
from tests.providers.sendspin.test_per_track_playback import (
    _T0,
    _chunks,
    _media,
    _next_item_in,
    _player,
    _session,
)
from tests.providers.test_sendspin_coded import _support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from aiosendspin.server import SendspinClient

    from music_assistant.models.player import PlayerMedia


class _FakeTap:
    """Stands in for a CodedTap and records what the session tells it."""

    variants: dict[str, str] = {"board": "full"}  # noqa: RUF012
    sent_nothing = False

    def __init__(self) -> None:
        self.prepared = False
        self.commits: list[int] = []
        self.closed_with_flush: list[bool] = []

    async def prepare(self) -> None:
        self.prepared = True

    def first_play_start_us(self, _now_us: int, _floor_us: int) -> int:
        return _T0

    async def on_commit(self, start_us: int, _duration_us: int, _now_us: int) -> None:
        self.commits.append(start_us)

    async def close(self, *, flush: bool) -> None:
        self.closed_with_flush.append(flush)


def _coded_session(
    monkeypatch: pytest.MonkeyPatch, player: MagicMock, *, listed: bool = True
) -> tuple[SendspinPlaybackSession, _FakeTap, list[int | None], AsyncMock]:
    """
    Build a session whose group has one member, which gets the item coded.

    :param player: The leader of the group.
    :param listed: Whether that member lists the coded role.
    :return: The session, its tap, the play start of each commit and the tap builder.
    """
    session, push_stream = _session(monkeypatch, player)
    tap = _FakeTap()
    play_starts: list[int | None] = []
    commit_audio = push_stream.commit_audio

    async def _commit_audio(*, play_start_us: int | None = None) -> int:
        play_starts.append(play_start_us)
        return await commit_audio()

    monkeypatch.setattr(push_stream, "commit_audio", _commit_audio)
    monkeypatch.setattr(push_stream, "_min_send_ahead_us", lambda: 250_000, raising=False)
    monkeypatch.setattr(session, "_wait_for_buffer_drain", AsyncMock())
    support = _support() if listed else None
    info = SimpleNamespace(**{f"{iclforge_role.FAMILY}_support": support})
    player.api.group.clients = [SimpleNamespace(client_id="board", info=info)]
    build = AsyncMock(return_value=tap)
    monkeypatch.setattr(playback, "build_coded_tap", build)
    return session, tap, play_starts, build


async def test_a_coded_session_plays_its_one_item(monkeypatch: pytest.MonkeyPatch) -> None:
    """The next item is taken from the queue but left to it, and nothing is mixed into this one."""
    player = _player()
    player.mass.player_queues.get_next_item.side_effect = _next_item_in(["item-1", "item-2"])
    session, tap, play_starts, _build = _coded_session(monkeypatch, player)
    streamed: list[tuple[str | None, Any]] = []
    handed_over: list[bool] = []

    async def _get_stream(
        media: PlayerMedia, _pcm_format: Any, player_id: str | None, **_kwargs: Any
    ) -> AsyncIterator[bytes]:
        streamed.append((media.queue_item_id, player_id))
        handed_over.append(session.set_next_media(_media("item-2")))
        async for chunk in _chunks(3):
            yield chunk

    player.mass.streams.get_stream.side_effect = _get_stream

    await session._run_playback(_media("item-1"))

    assert streamed == [("item-1", None)]
    assert handed_over == [True]
    assert session.played_coded
    assert tap.prepared
    # only the first commit has a play start of its own, the others follow it
    assert play_starts == [_T0, None, None]
    assert tap.commits == [_T0, _T0 + 100_000, _T0 + 200_000]
    # it played to its end, so the members play out what they hold
    assert tap.closed_with_flush == [False]
    assert session._coded_tap is None


async def test_a_group_without_the_coded_role_plays_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No member lists the coded role: no tap is built and the player's own stream is used."""
    player = _player()
    player.mass.player_queues.get_next_item.side_effect = _next_item_in(["item-1"])
    player.mass.streams.get_stream.side_effect = lambda *_args, **_kwargs: _chunks(2)
    session, tap, play_starts, build = _coded_session(monkeypatch, player, listed=False)

    await session._run_playback(_media("item-1"))

    build.assert_not_awaited()
    assert not session.played_coded
    assert not tap.prepared
    assert play_starts == [None, None]
    assert player.mass.streams.get_stream.call_args.args[2] is player.protocol_id


async def test_a_failing_coded_start_flushes_the_members(monkeypatch: pytest.MonkeyPatch) -> None:
    """A coded start that fails ends the coded streams and raises."""
    player = _player()
    session, tap, _play_starts, _build = _coded_session(monkeypatch, player)
    monkeypatch.setattr(tap, "prepare", AsyncMock(side_effect=iclforge_role.RoleError("gone")))

    with pytest.raises(iclforge_role.RoleError):
        await session._run_playback(_media("item-1"))

    assert tap.closed_with_flush == [True]
    assert session._coded_tap is None


def test_no_announcement_is_mixed_into_a_coded_item(monkeypatch: pytest.MonkeyPatch) -> None:
    """The members with the coded stream would not hear it, so the announcement is played alone."""
    session, push_stream = _session(monkeypatch, _player())
    session._push_stream = cast("Any", push_stream)
    monkeypatch.setattr(SendspinPlaybackSession, "plays_audio", PropertyMock(return_value=True))
    monkeypatch.setattr(session, "_replaceable_audio", lambda _stream: (_T0, _T0, []))
    session._coded_tap = cast("Any", _FakeTap())
    assert session.earliest_announcement_us() is None
    session._coded_tap = None
    assert session.earliest_announcement_us() is not None


@pytest.mark.parametrize(
    ("played_coded", "delay"), [(True, CODED_ITEM_ADVANCE_DELAY_S), (False, None)]
)
def test_the_queue_plays_on_after_a_coded_item(played_coded: bool, delay: float | None) -> None:
    """Only after a coded item does the queue start the next one itself."""
    player = SendspinPlayer.__new__(SendspinPlayer)
    player.playback_session = cast("Any", SimpleNamespace(played_coded=played_coded))
    assert player.end_of_item_advance_delay == delay
    assert player.played_single_item is played_coded
    # a player without a playback session of its own is left alone
    assert "end_of_item_advance_delay" not in vars(SendspinBasePlayer)


def test_a_group_with_only_coded_members_waits_for_their_buffers() -> None:
    """A coded role takes no PCM but does hold audio that is still to be played."""
    role = iclforge_role.IclforgePlayerRole.__new__(iclforge_role.IclforgePlayerRole)
    client = cast(
        "SendspinClient", SimpleNamespace(active_roles=[role], role=lambda _role_id: role)
    )
    with (
        patch.object(
            iclforge_role.IclforgePlayerRole, "get_audio_requirements", lambda _self: None
        ),
        patch.object(iclforge_role.IclforgePlayerRole, "get_output_delay_us", lambda _self: 40_000),
    ):
        assert _players_output_delays_us([client]) == [40_000]
