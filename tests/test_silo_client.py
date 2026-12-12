"""Silo is managed through its native API (/api/v2) with an admin API key.

These tests pin the contract that Wizarr relies on:

* a write to an account is a partial PUT that needs ``If-Match``;
* a value that Wizarr does not send is inherited from the Silo access group,
  so the client sends library, download and stream overrides only when an
  invitation or the server settings decide them;
* Silo's own reason for a refused sign-up is shown to the invited user.

All HTTP calls go to fakes. No test uses the network.
"""

from unittest.mock import Mock, patch

import pytest
import requests

from app.models import Invitation, Library, MediaServer, User
from app.services.media.client_base import CLIENTS
from app.services.media.silo import SiloClient, SiloSignupError
from app.services.servers import check_silo


def _response(status=200, body=None):
    response = Mock(status_code=status)
    response.json.return_value = body if body is not None else {}
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(
            f"{status} Error", response=response
        )
    return response


def _raise(status, body=None):
    def call(*_args, **_kwargs):
        _response(status, body).raise_for_status()

    return call


def _client(server=None):
    client = SiloClient.__new__(SiloClient)
    client.url = "http://silo.local"
    client.token = "api-key"
    if server is not None:
        client.server_id = server.id
    return client


def _server(session):
    server = MediaServer(
        name="Silo", server_type="silo", url="http://silo.local", api_key="api-key"
    )
    session.add(server)
    session.commit()
    return server


def _account(**overrides):
    account = {
        "id": "7",
        "username": "sam",
        "email": "sam@example.com",
        "role": "user",
        "enabled": True,
        "library_ids": None,
        "download_allowed": None,
        "effective_policy": {"library_ids": None, "download_allowed": True},
        "created_at": "2026-12-07T04:56:20.825Z",
        "last_active_at": None,
    }
    account.update(overrides)
    return account


# ─── Registration ───────────────────────────────────────────────────────────


def test_silo_is_a_registered_server_type():
    assert CLIENTS["silo"] is SiloClient


def test_requests_send_the_key_as_a_bearer_token():
    assert _client()._headers()["Authorization"] == "Bearer api-key"


# ─── Connection check ───────────────────────────────────────────────────────


def test_connection_check_lists_one_account_with_the_key():
    with patch(
        "app.services.servers.outbound.get",
        return_value=_response(body={"items": []}),
    ) as get:
        assert check_silo("http://silo.local/", "api-key") == (True, "")

    assert get.call_args.args == ("http://silo.local/api/v2/admin/users",)
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer api-key"


@pytest.mark.parametrize("status", [401, 403])
def test_connection_check_names_the_admin_key_when_refused(status):
    with patch("app.services.servers.outbound.get", return_value=_response(status)):
        ok, message = check_silo("http://silo.local", "bad")

    assert ok is False
    assert "admin" in message


def test_connection_check_names_the_port_when_there_is_no_silo_api():
    """The Jellyfin-compatible port answers 404 on the native API path."""
    with patch("app.services.servers.outbound.get", return_value=_response(404)):
        ok, message = check_silo("http://silo.local:8096", "api-key")

    assert ok is False
    assert "Jellyfin-compatible" in message


# ─── Pagination ─────────────────────────────────────────────────────────────


def test_collections_are_read_to_the_last_page():
    client = _client()
    pages = [
        _response(
            body={
                "items": [{"id": "1"}],
                "page": {"has_more": True, "next_cursor": "c2"},
            }
        ),
        _response(body={"items": [{"id": "2"}], "page": {"has_more": False}}),
    ]
    client.get = Mock(side_effect=pages)

    assert [item["id"] for item in client._paged("/admin/users")] == ["1", "2"]
    assert client.get.call_args_list[1].kwargs["params"]["cursor"] == "c2"


def test_a_reply_that_is_not_a_collection_raises():
    client = _client()
    client.get = Mock(return_value=_response(body={"detail": "nope"}))

    with pytest.raises(ValueError, match="invalid collection"):
        client._paged("/admin/users")


# ─── Libraries ──────────────────────────────────────────────────────────────


def test_libraries_map_id_to_name_and_scan_maps_name_to_id():
    client = _client()
    body = {"items": [{"id": "1", "name": "Movies"}, {"id": "2", "name": "TV Shows"}]}
    client.get = Mock(return_value=_response(body=body))

    assert client.libraries() == {"1": "Movies", "2": "TV Shows"}
    assert client.scan_libraries() == {"Movies": "1", "TV Shows": "2"}


def test_the_library_request_has_no_query_parameters():
    """A scoped key can read /user/libraries. Silo answers 422 to a page size."""
    client = _client()
    client.get = Mock(return_value=_response(body={"items": []}))

    client.libraries()

    assert client.get.call_args.args == ("/api/v2/user/libraries",)
    assert "params" not in client.get.call_args.kwargs


def test_a_failed_library_request_raises_and_is_not_an_empty_server():
    """The library scan deletes the rows of libraries missing from the result."""
    client = _client()
    client.get = Mock(side_effect=requests.ConnectionError("refused"))

    with pytest.raises(requests.ConnectionError):
        client.libraries()


# ─── Create ─────────────────────────────────────────────────────────────────


def test_create_user_makes_a_user_account_with_a_profile():
    client = _client()
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    assert client.create_user("sam", "Password1", "sam@example.com") == "7"

    assert client.post.call_args.args == ("/api/v2/admin/users",)
    body = client.post.call_args.kwargs["json"]
    assert body["role"] == "user"
    assert body["password"] == "Password1"
    assert body["create_default_profile"] is True
    assert body["require_password_change"] is False


def test_create_user_sends_no_override_that_was_not_decided():
    """Then Silo applies the values of the account's access group."""
    client = _client()
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    client.create_user("sam", "Password1", "sam@example.com")

    body = client.post.call_args.kwargs["json"]
    assert "library_ids" not in body
    assert "download_allowed" not in body
    assert "max_streams" not in body


def test_create_user_sends_the_overrides_that_were_decided():
    client = _client()
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    client.create_user(
        "sam",
        "Password1",
        "sam@example.com",
        library_ids=["1"],
        allow_downloads=False,
        max_streams=0,
    )

    body = client.post.call_args.kwargs["json"]
    assert body["library_ids"] == ["1"]
    assert body["download_allowed"] is False
    assert body["max_streams"] == 0


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (409, {"detail": "Username or email already exists."}, "already exists"),
        (
            422,
            {
                "detail": "expected length >= 8",
                "errors": [
                    {"location": "body.password", "detail": "expected length >= 8"}
                ],
            },
            "password: expected length >= 8",
        ),
    ],
)
def test_refused_sign_up_raises_the_reason_from_silo(status, body, reason):
    client = _client()
    client.post = Mock(side_effect=_raise(status, body))

    with pytest.raises(SiloSignupError, match=reason):
        client.create_user("sam", "Password1", "sam@example.com")


def test_a_server_error_on_create_is_not_shown_as_a_sign_up_reason():
    client = _client()
    client.post = Mock(side_effect=_raise(500, {"detail": "internal"}))

    with pytest.raises(requests.HTTPError):
        client.create_user("sam", "Password1", "sam@example.com")


# ─── Update, disable, delete ────────────────────────────────────────────────


def test_every_write_sends_if_match():
    """Silo answers 428 to a write without it."""
    client = _client()
    client.put = Mock(return_value=_response(204))
    client.delete = Mock(return_value=_response(204))

    client.enable_user("7")
    client.reset_password("7", "NewPassword1")
    client.delete_user("7")

    assert client.put.call_args_list[0].kwargs["headers"] == {"If-Match": "*"}
    assert client.put.call_args_list[1].kwargs["headers"] == {"If-Match": "*"}
    assert client.delete.call_args.kwargs["headers"] == {"If-Match": "*"}


def test_an_update_sends_only_the_changed_field():
    client = _client()
    client.put = Mock(return_value=_response(204))

    assert client.enable_user("7") is True

    assert client.put.call_args.args == ("/api/v2/admin/users/7",)
    assert client.put.call_args.kwargs["json"] == {"enabled": True}


def test_disable_sends_enabled_false():
    client = _client()
    client.put = Mock(return_value=_response(204))

    assert client.disable_user("7") is True

    assert client.put.call_args.kwargs["json"] == {"enabled": False}


def test_disable_reports_failure_when_silo_refuses():
    """The expiry job marks a user disabled only when this returns True."""
    client = _client()
    client.put = Mock(side_effect=_raise(500))

    assert client.disable_user("7") is False


def test_deleting_an_account_that_is_already_gone_is_not_an_error():
    client = _client()
    client.delete = Mock(side_effect=_raise(404))

    client.delete_user("7")


def test_a_refused_delete_raises():
    """The expiry job must not drop the local row when Silo kept the account."""
    client = _client()
    client.delete = Mock(side_effect=_raise(409, {"detail": "break_glass_required"}))

    with pytest.raises(requests.HTTPError):
        client.delete_user("7")


def test_download_permission_is_the_only_permission_sent():
    client = _client()
    client.put = Mock(return_value=_response(204))

    ok = client.update_user_permissions(
        "7", {"allow_downloads": True, "allow_live_tv": True}
    )

    assert ok is True
    assert client.put.call_args.kwargs["json"] == {"download_allowed": True}


def test_library_update_sends_ids_and_none_restores_the_group_libraries(session):
    server = _server(session)
    session.add_all(
        [
            Library(name="Movies", external_id="1", server_id=server.id),
            Library(name="TV Shows", external_id="2", server_id=server.id),
        ]
    )
    session.commit()
    client = _client(server)
    client.put = Mock(return_value=_response(204))

    assert client.update_user_libraries("7", ["TV Shows"]) is True
    assert client.put.call_args.kwargs["json"] == {"library_ids": ["2"]}

    assert client.update_user_libraries("7", None) is True
    assert client.put.call_args.kwargs["json"] == {"library_ids": None}


# ─── User sync ──────────────────────────────────────────────────────────────


def test_sync_adds_updates_and_removes_local_users(session):
    server = _server(session)
    session.add(Library(name="Movies", external_id="1", server_id=server.id))
    session.add_all(
        [
            User(
                token="7", username="old-name", email="x", code="c", server_id=server.id
            ),
            User(token="99", username="gone", email="y", code="c", server_id=server.id),
        ]
    )
    session.commit()
    client = _client(server)
    accounts = [
        _account(
            id="7",
            username="sam",
            effective_policy={"library_ids": ["1"], "download_allowed": False},
        ),
        _account(id="8", username="admin", role="admin"),
    ]
    client.get = Mock(return_value=_response(body={"items": accounts}))

    users = {user.token: user for user in client.list_users()}

    assert set(users) == {"7", "8"}
    assert users["7"].username == "sam"
    assert users["7"].allow_downloads is False
    assert users["7"].get_accessible_libraries() == ["Movies"]
    assert users["8"].is_admin is True
    assert users["8"].allow_downloads is True
    # The model stores full access as no list.
    assert users["8"].get_accessible_libraries() == []


def test_sync_keeps_local_users_when_silo_cannot_be_read(session):
    server = _server(session)
    session.add(
        User(token="7", username="sam", email="x", code="c", server_id=server.id)
    )
    session.commit()
    client = _client(server)
    client.get = Mock(side_effect=requests.ConnectionError("refused"))

    assert [user.token for user in client.list_users()] == ["7"]


# ─── Join ───────────────────────────────────────────────────────────────────


def _join(client, code):
    with patch("app.services.media.silo.is_invite_valid", return_value=(True, "")):
        return client._do_join("sam", "Password1", "Password1", "sam@example.com", code)


def test_join_gives_the_libraries_chosen_on_the_invitation(session):
    server = _server(session)
    movies = Library(name="Movies", external_id="1", server_id=server.id)
    shows = Library(name="TV Shows", external_id="2", server_id=server.id)
    session.add_all([movies, shows])
    session.add(Invitation(code="SILO1", libraries=[movies], max_active_sessions=2))
    session.commit()
    client = _client(server)
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    assert _join(client, "SILO1") == (True, "")

    body = client.post.call_args.kwargs["json"]
    assert body["library_ids"] == ["1"]
    assert body["download_allowed"] is False
    assert body["max_streams"] == 2
    user = User.query.filter_by(server_id=server.id, token="7").one()
    assert user.username == "sam"
    assert user.code == "SILO1"


def test_join_without_a_library_choice_leaves_libraries_to_silo(session):
    server = _server(session)
    session.add(Library(name="Movies", external_id="1", server_id=server.id))
    session.add(Invitation(code="SILO2"))
    session.commit()
    client = _client(server)
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    assert _join(client, "SILO2") == (True, "")

    body = client.post.call_args.kwargs["json"]
    assert "library_ids" not in body
    assert "max_streams" not in body


def test_join_respects_a_library_switched_off_in_wizarr(session):
    server = _server(session)
    session.add_all(
        [
            Library(name="Movies", external_id="1", server_id=server.id),
            Library(name="Kids", external_id="2", server_id=server.id, enabled=False),
        ]
    )
    session.add(Invitation(code="SILO3"))
    session.commit()
    client = _client(server)
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    assert _join(client, "SILO3") == (True, "")

    assert client.post.call_args.kwargs["json"]["library_ids"] == ["1"]


def test_join_allows_downloads_when_the_server_setting_does(session):
    server = _server(session)
    server.allow_downloads = True
    session.add(Invitation(code="SILO4"))
    session.commit()
    client = _client(server)
    client.post = Mock(return_value=_response(201, {"id": "7"}))

    assert _join(client, "SILO4") == (True, "")

    assert client.post.call_args.kwargs["json"]["download_allowed"] is True


def test_join_shows_the_reason_from_silo_and_makes_no_local_user(session):
    server = _server(session)
    session.add(Invitation(code="SILO5"))
    session.commit()
    client = _client(server)
    client.post = Mock(
        side_effect=_raise(409, {"detail": "Username or email already exists."})
    )

    assert _join(client, "SILO5") == (False, "Username or email already exists.")
    assert User.query.filter_by(server_id=server.id).count() == 0


def test_join_hides_an_unexpected_error_from_the_user(session):
    server = _server(session)
    session.add(Invitation(code="SILO6"))
    session.commit()
    client = _client(server)
    client.post = Mock(side_effect=requests.ConnectionError("refused 10.0.0.5"))

    ok, message = _join(client, "SILO6")

    assert ok is False
    assert message == "An unexpected error occurred."


def test_join_refuses_a_short_password_before_calling_silo():
    client = _client()
    client.post = Mock()

    ok, message = client._do_join("sam", "short", "short", "sam@example.com", "X")

    assert ok is False
    assert "8" in message
    client.post.assert_not_called()


# ─── Now playing ────────────────────────────────────────────────────────────


def _session_row(**overrides):
    row = {
        "session_id": "s1",
        "user_id": "7",
        "username": "sam",
        "profile_name": "Sam",
        "media_title": "Pilot",
        "media_type": "episode",
        "series_title": "Some Show",
        "season_number": 1,
        "episode_number": 2,
        "position_seconds": 300.0,
        "file_duration": 1200,
        "is_paused": False,
        "play_method": "transcode",
        "effective_play_method": "transcode",
        "client_name": "Silo Web",
        "client_ip": "10.0.0.9",
        "source_video_codec": "hevc",
        "target_video_codec": "h264",
    }
    row.update(overrides)
    return row


def test_now_playing_converts_a_silo_session():
    client = _client()
    client.get = Mock(return_value=_response(body={"items": [_session_row()]}))

    (entry,) = client.now_playing()

    assert entry["user_name"] == "sam"
    assert entry["media_title"] == "Some Show S01E02 - Pilot"
    assert entry["progress"] == 0.25
    assert entry["state"] == "playing"
    assert entry["position_ms"] == 300_000
    assert entry["duration_ms"] == 1_200_000
    assert entry["transcoding_info"]["is_transcoding"] is True
    assert entry["transcoding_info"]["video_codec"] == "h264"
    assert entry["transcoding_info"]["direct_play"] is False


def test_now_playing_handles_a_paused_direct_play_of_unknown_length():
    client = _client()
    row = _session_row(
        media_type="movie",
        series_title=None,
        is_paused=True,
        file_duration=None,
        play_method="direct",
        effective_play_method="direct",
        target_video_codec=None,
    )
    client.get = Mock(return_value=_response(body={"items": [row]}))

    (entry,) = client.now_playing()

    assert entry["media_title"] == "Pilot"
    assert entry["state"] == "paused"
    assert entry["progress"] == 0.0
    assert entry["transcoding_info"]["is_transcoding"] is False
    assert entry["transcoding_info"]["direct_play"] is True
    assert entry["transcoding_info"]["video_codec"] == "hevc"


def test_now_playing_raises_when_the_poll_fails():
    """Then a caller can tell a failed poll from a server with no sessions."""
    client = _client()
    client.get = Mock(side_effect=requests.ConnectionError("refused"))

    with pytest.raises(requests.ConnectionError):
        client.now_playing()


def test_poster_goes_through_the_image_proxy(session):
    server = _server(session)
    client = _client(server)
    row = _session_row(poster_url="/api/v2/artwork/abc?sig=xyz")
    client.get = Mock(return_value=_response(body={"items": [row]}))

    with patch.object(
        SiloClient, "generate_image_proxy_url", return_value="/image-proxy?token=t"
    ) as proxy:
        (entry,) = client.now_playing()

    proxy.assert_called_once_with("http://silo.local/api/v2/artwork/abc?sig=xyz")
    assert entry["artwork_url"] == "/image-proxy?token=t"


# ─── Health card ────────────────────────────────────────────────────────────


def test_server_info_counts_sessions_and_reads_the_version():
    client = _client()

    def get(path, **_kwargs):
        if path == "/api/v2/system/info":
            return _response(body={"server_version": "77cc29e2"})
        rows = [_session_row(), _session_row(effective_play_method="direct")]
        return _response(body={"items": rows})

    client.get = Mock(side_effect=get)

    assert client.get_server_info() == {
        "version": "77cc29e2",
        "transcoding_sessions": 1,
        "active_sessions": 2,
    }


# ─── Admin pages ────────────────────────────────────────────────────────────


def test_invite_modal_offers_the_silo_options(admin_client, session):
    server = _server(session)

    resp = admin_client.get("/invite", headers={"HX-Request": "true"})

    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert f'id="max_active_sessions_{server.id}"' in html
    assert f"allow_downloads_{server.id}" in html
    assert f"allow_live_tv_{server.id}" not in html


def test_server_modals_can_pick_silo(admin_client, session):
    server = _server(session)

    create = admin_client.get("/settings/servers/create").get_data(as_text=True)
    edit = admin_client.get(f"/settings/servers/{server.id}/edit")

    assert '<option value="silo"' in create
    assert edit.status_code == 200
    assert "'komga', 'silo'].includes(type)" in edit.get_data(as_text=True)
