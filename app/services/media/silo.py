"""Silo media server integration.

Silo (https://siloserver.org) is a self-hosted media server. Wizarr talks to
its native API (``/api/v2``), not to its Jellyfin-compatible service: the
compatible service has no user management.

The API key must belong to a Silo admin account. It is sent as a Bearer
token. A key without scopes works. A scoped key needs ``admin:users``,
``libraries:read`` and ``admin:monitor:read``. Endpoints used:

    * GET    /api/v2/system/info           – version, no auth
    * GET    /api/v2/user/libraries        – libraries (libraries:read)
    * GET    /api/v2/admin/users           – accounts (cursor pagination)
    * POST   /api/v2/admin/users           – create an account
    * PUT    /api/v2/admin/users/{id}      – partial update (needs If-Match)
    * DELETE /api/v2/admin/users/{id}      – delete (needs If-Match)
    * GET    /api/v2/admin/sessions        – live sessions (admin:monitor:read)

The four ``/admin/users`` endpoints need ``admin:users``.

Silo accounts have an access group. A value that Wizarr does not send (or
sends as ``null``) is inherited from that group. So Wizarr only sends the
values that an invitation or the server settings decide.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import requests
import structlog
from sqlalchemy import or_

from app.extensions import db
from app.models import Invitation, Library, User
from app.services.invites import is_invite_valid

from .client_base import EMAIL_RE, RestApiMixin, register_media_client

if TYPE_CHECKING:
    from app.services.media.user_details import MediaUserDetails

API_PREFIX = "/api/v2"

# Silo refuses an unconditional write. "*" overwrites deliberately: Wizarr
# sends partial updates, so it does not need the current representation.
_OVERWRITE = {"If-Match": "*"}

# Page size for list endpoints. Silo allows up to 200.
_PAGE_SIZE = 200

# Stop paging after this many pages, in case a server repeats a cursor.
_MAX_PAGES = 100


class SiloSignupError(Exception):
    """Silo refused the sign-up data. The message is safe to show the user."""


def _error_message(response: requests.Response) -> str:
    """Return the reason that Silo gives in a problem+json error response."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("title")
        errors = body.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            location = str(errors[0].get("location") or "")
            field = location.rsplit(".", 1)[-1]
            first = errors[0].get("detail") or detail
            if field and first:
                return f"{field}: {first}"
        if detail:
            return str(detail)
    return f"Silo returned HTTP {response.status_code}"


@register_media_client("silo")
class SiloClient(RestApiMixin):
    """Client for the native Silo API, using an admin API key."""

    @classmethod
    def check_connection(cls, url: str, token: str) -> tuple[bool, str]:
        from app.services.servers import check_silo

        return check_silo(url, token)

    def __init__(self, *args, **kwargs):
        # Defaults for historical callers
        kwargs.setdefault("url_key", "server_url")
        kwargs.setdefault("token_key", "api_key")
        super().__init__(*args, **kwargs)

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _items(body: Any, path: str) -> list[dict]:
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            raise ValueError(f"Silo returned an invalid collection for {path}")
        return [item for item in body["items"] if isinstance(item, dict)]

    def _paged(self, path: str, params: dict[str, Any] | None = None) -> list[dict]:
        """Return all items of a cursor-paginated Silo collection."""
        items: list[dict] = []
        query: dict[str, Any] = {"limit": _PAGE_SIZE, **(params or {})}
        for _ in range(_MAX_PAGES):
            body = self.get(f"{API_PREFIX}{path}", params=query).json()
            items.extend(self._items(body, path))
            page = body.get("page") or {}
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                break
            query["cursor"] = cursor
        return items

    def _library_items(self) -> list[dict]:
        """Return the enabled libraries. Silo returns them all in one reply.

        ``/user/libraries`` is used, not the admin listing ``/libraries``: a
        scoped API key (``libraries:read``) can read it, and an admin account
        sees every enabled library there. The endpoint takes no page size:
        Silo answers 422 to an unknown query parameter.
        """
        path = "/user/libraries"
        return self._items(self.get(f"{API_PREFIX}{path}").json(), path)

    def _update(self, user_id: str, payload: dict[str, Any]) -> requests.Response:
        """Send a partial update of one account. Omitted fields do not change."""
        return self.put(
            f"{API_PREFIX}/admin/users/{user_id}", json=payload, headers=_OVERWRITE
        )

    def _library_names_by_external_id(self) -> dict[str, str]:
        """Return {external_id: name} for this server's libraries in one query."""
        names: dict[str, str] = {}
        for external_id, name in (
            Library.query.with_entities(Library.external_id, Library.name)
            .filter(Library.server_id == getattr(self, "server_id", None))
            .order_by(Library.id)
            .all()
        ):
            names.setdefault(str(external_id), name)
        return names

    @staticmethod
    def _effective(raw_user: dict, key: str, default: Any = None) -> Any:
        """Read a policy value: the account's override, else the group's value."""
        policy = raw_user.get("effective_policy")
        if isinstance(policy, dict) and key in policy:
            return policy[key]
        value = raw_user.get(key)
        return default if value is None else value

    def _get_server_users(self) -> list[User]:
        return User.query.filter(
            User.server_id == getattr(self, "server_id", None)
        ).all()

    # ------------------------------------------------------------------
    # Libraries
    # ------------------------------------------------------------------

    def libraries(self) -> dict[str, str]:
        """Return mapping of library_id → display name.

        Raises when Silo cannot be read. The library scan removes the rows of
        libraries that are missing from this result, so a failed request must
        not look like a server without libraries.
        """
        return {
            str(lib["id"]): lib.get("name") or str(lib["id"])
            for lib in self._library_items()
            if lib.get("id") is not None
        }

    def scan_libraries(
        self, url: str | None = None, token: str | None = None
    ) -> dict[str, str]:
        """Scan available libraries on this Silo server.

        Args:
            url: Optional server URL override
            token: Optional API key override

        Returns:
            dict: Library name -> library ID mapping
        """
        if url and token:
            # Unsaved credentials: use them for this scan only.
            probe = type(self).__new__(type(self))
            probe.url = url
            probe.token = token
            items = probe._library_items()
        else:
            items = self._library_items()
        return {
            lib.get("name") or str(lib["id"]): str(lib["id"])
            for lib in items
            if lib.get("id") is not None
        }

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(
        self,
        username: str,
        password: str,
        email: str | None = None,
        *,
        library_ids: list[str] | None = None,
        allow_downloads: bool | None = None,
        max_streams: int | None = None,
    ) -> str:
        """Create a Silo account with one profile and return its id.

        ``library_ids``, ``allow_downloads`` and ``max_streams`` are only sent
        when they are not None. A value that is not sent comes from the
        account's access group in Silo.

        Raises:
            SiloSignupError: Silo refused the data (duplicate name or e-mail,
                password too short, unknown library). The message is from Silo.
        """
        payload: dict[str, Any] = {
            "username": username,
            "password": password,
            "email": email or "",
            "role": "user",
            "create_default_profile": True,
            "default_profile_name": username,
            "require_password_change": False,
        }
        if library_ids is not None:
            payload["library_ids"] = [str(lib_id) for lib_id in library_ids]
        if allow_downloads is not None:
            payload["download_allowed"] = bool(allow_downloads)
        if max_streams is not None:
            payload["max_streams"] = int(max_streams)

        try:
            response = self.post(f"{API_PREFIX}/admin/users", json=payload)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (400, 409, 422):
                raise SiloSignupError(_error_message(exc.response)) from exc
            raise

        user_id = (response.json() or {}).get("id")
        if not user_id:
            raise ValueError("Silo did not return the id of the new account")
        return str(user_id)

    def update_user(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Change selected fields of a Silo account and return the account."""
        self._update(user_id, payload)
        return self.get_user(user_id)

    def enable_user(self, user_id: str) -> bool:
        """Enable a Silo account."""
        try:
            return self._update(user_id, {"enabled": True}).status_code in (200, 204)
        except Exception as exc:
            structlog.get_logger().error(f"Failed to enable Silo user: {exc}")
            return False

    def disable_user(self, user_id: str) -> bool:
        """Disable a Silo account.

        Silo refuses the sign-in of a disabled account and ends its open
        login sessions itself, so a device that is signed in loses access now.
        """
        try:
            return self._update(user_id, {"enabled": False}).status_code in (200, 204)
        except Exception as exc:
            structlog.get_logger().error(f"Failed to disable Silo user: {exc}")
            return False

    def delete_user(self, user_id: str) -> None:
        """Delete a Silo account. An account that is already gone is fine."""
        try:
            self.delete(f"{API_PREFIX}/admin/users/{user_id}", headers=_OVERWRITE)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return
            raise

    def reset_password(self, user_identifier: str, new_password: str) -> bool:
        """Set a new password for a Silo account."""
        try:
            response = self._update(user_identifier, {"password": new_password})
            return response.status_code in (200, 204)
        except Exception as exc:
            logging.error(f"Error resetting Silo password for {user_identifier}: {exc}")
            return False

    def update_user_permissions(
        self, _user_identifier: str, _permissions: dict[str, bool]
    ) -> bool:
        """Update the download permission. Silo has no Live TV or camera upload."""
        try:
            response = self._update(
                _user_identifier,
                {"download_allowed": bool(_permissions.get("allow_downloads", False))},
            )
            return response.status_code in (200, 204)
        except Exception as exc:
            logging.error(
                f"Failed to update Silo permissions for {_user_identifier}: {exc}"
            )
            return False

    def update_user_libraries(
        self, _user_identifier: str, _library_names: list[str] | None
    ) -> bool:
        """Set the libraries of an account. None gives the access group's libraries."""
        try:
            library_ids: list[str] | None = None
            if _library_names is not None:
                libraries = (
                    Library.query.filter_by(server_id=getattr(self, "server_id", None))
                    .filter(Library.name.in_(_library_names))
                    .all()
                )
                library_ids = [str(lib.external_id) for lib in libraries]
                missing = set(_library_names) - {lib.name for lib in libraries}
                for name in missing:
                    logging.warning(
                        f"Silo: library '{name}' not found in database (scan libraries to fix)"
                    )
            response = self._update(_user_identifier, {"library_ids": library_ids})
            return response.status_code in (200, 204)
        except Exception as exc:
            logging.error(
                f"Failed to update Silo library access for {_user_identifier}: {exc}"
            )
            return False

    def get_user(self, user_id: str) -> dict[str, Any]:
        """Return the raw Silo account."""
        return self.get(f"{API_PREFIX}/admin/users/{user_id}").json()

    def get_user_details(self, user_identifier: str | int) -> MediaUserDetails:
        """Get detailed user information in standardized format."""
        from app.services.media.utils import (
            DateHelper,
            LibraryAccessHelper,
            StandardizedPermissions,
            create_standardized_user_details,
        )

        raw_user = self.get_user(str(user_identifier))
        permissions = StandardizedPermissions.for_basic_server(
            "silo",
            is_admin=raw_user.get("role") == "admin",
            allow_downloads=bool(self._effective(raw_user, "download_allowed", True)),
        )

        library_ids = self._effective(raw_user, "library_ids")
        if library_ids is None:
            library_access = LibraryAccessHelper.create_full_access()
        else:
            library_access = LibraryAccessHelper.create_restricted_access(
                [str(lib_id) for lib_id in library_ids],
                getattr(self, "server_id", 0),
                library_names_by_id=self._library_names_by_external_id(),
            )

        return create_standardized_user_details(
            user_id=str(raw_user.get("id", user_identifier)),
            username=raw_user.get("username", "Unknown"),
            email=raw_user.get("email") or None,
            permissions=permissions,
            library_access=library_access,
            created_at=DateHelper.parse_iso_date(raw_user.get("created_at")),
            last_active=DateHelper.parse_iso_date(raw_user.get("last_active_at")),
            is_enabled=raw_user.get("enabled", True),
        )

    def _sync_user(
        self, user: User, raw_user: dict, library_names_by_id: dict[str, str]
    ) -> None:
        """Copy name, e-mail, permissions and library access to the local row."""
        user.username = raw_user.get("username") or user.username
        if raw_user.get("email"):
            user.email = raw_user["email"]
        user.is_admin = raw_user.get("role") == "admin"
        user.allow_downloads = bool(self._effective(raw_user, "download_allowed", True))
        user.allow_live_tv = False
        user.allow_camera_upload = False

        library_ids = self._effective(raw_user, "library_ids")
        if library_ids is None:
            user.set_accessible_libraries(None)
        else:
            user.set_accessible_libraries(
                [
                    name
                    for lib_id in library_ids
                    if (name := library_names_by_id.get(str(lib_id))) is not None
                ]
            )

    def list_users(self) -> list[User]:
        """Sync the Silo accounts into the local database."""
        if not getattr(self, "server_id", None):
            return []

        # The remote call comes first, before any DB write, so the SQLite
        # write lock is not held while we wait for the server.
        try:
            raw_users = self._paged("/admin/users")
        except Exception as exc:
            logging.warning("Silo: failed to list users – %s", exc)
            return self._get_server_users()

        remote_by_id = {str(u["id"]): u for u in raw_users if u.get("id") is not None}
        known_users = self._get_server_users()
        if self._skip_prune_on_empty_remote(not remote_by_id, known_users):
            return known_users

        library_names_by_id = self._library_names_by_external_id()

        synced: list[User] = []
        for local in known_users:
            if local.token in remote_by_id:
                synced.append(local)
            else:
                # Remove local users that no longer exist in Silo
                db.session.delete(local)

        known_tokens = {user.token for user in synced}
        for silo_id, raw_user in remote_by_id.items():
            if silo_id not in known_tokens:
                new_user = User(
                    token=silo_id,
                    username=raw_user.get("username", "silo-user"),
                    email=raw_user.get("email") or "empty",
                    code="empty",
                    server_id=self.server_id,
                )
                db.session.add(new_user)
                synced.append(new_user)

        for user in synced:
            self._sync_user(user, remote_by_id[user.token], library_names_by_id)

        try:
            db.session.commit()
        except Exception as exc:
            logging.error(f"Silo: failed to update user metadata – {exc}")
            db.session.rollback()
            return []
        return self._get_server_users()

    # ------------------------------------------------------------------
    # Public sign-up via invites
    # ------------------------------------------------------------------

    def _invited_library_ids(self, inv: Invitation | None) -> list[str] | None:
        """Return the library ids for a new account, or None for no override.

        * Libraries chosen on the invitation: exactly those.
        * No choice, and a library is switched off in Wizarr: the enabled ones.
        * No choice, and nothing switched off: None. Then Silo applies the
          libraries of the account's access group.
        """
        server_id = getattr(self, "server_id", None)
        if inv and inv.libraries:
            chosen = [
                str(lib.external_id)
                for lib in inv.libraries
                if lib.server_id == server_id
            ]
            if chosen:
                return chosen

        known = Library.query.filter_by(server_id=server_id).all()
        if any(not lib.enabled for lib in known):
            return [str(lib.external_id) for lib in known if lib.enabled]
        return None

    def _do_join(
        self,
        username: str,
        password: str,
        confirm: str,
        email: str,
        code: str,
    ) -> tuple[bool, str]:
        """Handle public sign-up via invite for Silo servers."""
        if not EMAIL_RE.fullmatch(email):
            return False, "Invalid e-mail address."
        if not 8 <= len(password) <= 128:
            return False, "Password must be 8–128 characters."
        if password != confirm:
            return False, "Passwords do not match."

        ok, msg = is_invite_valid(code)
        if not ok:
            return False, msg

        server_id = getattr(self, "server_id", None)
        existing = User.query.filter(
            or_(User.username == username, User.email == email),
            User.server_id == server_id,
        ).first()
        if existing:
            return False, "User or e-mail already exists."

        try:
            inv = Invitation.query.filter_by(code=code).first()

            allow_downloads = bool(getattr(inv, "allow_downloads", False))
            if not allow_downloads and server_id:
                from app.models import MediaServer

                current_server = db.session.get(MediaServer, server_id)
                allow_downloads = bool(
                    getattr(current_server, "allow_downloads", False)
                )

            user_id = self.create_user(
                username,
                password,
                email=email,
                library_ids=self._invited_library_ids(inv),
                allow_downloads=allow_downloads,
                max_streams=getattr(inv, "max_active_sessions", None),
            )

            from app.services.expiry import calculate_user_expiry

            expires = calculate_user_expiry(inv, server_id) if inv else None

            new_user = self._create_user_with_identity_linking(
                {
                    "username": username,
                    "email": email,
                    "token": user_id,
                    "code": code,
                    "expires": expires,
                    "server_id": server_id,
                }
            )
            new_user.allow_downloads = allow_downloads
            new_user.allow_live_tv = False
            new_user.is_admin = False
            db.session.commit()

            return True, ""

        except SiloSignupError as exc:
            db.session.rollback()
            return False, str(exc)
        except Exception:
            logging.error("Silo join error", exc_info=True)
            db.session.rollback()
            return False, "An unexpected error occurred."

    # ------------------------------------------------------------------
    # Sessions and statistics
    # ------------------------------------------------------------------

    def _sessions(self) -> list[dict]:
        return self._paged("/admin/sessions")

    def now_playing(self) -> list[dict]:
        """Return the active sessions on this server.

        Raises on HTTP, connection and timeout errors, and when the session
        list is not valid. Then a caller can tell a failed poll from a server
        with no sessions.
        """
        now_playing_sessions = []
        for session in self._sessions():
            try:
                now_playing_sessions.append(self._now_playing_entry(session))
            except Exception as exc:
                # One bad session must not hide the other sessions.
                logging.warning(f"Failed to read a Silo session: {exc}")
        return now_playing_sessions

    @staticmethod
    def _is_transcoding(session: dict) -> bool:
        method = session.get("effective_play_method") or session.get("play_method")
        return method == "transcode" or session.get("video_decision") == "transcode"

    def _now_playing_entry(self, session: dict) -> dict:
        """Convert one Silo playback session to a now-playing dict."""
        position = float(session.get("position_seconds") or 0)
        duration = float(session.get("file_duration") or 0)
        progress = max(0.0, min(1.0, position / duration)) if duration > 0 else 0.0

        media_type = (session.get("media_type") or "unknown").lower()
        title = session.get("media_title") or "Unknown"
        series_name = session.get("series_title")
        season_num = session.get("season_number")
        episode_num = session.get("episode_number")
        media_title = title
        if media_type == "episode" and series_name:
            media_title = series_name
            if season_num is not None and episode_num is not None:
                media_title += f" S{season_num:02d}E{episode_num:02d}"
            media_title += f" - {title}"

        artwork_url = None
        poster_path = session.get("poster_url")
        if poster_path and self.url and getattr(self, "server_id", None):
            # The poster is a path on the Silo server. The image proxy fetches
            # it, so the browser never needs to reach Silo.
            if poster_path.startswith("/"):
                poster_path = f"{self.url.rstrip('/')}{poster_path}"
            artwork_url = self.generate_image_proxy_url(poster_path)

        is_transcoding = self._is_transcoding(session)
        method = session.get("effective_play_method") or session.get("play_method")
        session_id = str(session.get("session_id") or "")

        return {
            # Required fields
            "user_name": session.get("username") or "Unknown User",
            "media_title": media_title,
            "session_id": session_id,
            # User info
            "user_id": session.get("user_id"),
            # Media info
            "media_type": media_type,
            "media_id": session.get("media_item_id"),
            "series_name": series_name,
            "season_number": season_num,
            "episode_number": episode_num,
            # Playback info
            "progress": progress,
            "state": "paused" if session.get("is_paused") else "playing",
            "position_ms": int(position * 1000),
            "duration_ms": int(duration * 1000),
            # Device info
            "client": session.get("client_name") or "",
            "device_name": session.get("client_label") or "",
            "ip_address": session.get("client_ip"),
            "platform": session.get("device_platform"),
            "player_version": session.get("client_version"),
            # Artwork
            "artwork_url": artwork_url,
            "fallback_artwork_url": artwork_url,
            "thumbnail_url": artwork_url,
            # Transcoding
            "transcoding_info": {
                "is_transcoding": is_transcoding,
                "video_codec": session.get("target_video_codec")
                or session.get("source_video_codec"),
                "audio_codec": session.get("target_audio_codec")
                or session.get("source_audio_codec"),
                "container": session.get("output_container")
                or session.get("source_container"),
                "video_resolution": session.get("target_resolution")
                or session.get("source_video_resolution"),
                "transcoding_speed": None,
                "direct_play": method == "direct",
            },
            # Metadata
            "metadata": {
                "silo_session_id": session_id,
                "silo_profile_name": session.get("profile_name"),
                "play_method": method,
            },
        }

    def _version(self) -> str:
        info = self.get(f"{API_PREFIX}/system/info").json()
        return str(info.get("server_version") or "Unknown")

    def statistics(self):
        """Return the Silo statistics that the dashboard shows."""
        try:
            stats: dict[str, Any] = {
                "library_stats": {},
                "user_stats": {},
                "server_stats": {},
                "content_stats": {},
            }

            sessions: list[dict] = []
            try:
                sessions = self._sessions()
            except Exception as exc:
                logging.error(f"Failed to get Silo sessions: {exc}")

            try:
                stats["user_stats"] = {
                    "total_users": len(self._paged("/admin/users")),
                    "active_sessions": len(sessions),
                }
            except Exception as exc:
                logging.error(f"Failed to get Silo user stats: {exc}")
                stats["user_stats"] = {"total_users": 0, "active_sessions": 0}

            try:
                stats["server_stats"] = {
                    "version": self._version(),
                    "transcoding_sessions": sum(
                        1 for s in sessions if self._is_transcoding(s)
                    ),
                }
            except Exception as exc:
                logging.error(f"Failed to get Silo server stats: {exc}")
                stats["server_stats"] = {}

            return stats
        except Exception as exc:
            logging.error(f"Failed to get Silo statistics: {exc}")
            return {
                "library_stats": {},
                "user_stats": {},
                "server_stats": {},
                "content_stats": {},
                "error": str(exc),
            }

    def get_user_count(self) -> int:
        """Get lightweight user count from database without triggering sync."""
        try:
            from app.models import MediaServer

            if getattr(self, "server_id", None):
                return User.query.filter_by(server_id=self.server_id).count()
            servers = MediaServer.query.filter_by(server_type="silo").all()
            if servers:
                return User.query.filter(
                    User.server_id.in_([s.id for s in servers])
                ).count()
            return 0
        except Exception as exc:
            logging.error(f"Failed to get Silo user count from database: {exc}")
            return 0

    def get_server_info(self) -> dict:
        """Get lightweight server information without triggering user sync."""
        sessions: list[dict] = []
        try:
            sessions = self._sessions()
        except Exception as exc:
            logging.warning(f"Failed to get Silo session info: {exc}")

        try:
            version = self._version()
        except Exception as exc:
            logging.warning(f"Failed to get Silo system info: {exc}")
            version = "Unknown"

        return {
            "version": version,
            "transcoding_sessions": sum(1 for s in sessions if self._is_transcoding(s)),
            "active_sessions": len(sessions),
        }

    def get_readonly_statistics(self) -> dict:
        """Get lightweight statistics without triggering user synchronization."""
        try:
            server_info = self.get_server_info()
            return {
                "user_stats": {
                    "total_users": self.get_user_count(),
                    "active_sessions": server_info.get("active_sessions", 0),
                },
                "server_stats": {
                    "version": server_info.get("version", "Unknown"),
                    "transcoding_sessions": server_info.get("transcoding_sessions", 0),
                },
                "library_stats": {},
                "content_stats": {},
            }
        except Exception as exc:
            logging.error(f"Failed to get Silo readonly statistics: {exc}")
            return {
                "user_stats": {"total_users": 0, "active_sessions": 0},
                "server_stats": {"version": "Unknown", "transcoding_sessions": 0},
                "library_stats": {},
                "content_stats": {},
                "error": str(exc),
            }
