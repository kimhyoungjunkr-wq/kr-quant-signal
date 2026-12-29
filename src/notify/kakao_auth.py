"""Kakao OAuth token refresh and optional GitHub Secrets auto-update."""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

KAKAO_TOKEN_URL = "https://kauth.kakao.com/oauth/token"


def refresh_kakao_access_token(
    rest_api_key: str | None = None,
    refresh_token: str | None = None,
    client_secret: str | None = None,
    timeout: int = 15,
) -> dict[str, str]:
    """Exchange a Kakao refresh token for a fresh access token.

    Returns dict containing `access_token` and optionally rotated `refresh_token`.
    """
    api_key = rest_api_key or os.environ.get("KAKAO_REST_API_KEY", "")
    r_token = refresh_token or os.environ.get("KAKAO_REFRESH_TOKEN", "")
    secret = client_secret or os.environ.get("KAKAO_CLIENT_SECRET", "")

    if not api_key or not r_token:
        raise RuntimeError("KAKAO_REST_API_KEY and KAKAO_REFRESH_TOKEN environment variables are required.")

    data = {
        "grant_type": "refresh_token",
        "client_id": api_key,
        "refresh_token": r_token,
    }
    if secret:
        data["client_secret"] = secret

    resp = requests.post(KAKAO_TOKEN_URL, data=data, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    result = {"access_token": payload["access_token"]}
    if "refresh_token" in payload:
        result["refresh_token"] = payload["refresh_token"]
        logger.info("Kakao returned a rotated refresh_token; update KAKAO_REFRESH_TOKEN secret.")
    return result
