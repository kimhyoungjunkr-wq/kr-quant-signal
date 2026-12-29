"""One-time interactive helper to obtain Kakao OAuth refresh token."""

from __future__ import annotations

import os
import urllib.parse

import requests


def main() -> None:
    rest_api_key = os.environ.get("KAKAO_REST_API_KEY") or input("KAKAO_REST_API_KEY: ").strip()
    redirect_uri = input("Redirect URI [https://localhost:3000]: ").strip() or "https://localhost:3000"
    client_secret = os.environ.get("KAKAO_CLIENT_SECRET") or input("KAKAO_CLIENT_SECRET (선택, 없으면 Enter): ").strip()

    auth_url = (
        "https://kauth.kakao.com/oauth/authorize?"
        + urllib.parse.urlencode(
            {
                "client_id": rest_api_key,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": "talk_message",
            }
        )
    )
    print("\n1) 아래 URL을 브라우저에서 열고 카카오 로그인/동의 후 리다이렉트된 URL의 code= 값을 복사하세요:\n")
    print(auth_url)
    code = input("\n2) 인가 코드 (code): ").strip()

    data = {
        "grant_type": "authorization_code",
        "client_id": rest_api_key,
        "redirect_uri": redirect_uri,
        "code": code,
    }
    if client_secret:
        data["client_secret"] = client_secret

    resp = requests.post("https://kauth.kakao.com/oauth/token", data=data, timeout=15)
    resp.raise_for_status()
    tokens = resp.json()
    print("\n발급 완료! 아래 KAKAO_REFRESH_TOKEN 값을 GitHub Repository Secrets에 등록하세요:")
    print(f"KAKAO_REFRESH_TOKEN={tokens.get('refresh_token')}")


if __name__ == "__main__":
    main()
