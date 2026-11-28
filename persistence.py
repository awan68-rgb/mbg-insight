import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


TABLE_NAME = "analysis_history"
MAX_DASHBOARD_RECORDS = 1000


class SupabaseRequestError(RuntimeError):
    pass


class SupabaseStore:
    def __init__(self, url: str, anon_key: str) -> None:
        if not isinstance(url, str) or not isinstance(anon_key, str):
            raise ValueError("Supabase URL and anon key must be strings.")
        parsed_url = urlsplit(url)
        if not parsed_url.netloc or parsed_url.scheme not in ("https", "http"):
            raise ValueError("Supabase URL must be a valid HTTP(S) URL.")
        if parsed_url.scheme != "https" and parsed_url.hostname not in (
            "localhost",
            "127.0.0.1",
        ):
            raise ValueError("Supabase must use HTTPS outside localhost.")
        if not anon_key:
            raise ValueError("Supabase anon key must not be empty.")
        self.url = url.rstrip("/")
        self.anon_key = anon_key

    def save_analyses(self, records: list[dict]) -> None:
        if not records:
            return

        rows = []
        for record in records:
            probabilities = record["probabilities"]
            rows.append(
                {
                    "source": record["source"],
                    "text": record["text"],
                    "sentimen": record["sentimen"],
                    "confidence": record["confidence"],
                    "mixed_note": record.get("mixed_note", "-"),
                    "prob_negatif": probabilities["negatif"],
                    "prob_netral": probabilities["netral"],
                    "prob_positif": probabilities["positif"],
                }
            )

        self._request("POST", TABLE_NAME, payload=rows)

    def fetch_recent_analyses(self, limit: int = MAX_DASHBOARD_RECORDS) -> list[dict]:
        params = urlencode(
            {
                "select": (
                    "created_at,source,text,sentimen,confidence,mixed_note,"
                    "prob_negatif,prob_netral,prob_positif"
                ),
                "order": "created_at.desc",
                "limit": limit,
            }
        )
        rows = self._request("GET", f"{TABLE_NAME}?{params}")
        if not isinstance(rows, list):
            raise SupabaseRequestError("Supabase returned an unexpected data format.")
        try:
            return [
                {
                    "timestamp": row["created_at"],
                    "source": row["source"],
                    "text": row["text"],
                    "sentimen": row["sentimen"],
                    "confidence": row["confidence"],
                    "mixed_note": row["mixed_note"],
                    "probabilities": {
                        "negatif": row["prob_negatif"],
                        "netral": row["prob_netral"],
                        "positif": row["prob_positif"],
                    },
                }
                for row in rows
            ]
        except (KeyError, TypeError) as error:
            raise SupabaseRequestError(
                "Supabase returned incomplete analysis records."
            ) from error

    def _request(self, method: str, endpoint: str, payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.url}/rest/v1/{endpoint}",
            data=body,
            method=method,
            headers={
                "apikey": self.anon_key,
                "Authorization": f"Bearer {self.anon_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
        )
        try:
            with urlopen(request, timeout=10) as response:
                response_body = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise SupabaseRequestError(
                f"Supabase returned HTTP {error.code}: {detail}"
            ) from error
        except URLError as error:
            raise SupabaseRequestError(
                f"Could not connect to Supabase: {error.reason}"
            ) from error
        except TimeoutError as error:
            raise SupabaseRequestError("The Supabase request timed out.") from error

        if not response_body:
            return None
        try:
            return json.loads(response_body)
        except json.JSONDecodeError as error:
            raise SupabaseRequestError(
                "Supabase returned an invalid JSON response."
            ) from error
