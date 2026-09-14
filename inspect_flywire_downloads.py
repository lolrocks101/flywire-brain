import os
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("FLYWIRE_API_TOKEN")

if not TOKEN:
    raise SystemExit(
        "ERROR: FLYWIRE_API_TOKEN was not found in .env"
    )

BASE = "https://codex.flywire.ai"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/153.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://codex.flywire.ai/",
}

PRODUCTS = [
    "consolidated_cell_types",
    "connections_princeton",
]

session = requests.Session()
session.headers.update(HEADERS)

print("=" * 70)
print("FLYWIRE FAFB AUTHENTICATED RESOURCE TEST")
print("=" * 70)
print()

for product in PRODUCTS:

    print("-" * 70)
    print(f"Testing data product: {product}")
    print()

    # Codex expects the API token as the api_token query parameter.
    params = {
        "data_product": product,
        "dataset": "fafb",
        "api_token": TOKEN,
    }

    try:
        response = session.get(
            f"{BASE}/api/download_resource",
            params=params,
            timeout=60,
            allow_redirects=True,
        )
    except Exception as e:
        print("REQUEST ERROR:")
        print(repr(e))
        print()
        continue

    print("HTTP status:", response.status_code)
    print("Final URL:", response.url.split("&api_token=")[0])
    print("Content-Type:", response.headers.get("content-type"))
    print("Content-Length:", response.headers.get("content-length"))
    print()

    if response.status_code != 200:
        print("SERVER RESPONSE:")
        print(response.text[:2000])
        print()
        continue

    content_type = response.headers.get("content-type", "").lower()

    if "text/html" in content_type:
        print("ERROR: Server returned HTML instead of data.")
        print(response.text[:1000])
        print()
        continue

    print("SUCCESS: Server returned a non-HTML resource.")
    print()

    output_dir = Path("data") / "flywire_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"{product}.download"

    filename.write_bytes(response.content)

    print("Saved:", filename)
    print("Bytes:", len(response.content))
    print()

print("=" * 70)
print("AUTHENTICATED TEST COMPLETE")
print("=" * 70)