"""Build the style-LoRA training set from the chimera tag: each pick's PNG and a caption of its prompt without weights, artist tags or style tags."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from chagama.domain.style_lora.caption import caption, positive  # noqa: E402
from chagama.infrastructure.chimera.client import ChimeraClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="lora:train")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    client = ChimeraClient(ROOT)
    # Only raw renders: a delivered or redrawn picture would teach the outline,
    # backdrop and post-processing as part of the style.
    listing = client.request(
        "GET", f"/api/v1/generations?tag={args.tag.replace(':', '%3A')}&phase=generate&limit=200")
    ids = [item["id"] for item in listing["items"]]
    if listing.get("total", len(ids)) > len(ids):
        raise SystemExit(f"{listing['total']} picks; page through them before training")
    args.out.mkdir(parents=True, exist_ok=True)

    def one(generation_id: str) -> str:
        record = client.request("GET", f"/api/v1/generations/{generation_id}")
        short_id = record["short_id"]
        (args.out / f"{short_id}.png").write_bytes(client.fetch_generation_image(short_id))
        (args.out / f"{short_id}.txt").write_text(caption(positive(record)), encoding="utf-8")
        return short_id

    with ThreadPoolExecutor(6) as pool:
        done = list(pool.map(one, ids))
    print(f"{len(done)} pictures in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
