"""List and download AVQA clips from the public Hugging Face mirror.

``list`` records which clips the mirror has, so the planner chooses only from those.
``fetch`` downloads the clips a plan needs and checks each file's size and SHA-256.
The default revision is the one used for the step-9,000 training data.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

REPOSITORY = "juyil/AVQA-videos"
REVISION = "e9538b7abd3dcf018f85c9e431d51f542728c13b"


def list_mirror(repository=REPOSITORY, revision=REVISION):
    """Every MP4 in the mirror with its size and SHA-256. The listing comes in pages."""
    import requests

    url = f"https://huggingface.co/api/datasets/{repository}/tree/{revision}/videos?limit=1000"
    files = []
    while url:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        for item in response.json():
            if item["type"] == "file" and item["path"].endswith(".mp4"):
                files.append(dict(path=item["path"], size=item["size"],
                                  sha256=item.get("lfs", {}).get("oid")))
        url = response.links.get("next", {}).get("url")
    return dict(repository=repository, revision=revision, files=files)


def read_remote(url):
    import requests

    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        yield from response.iter_content(1024 * 1024)


def fetch_clip(item, listing, output, read=read_remote):
    """Download one clip unless a complete copy exists. Returns True if it was downloaded."""
    path = Path(output) / item["path"]
    if path.is_file() and path.stat().st_size == item["size"]:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    url = (f"https://huggingface.co/datasets/{listing['repository']}/resolve/"
           f"{listing['revision']}/{item['path']}")
    temporary = path.with_suffix(".partial")
    digest = hashlib.sha256()
    with temporary.open("wb") as stream:
        for chunk in read(url):
            stream.write(chunk)
            digest.update(chunk)
    if temporary.stat().st_size != item["size"] or (
        item["sha256"] and digest.hexdigest() != item["sha256"]
    ):
        temporary.unlink()
        raise ValueError(f"Downloaded clip does not match the mirror's size or checksum: {path.name}")
    temporary.replace(path)
    return True


def fetch(listing, clips, output, *, workers=4, read=read_remote):
    """Download the named clips (``videos/NAME.mp4``). Returns counts and any failures."""
    by_path = {item["path"]: item for item in listing["files"]}
    missing = sorted(set(clips) - set(by_path))
    if missing:
        raise ValueError(f"{len(missing)} planned clips are not in the mirror, e.g. {missing[0]}")
    result = dict(downloaded=0, reused=0, failed=[])

    def one(name):
        try:
            return name, fetch_clip(by_path[name], listing, output, read), None
        except Exception as error:  # Keep going; report every failed clip at the end.
            return name, False, str(error)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, downloaded, error in pool.map(one, sorted(set(clips))):
            if error:
                result["failed"].append(dict(clip=name, error=error))
            else:
                result["downloaded" if downloaded else "reused"] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Record the clips the mirror has")
    listing.add_argument("--output", type=Path, required=True, help="JSON file to write")
    listing.add_argument("--repository", default=REPOSITORY)
    listing.add_argument("--revision", default=REVISION)
    fetching = commands.add_parser("fetch", help="Download the clips a plan needs")
    fetching.add_argument("--listing", type=Path, required=True, help="File written by 'list'")
    fetching.add_argument("--clips", type=Path, required=True, help="clips.txt from the plan")
    fetching.add_argument("--output", type=Path, required=True,
                          help="Media folder; clips go to its videos/ subfolder")
    fetching.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "list":
        found = list_mirror(args.repository, args.revision)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(found) + "\n")
        size = sum(item["size"] for item in found["files"])
        print(json.dumps(dict(clips=len(found["files"]), gigabytes=round(size / 1e9, 2))))
        return
    found = json.loads(args.listing.read_text())
    clips = args.clips.read_text(encoding="utf-8").split()
    result = fetch(found, clips, args.output, workers=args.workers)
    print(json.dumps(result, indent=2))
    if result["failed"]:
        raise SystemExit(f"{len(result['failed'])} clips failed; run the same command again")


if __name__ == "__main__":
    main()
