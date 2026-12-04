"""List and download AVQA clips and annotations from the public Hugging Face mirror.

``annotations`` downloads the official question files (identical to the AVQA authors' copies).
``list`` records which clips the mirror has, so the planner chooses only from those.
``fetch`` downloads the clips a plan needs and checks each file's size and SHA-256.
The default revision is the one used for the step-9,000 training data. Only the Python
standard library is needed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

REPOSITORY = "juyil/AVQA-videos"
REVISION = "e9538b7abd3dcf018f85c9e431d51f542728c13b"
ANNOTATIONS = {
    "train_qa.json": "55ec202636c3e25f279995eb68ddd14264004cbe0d042d1f559b03662a8575ee",
    "val_qa.json": "304acac38a254b4dc64b2e07b5202854ff22604d968585777f026010fc0be5bc",
}


def open_url(url, attempts=8, wait=time.sleep):
    """Open a URL, waiting and retrying when the server limits the request rate or is busy."""
    request = urllib.request.Request(url, headers={"User-Agent": "d2-omni-av-dataset"})
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt + 1 == attempts:
                raise
            # Hugging Face allows 3,000 file requests per five minutes and reports the seconds
            # until the limit resets. Without that information, wait longer each time.
            asked = error.headers.get("Retry-After", "")
            reset = re.search(r"\bt=(\d+)", error.headers.get("RateLimit", ""))
            seconds = (int(asked) if asked.isdigit() else int(reset.group(1)) if reset
                       else 15 * 2**attempt)
            wait(min(300, seconds + 1))


def list_mirror(repository=REPOSITORY, revision=REVISION):
    """Every MP4 in the mirror with its size and SHA-256. The listing comes in pages."""
    url = f"https://huggingface.co/api/datasets/{repository}/tree/{revision}/videos?limit=1000"
    files = []
    while url:
        with open_url(url) as response:
            items = json.load(response)
            following = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link") or "")
        for item in items:
            if item["type"] == "file" and item["path"].endswith(".mp4"):
                files.append(dict(path=item["path"], size=item["size"],
                                  sha256=item.get("lfs", {}).get("oid")))
        url = following.group(1) if following else None
    return dict(repository=repository, revision=revision, files=files)


def read_remote(url):
    with open_url(url) as response:
        while chunk := response.read(1024 * 1024):
            yield chunk


def fetch_annotations(output, repository=REPOSITORY, revision=REVISION, read=read_remote):
    """Download the official train and test question files and check their SHA-256."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in ANNOTATIONS.items():
        path = output / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{name}"
        content = b"".join(read(url))
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"{name} differs from the official AVQA annotation file")
        path.write_bytes(content)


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
    questions = commands.add_parser("annotations", help="Download the official question files")
    questions.add_argument("--output", type=Path, required=True, help="Folder to write them to")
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
    if args.command == "annotations":
        fetch_annotations(args.output)
        print(json.dumps(dict(annotations=sorted(ANNOTATIONS), folder=str(args.output))))
        return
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
