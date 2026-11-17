"""
Download the public datasets used for the Nov 23 milestone, with checksum verification.

    sabes  : O'Doherty, Cardoso, Makin & Sabes, "Nonhuman Primate Reaching with Multichannel
             Sensorimotor Cortex Electrophysiology", Zenodo record 3854034 (37 Indy + 10 Loco
             sorted-spike .mat files + refh_results.csv, ~24 GB). Verified with Zenodo's md5.
    perich : Perich, Miller et al., "Long-term recordings of motor and premotor cortical spiking
             activity during reaching in monkeys", DANDI 000688, version pinned below
             (111 NWB files, subjects C/M/T/J, ~13 GB). Verified with DANDI's sha256 digest.

Standard library only, so it runs with any Python on a login or data-transfer node. Files are
written to ``<name>.part`` and renamed only after the checksum matches; reruns skip files whose
size already matches (add --verify-existing to re-hash them).

    python scripts/fetch/fetch_public.py sabes  --dest $SCRATCH/cpic-data/real_data/M1
    python scripts/fetch/fetch_public.py perich --dest $SCRATCH/cpic-data/dandi/000688
    python scripts/fetch/fetch_public.py sabes  --dest ... --only indy_20160915_01.mat --dry-run
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ZENODO_RECORD = "3854034"
DANDISET = "000688"
DANDI_VERSION = "0.250122.1735"
DANDI_API = "https://api.dandiarchive.org/api"
USER_AGENT = "cpic-dev-fetch/1.0"
CHUNK = 8 * 1024 * 1024


def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def sabes_manifest():
    record = get_json(f"https://zenodo.org/api/records/{ZENODO_RECORD}")
    manifest = []
    for f in record["files"]:
        algo, digest = f["checksum"].split(":")
        manifest.append({"path": f["key"], "size": int(f["size"]), "url": f["links"]["self"],
                         "algo": algo, "digest": digest})
    return sorted(manifest, key=lambda m: m["path"])


def perich_manifest():
    url = f"{DANDI_API}/dandisets/{DANDISET}/versions/{DANDI_VERSION}/assets/?page_size=200"
    manifest = []
    while url:
        page = get_json(url)
        for asset in page["results"]:
            meta = get_json(f"{DANDI_API}/dandisets/{DANDISET}/versions/{DANDI_VERSION}"
                            f"/assets/{asset['asset_id']}/")
            digest = meta.get("digest", {}).get("dandi:sha2-256")
            manifest.append({"path": asset["path"], "size": int(asset["size"]),
                             "url": f"{DANDI_API}/assets/{asset['asset_id']}/download/",
                             "algo": "sha256" if digest else None, "digest": digest})
        url = page.get("next")
    return sorted(manifest, key=lambda m: m["path"])


def file_digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, entry):
    if path.stat().st_size != entry["size"]:
        return False
    return entry["algo"] is None or file_digest(path, entry["algo"]) == entry["digest"]


def download(entry, dest, verify_existing=False):
    target = dest / entry["path"]
    if target.exists() and target.stat().st_size == entry["size"]:
        if not verify_existing or verified(target, entry):
            return "skipped"
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    h = hashlib.new(entry["algo"]) if entry["algo"] else None
    request = urllib.request.Request(entry["url"], headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
        for block in iter(lambda: response.read(CHUNK), b""):
            out.write(block)
            if h is not None:
                h.update(block)
    if part.stat().st_size != entry["size"]:
        raise IOError(f"{entry['path']}: size {part.stat().st_size} != expected {entry['size']}")
    if h is not None and h.hexdigest() != entry["digest"]:
        raise IOError(f"{entry['path']}: {entry['algo']} mismatch")
    part.rename(target)
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["sabes", "perich"])
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--only", nargs="*", help="restrict to these file paths")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()

    manifest = sabes_manifest() if args.dataset == "sabes" else perich_manifest()
    if args.only:
        manifest = [m for m in manifest if m["path"] in set(args.only)]
    total_gb = sum(m["size"] for m in manifest) / 1e9
    print(f"{args.dataset}: {len(manifest)} files, {total_gb:.2f} GB -> {args.dest}", flush=True)
    args.dest.mkdir(parents=True, exist_ok=True)
    (args.dest / f"MANIFEST_{args.dataset}.json").write_text(json.dumps(manifest, indent=1))
    if args.dry_run:
        for m in manifest:
            print(f"  {m['path']}  {m['size'] / 1e6:.1f} MB")
        return
    failures = []
    for i, entry in enumerate(manifest, 1):
        t0 = time.perf_counter()
        try:
            status = download(entry, args.dest, args.verify_existing)
        except Exception as error:  # keep going; report every failure at the end
            status = f"FAILED ({error})"
            failures.append(entry["path"])
        print(f"[{i}/{len(manifest)}] {entry['path']}: {status} ({time.perf_counter() - t0:.0f} s)", flush=True)
    if failures:
        print(f"{len(failures)} failed: {failures}", file=sys.stderr)
        sys.exit(1)
    print("all files present and verified", flush=True)


if __name__ == "__main__":
    main()
