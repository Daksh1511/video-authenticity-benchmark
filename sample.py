"""Build a paired evaluation from locally permitted DFDC training partitions."""

from pathlib import Path
import json, sys, random, hashlib, concurrent.futures, subprocess

REV = "a8a094fcdf8f10bd03971691d9b0b46445d95692"
BASE = (
    f"https://huggingface.co/datasets/gonnerthetooner/DFDC-extracted-full/resolve/{REV}"
)


def get(path, part, download):
    if path.exists():
        return path
    if not download:
        raise FileNotFoundError(path)
    tmp = path.with_suffix(".partial")
    url = f"{BASE}/dfdc_train_part_{part:02d}/dfdc_train_part_{part}/{path.name}"
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "120", "-o", str(tmp), url],
        check=True,
    )
    tmp.rename(path)
    return path


def main(root, download):
    pairs = []
    for part, n in [(0, 80), (1, 24), (2, 48)]:
        dest = root / str(part)
        dest.mkdir(parents=True, exist_ok=True)
        md = json.loads(get(dest / "metadata.json", part, download).read_text())
        groups = {}
        for name, v in sorted(md.items()):
            if (
                v.get("label") == "FAKE"
                and md.get(v.get("original"), {}).get("label") == "REAL"
            ):
                groups.setdefault(v["original"], []).append(name)
        rng = random.Random(451 + part)
        for source in rng.sample(sorted(groups), n):
            pairs.append((part, source, rng.choice(groups[source])))
    files = [(part, f) for part, src, fake in pairs for f in (src, fake)]
    assert len({f for _, f in files}) == len(files)

    def fetch(item):
        part, name = item
        assert name.isascii() and name.endswith(".mp4") and name[:-4].isalpha()
        path = get(root / str(part) / name, part, download)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        hashes = []
        for i, h in enumerate(pool.map(fetch, files)):
            hashes.append(h)
            if i % 20 == 0:
                print(i, len(files), flush=True)
    assert len(set(hashes)) == len(hashes)
    (root / "pairs.json").write_text(json.dumps(pairs))
    (root / "fingerprints.json").write_text(json.dumps(hashes))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--download" in sys.argv)
