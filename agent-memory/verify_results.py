"""Rebuild both studies from the saved CPU runs. Standard library only."""
import argparse
import base64
import csv
import hashlib
import json
import lzma
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROCEDURE_DIGEST = "70f2f5c84eb7d5ab3e09d83641f976f63de5759083f809935f71ceac7bcc3dc3"
SCORES = {
    "choices-101.csv": "0d7a20e2caf5c05d080074a2bb24d223b7814f20b343eaeedca4c3a8e76be6b9",
    "choices-202.csv": "828887d9a624cd3fae9bbfc90f3bf18a7a52f961b2a5b2618c9fd51a1f5e59a8",
    "choices-303.csv": "6355b539d236dca5ae2aa9c489c47e5c7bb225e64b427dd12bab8164d1a3dec6",
    "compute.csv": "41cbb287f6af7dc65f5f2c2227fcaad9705e76fdc9424c7f4bab15c43127db0a",
    "stress.csv": "1418c1accc8b754af2183acd7a29c5d58b3dfec9151edfc70c9eb0c4d7ca98d5",
}


def require(ok, description):
    if not ok:
        raise ValueError(description)


def restore(name, dest):
    """Trace envelopes contain an XZ-compressed UTF-8 JSON map of path to text."""
    bundle = json.loads((ROOT / name / "traces.json").read_text(encoding="utf-8"))
    compressed = base64.b64decode("".join(bundle["data"]), validate=True)
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    data = decoder.decompress(compressed, max_length=8 << 20)
    require(decoder.eof and not decoder.unused_data, "Truncated or oversized trace bundle")
    require(hashlib.sha256(data).hexdigest() == bundle["sha256"] == PROCEDURE_DIGEST, "Trace digest mismatch")
    files = json.loads(data)
    require(len(files) == bundle["files"], "Missing trace files")
    dest.mkdir(parents=True, exist_ok=False)
    for key, content in files.items():
        path = (dest / key).resolve()
        require(path.is_relative_to(dest) and path.suffix in {".txt", ".csv", ".json", ".jsonl"}, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(content)
    for file, expected in json.loads(files["manifest.json"])["hashes"].items():
        if not file.startswith("weights/"):
            require(Path(file).name == file, file)
            require(hashlib.sha256((ROOT / name / file).read_bytes()).hexdigest() == expected, file)
    print(f"Verified {name} ({len(files)} source records and log files)", flush=True)


def sleep_inputs(dest):
    """Reconstruct report inputs using public synthetic probes and numeric decisions."""
    lab = ROOT / "sleep-lab"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(lab))
    from corpus import file_text, probes, records, retrieve
    sys.path.pop(0)

    def scores(name):
        path = lab / "scores" / name
        data = path.read_text(encoding="ascii")
        require(hashlib.sha256(data.encode("ascii")).hexdigest() == SCORES[name], name)
        return csv.DictReader(data.splitlines())

    seeds = (101, 202, 303)
    arms = ("base", "files", "weights", "both")
    dest.mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps({"seeds": seeds}))
    timings = {(int(t["seed"]), int(t["day"])): t for t in scores("compute.csv")}
    jobs = {}
    count = 0
    for seed in seeds:
        choices = {(int(r["day"]), int(r["probe"])): r for r in scores(f"choices-{seed}.csv")}
        for day in range(1, 8):
            folder = dest / f"seed-{seed}" / f"night-{day}"
            folder.mkdir(parents=True)
            t = timings.pop((seed, day))
            stats = dict(seconds=float(t["total_s"]), peak_rss_mib=float(t["peak_mib"]),
                         train={"seconds": float(t["training_s"])},
                         arms={a: {"seconds": float(t[a + "_s"])} for a in arms})
            (folder / "stats.json").write_text(json.dumps(stats))
            entries, withheld = records(seed, day)
            notes = {key: file_text(key, item["city"]) for key, item in entries.items()}
            with (folder / "predictions.jsonl").open("x", encoding="utf-8") as f:
                for i, q in enumerate(probes(seed, day, entries, withheld)):
                    row = choices.pop((day, i))
                    if q["kind"] == "job":
                        jobs[seed, day, i] = q
                    for arm in arms:
                        pred = q["choices"][int(row[arm + "_choice"])]
                        prob = float(row[arm + "_p"])
                        tokens = int(row[arm + "_tokens"])
                        require(0 <= prob <= 1 and tokens > 0, "Invalid score")
                        evidence = retrieve(q["prompt"], notes) if arm in ("files", "both") else ""
                        result = dict(q, seed=seed, day=day, arm=arm, pred=pred, prob=prob,
                                      tokens=tokens, evidence=evidence, correct=pred == q["answer"],
                                      old_choice=pred == q["stale"] if q["stale"] else None)
                        print(json.dumps(result), file=f)
                        count += 1
        require(not choices, "Extra probes")
    require(not timings and count == 5376, "Main decision count mismatch")

    with (dest / "stress.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test", "arm", "position", "correct", "stale"])
        n = 0
        for r in scores("stress.csv"):
            q = jobs[int(r["seed"]), int(r["day"]), int(r["probe"])]
            pos = int(r["position"])
            require(pos in range(4) and (pos or (q["stale"] and q["age"] == 0)), "Wrong revision")
            require((r["weights"] == "4") == bool(pos), "Unexpected comparison")
            for arm in (("files", "both") if pos else ("files", "both", "weights")):
                pred = q["choices"][int(r[arm])]
                writer.writerow(["clutter" if pos else "before", arm, pos or "",
                                 int(pred == q["answer"]), int(pred == q["stale"]) if q["stale"] else ""])
                n += 1
        require(n == 612, "Follow-up decision count mismatch")
    print(f"Verified sleep-lab ({count} main and {n} follow-up decisions)", flush=True)


def run(name, script, *args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", script, *args], cwd=ROOT / name, check=True)


def rebuild(root):
    for name in ("sleep-lab", "procedure-lab"):
        dest = root / name
        if name == "sleep-lab":
            sleep_inputs(dest)
            run(name, "report.py", "--out", dest)
            tables = dest
        else:
            restore(name, dest)
            run(name, "analyze.py", "--out", dest)
            run(name, "render.py", "--out", dest, "--html", dest / "Procedure_Study.html")
            tables = dest / "tables"
        for saved in (ROOT / name / "tables").iterdir():
            if saved.suffix in (".csv", ".md"):
                require(saved.read_text(encoding="utf-8") == (tables / saved.name).read_text(encoding="utf-8"),
                        f"Published table differs from recalculation: {saved}")
        print(f"{name} published tables match the saved run.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep the scoring inputs and regenerated reports in a new directory")
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("Run without optimization so that the analysis assertions remain active.")
    if args.out:
        root = args.out.resolve()
        root.mkdir(exist_ok=False, parents=True)
        rebuild(root)
    else:
        with tempfile.TemporaryDirectory() as work:
            rebuild(Path(work).resolve())
