"""Download the public AlfWorld 2.1.1 games (as alfworld 0.3.5 does) and keep the parts that the demo uses.

usage: fetch_data.py <output folder> [--all]

Default: the 134 unseen test games, plus the training games listed in docker/example_games.txt.
--all keeps every game (about 2 GB unpacked); docker/replay_recorded.py --search needs it.
The oracle plans come from the later AlfWorld 0.4.2 game files, which store a walkthrough for each game.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import zipfile

URL = "https://github.com/alfworld/alfworld/releases/download/"
FILES = {
    "0.2.2/json_2.1.1_json.zip": "25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc",
    "0.2.2/json_2.1.1_tw-pddl.zip": "d376c4bbb097c068528a2a9805e358e4cd14bc75c4d68a24e5141aebd234ef67",
    "0.4.2/json_2.1.3_tw-pddl.zip": "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf",
}


def main():
    out = pathlib.Path(sys.argv[1])
    keep_all = "--all" in sys.argv
    listed = pathlib.Path(__file__).with_name("example_games.txt")
    wanted = tuple(listed.read_text().split()) if listed.exists() else ()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name, digest in FILES.items():
            path = pathlib.Path(tmp) / pathlib.Path(name).name
            subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-C", "-",
                            "-o", str(path), URL + name], check=True)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                sys.exit("wrong checksum: " + name)
            with zipfile.ZipFile(path) as archive:
                if "2.1.3" in name:
                    plans = {}
                    for item in archive.namelist():
                        if "/valid_unseen/" in item and item.endswith("game.tw-pddl"):
                            plan = json.loads(archive.read(item))["walkthrough"]
                            plans["/".join(item.split("/")[-3:-1])] = plan
                    (out / "oracle_plans.json").write_text(json.dumps(plans, indent=1))
                    continue
                for item in archive.namelist():
                    if keep_all or "/valid_unseen/" in item or any(w in item for w in wanted):
                        archive.extract(item, out)


if __name__ == "__main__":
    main()
