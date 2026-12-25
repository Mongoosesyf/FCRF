"""Replay the trajectories recorded in the FCRF repository in AlfWorld and compare every observation.

The recorded texts are the examples in constructivism_prompts/ and prompts/alfworld_3prompts.json. They name no
game, so --search looks for games with the same rooms and task words, and writes docker/recorded_games.json.
"""
import collections
import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile

from games import DATA, cache_translation, clean, open_games, start_text

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
FOUND = HERE / "recorded_games.json"
START = re.compile(r"^(You are in the middle of a room\. .*)\n(Your task is to: .*)$", re.M)


def parse(name, text):
    """Split a prompt text into trajectories: start, task, [(action, observation)], status."""
    starts = list(START.finditer(text))
    for n, match in enumerate(starts):
        body = text[match.end():starts[n + 1].start() if n + 1 < len(starts) else len(text)]
        status = re.search(r"^STATUS: (\w+)", body, re.M)
        steps, action, seen = [], None, []
        for line in (body[:status.start()] if status else body).split("\n"):
            if line.startswith(">"):
                if action is not None:
                    steps.append((action, "\n".join(seen).strip()))
                action, seen = line[1:].strip(), []
            else:
                seen.append(line)
        if action is not None:
            steps.append((action, "\n".join(seen).strip()))
        yield {"name": f"{name}#{n}", "start": match[1], "task": match[2], "steps": steps,
               "status": status[1] if status else None}


def recorded():
    folder = ROOT / "constructivism_prompts"
    for name in ("lesson_examples.txt", "my_lesson_prompt.txt", "plan_examples.txt"):
        yield from parse(name, (folder / name).read_text())
    for key, text in json.loads((folder / "my_experience_prompt.json").read_text()).items():
        yield from parse("experience/" + key, text)
    for key, text in json.loads((ROOT / "prompts" / "alfworld_3prompts.json").read_text()).items():
        if key.startswith("react_"):
            yield from parse(key, text)


def replay(env, item):
    """Run the recorded actions. Returns (equal, compared, won, differences)."""
    env.reset()
    equal, compared, won, diffs = 0, 0, False, []
    for action, seen in item["steps"]:
        ob, _, _, info = env.step([action])
        won = won or bool(info["won"][0])
        if action.startswith("think:"):
            continue  # the agent loop, not the game, answers "OK."
        compared += 1
        got = clean(ob[0]).strip()
        if got == seen:
            equal += 1
        else:
            diffs.append((action, seen, got))
    return equal, compared, won, diffs


def same_room(path, start):
    """Compare the number of receptacles of each type without loading the game."""
    listed = collections.Counter(re.findall(r"\ba ([a-z]+) \d+", start.split("you see", 1)[1]))
    names = re.findall(r"^\s*(\S+) - receptacle", json.loads(path.read_text())["pddl_problem"], re.M)
    count = collections.Counter(n.split("_bar_")[0].lower() for n in names)
    return all(count[k] == v for k, v in listed.items() if k not in ("sinkbasin", "bathtubbasin"))


def search(items):
    """For each start text, the game that reproduces most of the recorded observations."""
    games = sorted(p for p in DATA.glob("json_2.1.1/*/*/*/game.tw-pddl")
                   if json.loads(p.read_text()).get("solvable") and "movable" not in str(p) and "Sliced" not in str(p))
    print(f"[search] {len(games)} games")
    result = {}
    for item in items:
        words = set(re.findall(r"[a-z]+", item["task"].lower()))
        cands = [p for p in games if {w.lower() for w in p.parts[-3].split("-")[1:-1] if w != "None"} <= words
                 and same_room(p, item["start"])]
        best = None
        for path in cands:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                env = open_games([path])
                text = start_text(env.reset()[0])
                same = text.split("\n")[0].strip() == item["start"].strip()
                score = replay(env, item) if same else None
                env.close()
            if same:
                key = (score[0], text.split("\n")[1].strip() == item["task"].strip())
                if best is None or key > best[0]:
                    best = (key, str(path.relative_to(DATA)))
        result[item["name"]] = best[1] if best else None
        print("[search]", item["name"], len(cands), "candidates ->", best, flush=True)
    out = pathlib.Path(os.environ.get("DEMO_OUT", str(HERE))) / "recorded_games.json"
    out.write_text(json.dumps(result, indent=1) + "\n")


def video(env):
    """The action lists for the authors' video: partly edited by hand, so only the final state is compared."""
    env.reset()
    for item in json.loads((HERE / "video_trajectories.json").read_text())["trajectories"]:
        env.reset()
        won, rejected = False, 0
        for action in item["actions"]:
            ob, _, _, info = env.step([action])
            won = won or bool(info["won"][0])
            rejected += ob[0].strip() == "Nothing happens."
        print(f"[replay] video list '{item['label']}': label {item['status']}, game {'OK' if won else 'FAIL'}, "
              f"{rejected} of {len(item['actions'])} actions had no effect")


def with_fridge_steps(items):
    """lesson_examples.txt#1 plans to check the fridge first, but shows no such step. Put back the two steps that the
    failed trial of the same example (#0) has there. For information only: it does not count for the criteria."""
    failed, solved = items["lesson_examples.txt#0"]["steps"], items["lesson_examples.txt#1"]["steps"]
    steps = [step for step in failed if step[0] in ("go to fridge 1", "open fridge 1")]
    first = next(n for n, step in enumerate(solved) if not step[0].startswith("think:"))
    return {"steps": solved[:first] + steps + solved[first:]}


def main():
    """Returns the two criteria: observations equal, final status equal."""
    items = list(recorded())
    if "--search" in sys.argv:
        with tempfile.TemporaryDirectory() as folder:
            cache_translation(folder)
            search(items)
        return True, True
    found = json.loads(FOUND.read_text())
    total = collections.Counter()
    for item in items:
        game = found.get(item["name"])
        total["trajectories"] += 1
        if game is None:
            print(f"[replay] {item['name']}: no public game with this start ({item['task']})")
            continue
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            env = open_games([DATA / game])
            equal, compared, won, diffs = replay(env, item)
        total["found"] += 1
        total["equal"] += equal
        total["compared"] += compared
        status = "OK" if won else "FAIL"
        if item["status"]:
            total["status"] += 1
            total["status_same"] += status == item["status"]
        print(f"[replay] {item['name']}: {equal}/{compared} observations equal; game {status}, "
              f"recorded {item['status'] or '-'} ({item['task'][17:]})")
        for action, seen, got in diffs:
            print(f"           > {action}\n             recorded: {seen!r}\n             game:     {got!r}")
        if item["name"] == "lesson_examples.txt#1":
            with contextlib.redirect_stderr(io.StringIO()):
                equal, compared, won, diffs = replay(env, with_fridge_steps({i["name"]: i for i in items}))
            print(f"[replay]   the same with 'go to fridge 1' and 'open fridge 1' put back: {equal}/{compared} "
                  f"observations equal; game {'OK' if won else 'FAIL'} (information only)")
            for action, seen, got in diffs:
                print(f"           > {action}\n             recorded: {seen!r}\n             game:     {got!r}")
        if item["name"] == "lesson_examples.txt#2":
            with contextlib.redirect_stderr(io.StringIO()):
                video(env)
        env.close()
    share = total["equal"] / max(total["compared"], 1)
    same_text = share >= 0.9
    same_status = total["status"] > 0 and total["status_same"] == total["status"]
    print(f"[replay] {total['found']} of {total['trajectories']} trajectories found in the public games")
    print(f"[replay] criterion 1a, at least 90 % of the observations equal: {total['equal']}/{total['compared']} "
          f"({100 * share:.1f} %) -> {'met' if same_text else 'NOT met'}")
    print(f"[replay] criterion 1b, every final status equal: {total['status_same']}/{total['status']} "
          f"-> {'met' if same_status else 'NOT met'}")
    return same_text, same_status


if __name__ == "__main__":
    met = main()
    sys.exit(0 if (all(met) if os.environ.get("STRICT") == "1" else met[0]) else 1)
