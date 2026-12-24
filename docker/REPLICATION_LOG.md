---
venue: IROS
year: 2025
repo: Mongoosesyf__FCRF
url: https://github.com/Mongoosesyf/FCRF
commit: d351f59
paper: "FCRF: Flexible Constructivism Reflection for Long-Horizon Robotic Task Planning with Large Language Models"
languages: Python
ros: none
upstream_docker: none
replication_files: "Dockerfile, .dockerignore, docker/ (demo.py, replay_recorded.py, scripted_llm.py, games.py, fetch_data.py, example_games.txt, recorded_games.json, video_trajectories.json)"
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: "downloaded: public AlfWorld 2.1.1 games (117 MB) and oracle plans from the 0.4.2 game files (37 MB); recorded trajectories bundled in the repository"
demo: "Replays the trajectories recorded in the prompt files in AlfWorld, then runs the unchanged trial and reflection loop on the 134 unseen games with scripted answers in place of the paid LLM"
run_command: "docker build -t fcrf:demo . && docker run --rm --network none fcrf:demo"
result: partial
result_detail: "GPT-4o mini (paid) not used, no success rate of the paper reproduced. Replay: 465/485 recorded observations equal (95.9 %), final status 18/19, so the criterion written beforehand FAILS (one example marked OK never opens the fridge). Loop with scripted answers: 67/134 after trial 0, 134/134 after trial 1 with memory, 67/134 without"
fixes: "two missing files taken from Reflexion; AlfWorld 0.3.5 instead of the current one (action renamed, class moved); openai 1.61 instead of the pinned 0.27.0; trial 0 started from outside because main.py stops there with --use_memory; TextWorld translation cached"
image_size: 1.73 GB
build_minutes: 9
work_minutes: 105
date: "2026-12-24"
---

## Reviewer note (2026-12-24)

Checked again before the pull request, with a new clone and a new build on another computer (two CPU cores, no network).

- **Same results.** 465 of 485 observations equal, final status 18 of 19, loop 67, 134, 134 of 134 with memory and
  67, 67, 67 without. The whole demo took 623 s here (1458 s below).
- **The example that never opens the fridge** is most likely shortened on purpose. It says "I can start by checking the
  fridge 1", and the next action is already `go to garbagecan 1`. With the two steps of the failed trial of the same
  example put back (`go to fridge 1`, `open fridge 1`), 8 of 8 observations are equal and the game is solved. The demo
  now prints this too. It is not an error of the method, and AlfWorld is not the cause.
- **Version.** The authors give AlfWorld 0.3.5 and Python 3.9.20 in issue #1. The image has AlfWorld 0.3.5 and Python 3.9 too.
- **`run_reflexion.sh`.** The command stops because `main.py` reflects before the first trial. With
  `if args.use_memory and trial_idx > 0:` in line 112, the command runs from trial 0 (three trials, scripted answers)
  and gives the same 67, 134, 134.
- **openai.** With 0.27.0, `utils.py` stops with `module 'openai' has no attribute 'OpenAI'`. With 1.61.0, both request
  functions work against a small local server that imitates the interface. No request was sent to a real model.
- **Settings of the released code.** There is no flag for the parts described in Limitations, only commented lines in
  `flexible_update_memory()`: 387-389 (update of the lesson pool), 402 (choice by difficulty) and 417-422 (experience).
  `update_memory()`, which `main.py` calls just before, does use experience, lesson and plan. The comment "lesson pool ablation" in
  line 423 suggests that the file was saved during an ablation. We do not know which settings belong to Table I.
- **Demo.** The first version ended with `RESULT: FAIL` because of the fridge example. It now prints each criterion, with
  the same limits. The exit code covers the working parts (1a and 2); `STRICT=1` asks for all.

## Summary

FCRF lets a language model solve household tasks in the AlfWorld text environment. After a failed trial, a second model
(the Mentor) writes a reflection made of valuable experience, a failure lesson and a new plan. The amount of
reflection depends on the difficulty of the task. The paper uses GPT-4o mini, a paid service, which was not used here.
The repository has no logs of the paper's runs. What ran instead:

- **A. Replay of recorded trajectories.** The prompt files contain 38 AlfWorld trajectories. All were
  found among the public games, and 465 of 485 observations are identical. The final status agrees for 18 of 19.
  The other one, an example of a *successful* trial, does not solve its game. So the criterion **fails**.
- **B. Loop with scripted answers.** The upstream loop and prompts run on all 134 test games with answers written by a
  script that knows the solution. This shows that a reflection reaches the next trial. It says nothing about the
  quality of the method.

The paper's success rates were not reproduced, and the result is **partial**. In the released code, two
parts of the method are commented out (see Limitations and the reviewer note), so we may not have the settings of the paper.

## Repository

- `main.py`, `alfworld_trial.py`, `env_history.py`: trials over the games, extended from Reflexion.
- `generate_reflections.py`: prompts of the Mentor. `utils.py`: requests to OpenRouter.
- `constructivism_prompts/`, `prompts/`: examples. Those of ReAct are in `prompts/`.
- Missing: `base_config.yaml` and `reflexion_few_shot_examples.txt`, which the code opens (both are in Reflexion),
  `reflexion_with_exp_few_shot_examples.txt` (used only by a function that is not called), logs, the metrics of Tables II
  and III, and the robot experiment. No licence, no tests.
- The history has one more source: `alfworld_trial_video.py`, deleted, with six action lists for the video.

## Steps

1. **Target.** Table I of the paper (PDF on the authors' project page): 91.0 % of 134 games after five trials. It needs the paid model.
2. **Criterion, written before the first run.** (1) Replay: at least 90 % of the observations equal, and every
   trajectory with a recorded status ends with the same status. (2) Loop: with memory 134/134 after trial 1; without memory
   no change after trial 0. The video lists are only reported.
3. **Versions.** The README points to AlfWorld without a version (the authors name 0.3.5 and Python 3.9.20 in issue #1, which we
   found later). The current 0.4.2 fails: `module
   'alfworld.agents.environment' has no attribute 'AlfredTWEnv'`. Since 0.4 the action `put X in/on Y` of all the prompts is
   also called `move X to Y`. Version 0.3.5 has both. `requirements.txt` pins openai 0.27.0, which fails with
   `module 'openai' has no attribute 'OpenAI'`, the class that `utils.py` uses.
4. **Image.** Several builds were needed, because some packages have no wheel for Python 3.9 (they are now pinned).
5. **Finding the games.** The recorded texts do not name their game. `replay_recorded.py --search` takes the games with the same objects and
   the same start text (2 to 8 candidates) and keeps the one with most equal observations. This choice favours a
   high share of equal observations. It does not use the final status.
6. **Speed.** Each reset translates the game twice (about 6 s). The demo keeps the translation on disk.
7. **Loop.** The command of `run_reflexion.sh` stops at once: `No such file or directory: 'reflexion_run_logs/trial_-1.log'`
   (`main.py:104-117` reflects before the first trial). A run of trial 0 alone cannot be resumed either, because `main.py` writes the results of a trial only
   when the next one starts. So the demo calls `run_trial()` for trial 0, saves its result, and lets
   `main.py` resume at trial 1. The upstream files are unchanged.
8. **Runs.** One full run (load 7 to 10 on 8 threads), and the replay part a second time with the same output.

## Result

```
[replay] lesson_examples.txt#1: 4/6 observations equal; game FAIL, recorded OK (heat some apple and put it in fridge.)
[replay] lesson_examples.txt#3: 10/10 observations equal; game OK, recorded OK (find two peppershaker and put them in drawer.)
[replay] 38 of 38 trajectories found in the public games; 465/485 observations equal (95.9 %); final status equal 18/19 -> NOT met
[loop] without memory: solved after trials 0, 1, 2: [67, 67, 67] of 134
[loop] with memory: solved after trials 0, 1, 2: [67, 134, 134] of 134
[loop]   lesson prompts with an empty lesson pool: 134
[loop]   plan prompts with 'There is no experience yet.': 67
[loop] with memory all solved after trial 1, without memory no change -> met
[demo] 1458 s
[demo] RESULT: FAIL (no language model: recorded trajectories and scripted answers; not the paper's success rates)
```

| Item | Paper | Ours | Met |
| --- | --- | --- | --- |
| Success rate, 134 games, GPT-4o mini | 91.0 % (FCRF), 83.5 % (Reflexion) | not run | - |
| 1a. Recorded observations equal | - | 465/485 (95.9 %) | yes |
| 1b. Recorded final status equal | - | 18/19 | **no** |
| 2. Loop with scripted answers | - | 67, 134, 134 with memory; 67, 67, 67 without | yes |

**The example that fails.** `lesson_examples.txt` shows a failed and a successful trial of "heat some apple and put it in fridge". In the
successful one the fridge is already open on arrival, although the trial never opened it. In the game it is closed
and the last action has no effect. With `open fridge 1` added before the last action, the game is solved. The example is probably
shortened from a longer trial, see the reviewer note. The failed peppershaker trial has the same kind of step with a drawer.

**Where the 20 different observations are.** Fourteen are in seven of the 18 ReAct examples of `prompts/`, five in three of the four
trials of `lesson_examples.txt`, and one in `heat_1`. The last is not a real difference: that example has no `STATUS` line, so
our parser read the text after it as part of the last observation.

**Video lists.** Five of the six end as labelled. The last one, FCRF with both shakers in the same drawer, is marked as a
success but fails: it takes `peppershaker 5`, which is not there. The lists are edited for the video and are not logs.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Mongoosesyf__FCRF.git
cd Mongoosesyf__FCRF
docker build -t fcrf:demo .
# No language model, no network, CPU only, about 25 minutes. It ends with RESULT: FAIL, see above (the demo of this pull request does not, see the reviewer note).
docker run --rm --network none fcrf:demo
# Keep prompts, logs and reflections in out/
mkdir -p out
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/out" -e DEMO_OUT=/out fcrf:demo
# Only the replay
docker run --rm --network none fcrf:demo python docker/replay_recorded.py
```

To search the games again, get all of them with `python docker/fetch_data.py <data> --all`, copy AlfWorld's `logic/` files there, and
run `replay_recorded.py --search` with `ALFWORLD_DATA=<data>`.

## Limitations / notes

- In part B the script knows the solution of each game. Half of the games fail in trial 0 because the script stops half way.
  The numbers 67 and 134 come from this design.
- A small local model was not tried: in earlier replications of language-model planners such models solved almost nothing.
- **Released code and paper** (we ask the authors which settings they used):
  - The choice between simple and deep reflection, the "flexible" part, is computed (`simple_rfl_num`) but its use is commented out
    (`generate_reflections.py:402`). All tasks get the same reflection.
  - `flexible_update_memory()` replaces the experience by the fixed text "There is no experience yet." (line 424), as in the
    paper's "w/o Experience" ablation. `main.py:114-117` calls it after `update_memory()`, so each failure adds two
    reflections, one with experience and one without.
  - The lesson pool file is empty and the update is commented out (line 389), so all 134 lesson prompts had an empty pool. An empty file at the start is what the paper describes.
- **Examples from the test set.** The reflection prompts contain trajectories of 13 of the 134 test games, with the recorded
  positions of objects, and `plan_examples.txt` gives the plan that solves one of them. The ReAct examples use
  training games only. The effect on the success rates was not measured.
- **Table I of the paper.** The total of a method must lie between its lowest and highest task type. For Planning-Only the total is 68.6 %, but the
  highest type is 66.6 %. Weighted with the numbers of test games (24, 31, 23, 21, 18, 17), the types give 50.0, 82.3,
  81.7 and 89.1 %, against totals of 68.6, 82.8, 83.5 and 91.0 %. Most per-type values are also not possible fractions of
  these numbers of games. We probably miss how the totals were computed.
