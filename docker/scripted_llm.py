"""Scripted answers in place of the paid language model. This tests the FCRF loop, not the method.

- Trial 0: the actor follows the oracle plan in every first game of two; in the others it stops half way and repeats
  its last action. It first writes a "think:" line with the name of the game, which ends up in the trial log.
- Mentor: finds that name in the history that it is given, and answers with the oracle plan.
- Later trials: the actor knows only its own prompt. It executes the last "Plan:" of its memory; without a
  memory it behaves as in trial 0.
"""
import collections
import json
import re
import types

MEMORY = "Your memory for the task below:"
TASK = "Here is the task:"


class ScriptedLLM:
    def __init__(self, plans):
        self.plans = plans          # game name -> list of actions
        self.game, self.index = None, -1
        self.calls = collections.Counter()
        self.facts = collections.Counter()

    def start_game(self, name):
        """Called when the environment is reset (the scripted actor of trial 0 needs to know the game)."""
        self.game, self.index = name, self.index + 1

    def start_trial(self):
        self.index = -1

    def client(self, **_):
        """Stands for openai.OpenAI(base_url=..., api_key=...)."""
        completions = types.SimpleNamespace(create=self.create)
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))

    def create(self, messages, **_):
        prompt = messages[0]["content"]
        text = self.actor(prompt) if prompt.endswith(">") else self.mentor(prompt)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])

    def actor(self, prompt):
        self.calls["actor"] += 1
        before, now = prompt.rsplit(TASK, 1)
        done = [line[2:] for line in now.split("\n") if line.startswith("> ")]
        acts = [a for a in done if not a.startswith("think:")]
        if MEMORY in before:
            plan = before.split(MEMORY, 1)[1].rsplit("Plan:", 1)[1].strip().split(", ")
        else:
            if not done:
                return f"think: this is game {self.game}."
            plan = self.plans[self.game]
            if self.index % 2:
                plan = plan[:max(1, len(plan) // 2)]
        return plan[len(acts)] if len(acts) < len(plan) else plan[-1]

    def mentor(self, prompt):
        kind = prompt.rstrip().rsplit("\n", 1)[1]
        self.calls[kind] += 1
        # The last name: the examples in the prompt contain no such line, the history does.
        game = re.findall(r"think: this is game (\S+)\.\n", prompt)[-1] if "think: this is game" in prompt else None
        if game is None:
            return "no game name in the history"
        if kind == "Failure lesson summarization:":
            pool = prompt.split("Here is the mentor lesson pool:")[1].split("Here is your task type")[0]
            self.facts["lesson prompts with an empty lesson pool"] += not pool.strip()
            return "Follow the whole plan."
        if kind == "Plan:":
            self.facts["plan prompts with 'There is no experience yet.'"] += "There is no experience yet." in prompt
            return "Plan: " + ", ".join(self.plans[game])
        return f"I was in the game: think: this is game {game}.\n"


def load_plans(path):
    """Oracle plans of AlfWorld 0.4.2, with "move X to Y" written as "put X in/on Y" (0.3.5)."""
    plans = json.loads(path.read_text())
    return {name: [re.sub(r"^move (.+) to (.+)$", r"put \1 in/on \2", a) for a in plan] for name, plan in plans.items()}
