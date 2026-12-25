"""Helpers around the AlfWorld text environment."""
import hashlib
import os
import pathlib
import pickle

import fast_downward
import yaml
from alfworld.agents.environment import AlfredTWEnv

DATA = pathlib.Path(os.environ["ALFWORLD_DATA"])
REFLEXION = pathlib.Path(os.environ.get("REFLEXION_FILES", "/opt/reflexion"))


def open_games(paths):
    """One environment that serves the given game files in order."""
    config = yaml.safe_load((REFLEXION / "base_config.yaml").read_text())
    config["dataset"]["eval_ood_data_path"] = "$ALFWORLD_DATA/none"  # do not read the whole split: the list is set below
    env = AlfredTWEnv(config, train_eval="eval_out_of_distribution")
    env.game_files = [str(p) for p in paths]
    env.num_games = len(env.game_files)
    return env.init_env(batch_size=1)


def start_text(ob):
    """The start observation in the form used by the FCRF prompts."""
    return "\n".join(ob[0].split("\n\n")[1:])


def clean(ob):
    """The same change of the arrival message as process_ob() in alfworld_trial.py."""
    return ob[ob.find(". ") + 2:] if ob.startswith("You arrive at loc ") else ob


def cache_translation(folder):
    """Keep the result of the PDDL translation (about 5 s per game, repeated at every reset) on disk.

    The function gives the same output for the same text. Each caller gets its own copy.
    """
    translate = fast_downward.pddl2sas

    def cached(domain, problem, verbose=False, optimize=False):
        key = hashlib.sha256(repr((domain, problem, optimize)).encode()).hexdigest()
        path = pathlib.Path(folder) / key
        if not path.exists():
            path.write_bytes(pickle.dumps(translate(domain, problem, verbose=verbose, optimize=optimize)))
        return pickle.loads(path.read_bytes())  # written just above by this process
    fast_downward.pddl2sas = cached
