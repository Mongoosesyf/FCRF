# Headless demo of "FCRF: Flexible Constructivism Reflection for Long-Horizon Robotic Task Planning with
# Large Language Models" (IROS 2025) in the AlfWorld text environment. CPU only, no language model.
#
#   docker build -t fcrf:demo .
#   docker run --rm --network none fcrf:demo                # 10 to 25 minutes
#   docker run --rm --network none -v "$PWD/out:/out" -e DEMO_OUT=/out \
#       --user "$(id -u):$(id -g)" fcrf:demo                # keep the logs
#
# The paper uses GPT-4o mini (paid API). The demo sends no request: it replays the trajectories recorded in the
# repository, and runs the unchanged upstream loop with scripted answers (docker/scripted_llm.py).
FROM python:3.9-slim-bookworm AS data
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
COPY docker/fetch_data.py docker/example_games.txt /src/
RUN python /src/fetch_data.py /data
# Two files that the FCRF code opens but does not include; they belong to Reflexion (MIT), which it extends.
ARG REFLEXION=218cf0ef1df84b05ce379dd4a8e47f17766733a0
RUN mkdir /reflexion && for f in base_config.yaml reflexion_few_shot_examples.txt; do \
      curl -fsSL --retry 8 --retry-all-errors -o "/reflexion/$f" \
        "https://raw.githubusercontent.com/noahshinn/reflexion/${REFLEXION}/alfworld_runs/$f" || exit 1; done

FROM python:3.9-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends g++ libglib2.0-0 make \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 pillow==10.4.0 filelock fsspec jinja2 networkx requests sympy typing-extensions \
 && pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
# Planner behind TextWorld, compiled here (about 3 minutes).
RUN pip install --no-cache-dir fast-downward-textworld==20.6.4
# alfworld 0.3.5: the last release with the action "put X in/on Y" of the FCRF prompts (0.4 renamed it to "move").
# openai 1.x: requirements.txt pins 0.27.0, which does not have the class openai.OpenAI that utils.py uses.
RUN pip install --no-cache-dir numpy==1.26.4 alfworld==0.3.5 textworld==1.6.2 opencv-python-headless==4.9.0.80 \
      openai==1.61.0 httpx==0.27.2 spacy==3.7.5 tenacity==8.1.0 \
 && pip uninstall -y opencv-python && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==4.9.0.80
ENV ALFWORLD_DATA=/opt/alfworld_data PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY --from=data /data /opt/alfworld_data
RUN mkdir /opt/alfworld_data/logic \
 && cp "$(python -c 'import importlib.util as u; print(u.find_spec("alfworld").submodule_search_locations[0])')"/data/alfred.* \
      /opt/alfworld_data/logic/
COPY --from=data /reflexion /opt/reflexion
COPY . /opt/fcrf
RUN useradd -m planner
WORKDIR /opt/fcrf
USER planner
CMD ["python", "docker/demo.py"]
