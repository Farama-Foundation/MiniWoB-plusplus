# MiniWoB++ documentation

This directory contains the documentation for MiniWoB++.

For more information about how to contribute to the documentation go to our [CONTRIBUTING.md](https://github.com/Farama-Foundation/Celshast/blob/main/CONTRIBUTING.md)

## Build the Documentation

Install the required packages and Gymnasium (or your fork):

```
pip install -r docs/requirements.txt
pip install -e .
```

To generate the environment pages:

```
python docs/_scripts/gen_mds.py
python docs/_scripts/gen_env_list.py
```

To build the documentation once:

```
cd docs
sphinx-build . _build
```

To rebuild the documentation automatically every time a change is made:

```
pip install sphinx-autobuild
cd docs
sphinx-autobuild . _build
```

## Agent and LLM support

The website is also published for LLMs and agents: `docs/_extra/llms.txt` (an index of the documentation, update it when adding or renaming pages) and `docs/_extra/robots.txt` are copied to the site root, `sphinx-sitemap` generates `sitemap.xml`, and the docs workflows build a markdown copy of every page (e.g., `content/basic_usage/` → `content/basic_usage.md`) with:

```
sphinx-build -b markdown -d _build/.doctrees docs _build_md
rsync -a --include='*/' --include='*.md' --exclude='*' --prune-empty-dirs _build_md/ _build/
```
