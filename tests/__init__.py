"""Inference-stack regression tests.

Every test runs against a temporary XDG cache and local fixture repositories: no network,
no GPU, no production cache directory and nothing that touches a running service.
Run them with:  .venv/bin/python -m unittest discover -s tests -t .
"""
