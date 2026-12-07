"""Launch a configured Basalt model through bin/basalt serve."""
import os
from urllib.parse import urlsplit

from local_ai.router.config import load_config

from ..base import cached_file
from . import engine, serve_python


def engine_args(model, path: str) -> list[str]:
    """The bin/basalt serve command line for a cached pack.

    The model options map to the engine's own flags: ``kv`` and ``ple-io`` to
    engine flags, ``vision`` to a server option, and ``parallel`` to the slot
    count.  Everything else the server needs — the pack, the alias the API
    reports, the listen address — is set here and reserved against duplicates.
    """
    u = urlsplit(model.base_url)
    args = [
        str(engine()), "serve", path,
        "--python", str(serve_python()),
        "--alias", model.id,
        "--host", u.hostname or "127.0.0.1", "--port", str(u.port),
        "--max-context", str(model.context_size),
        "--max-running", str(model.parallel),
    ]
    for option in model.model_options:
        name, _, value = option.partition("=")
        args.extend((f"--{name}", value))
    args.extend(model.engine_args)
    return args


def serve(config_path, model_id):
    model = load_config(config_path).models[model_id]
    if model.backend != "basalt":
        raise SystemExit(f"{model_id} is not a Basalt model")
    if not os.access(engine(), os.X_OK):
        raise SystemExit("Basalt bin/basalt is missing. Run ./setup.sh")
    path = cached_file(model.hf_repo, model.pack)
    if path is None:
        raise SystemExit(
            f"Missing cached pack {model.hf_repo}/{model.pack}. Run ./setup.sh"
        )
    os.execv(str(engine()), engine_args(model, path))
