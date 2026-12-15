import sys

from .. import source
from . import source_dir
from .build import ensure
from .server import serve


if __name__ == "__main__":
    if sys.argv[1:] == ["source-dir"]:
        print(source_dir())
    elif sys.argv[1:] == ["build"]:
        source.run_cli(ensure)
    elif len(sys.argv) == 4 and sys.argv[1] == "serve":
        serve(*sys.argv[2:])
    else:
        raise SystemExit(
            "Usage: python -m local_ai.backends.llama_cpp source-dir | build | serve CONFIG MODEL_ID"
        )
