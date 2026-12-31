import re
import subprocess
import tokenize
from collections.abc import Iterator
from pathlib import Path


def python_files() -> Iterator[str]:
    files = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    for name in files.decode().split("\0"):
        if not name:
            continue
        if name.endswith((".py", ".pyi")):
            yield name
        else:
            with Path(name).open("rb") as source:
                if re.match(rb"^#!.*\bpython[0-9.]*\b", source.readline(512)):
                    yield name


def main() -> int:
    files = list(python_files())
    failed = False
    for name in files:
        with Path(name).open("rb") as source:
            for token in tokenize.tokenize(source.readline):
                if token.type == tokenize.COMMENT and re.search(
                    r"#\s*(?:type\s*:\s*ignore|pyright\s*:)", token.string, re.I
                ):
                    print(f"{name}:{token.start[0]}: remove the type checker directive")
                    failed = True
    lint = subprocess.run(["ruff", "check", "--ignore-noqa", "--select", "ANN,TID251", *files])
    types = subprocess.run(["pyright", *files])
    return int(failed or lint.returncode != 0 or types.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
