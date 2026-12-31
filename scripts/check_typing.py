import ast
import re
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path


def python_files() -> Iterator[str]:
    files = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "thestrat",
            "typings",
            "scripts/check_typing.py",
        ]
    )
    for name in files.decode().split("\0"):
        if not name:
            continue
        if name.endswith((".py", ".pyi")):
            yield name
        else:
            with Path(name).open("rb") as source:
                if re.match(rb"^#!.*\bpython[0-9.]*\b", source.readline(512)):
                    yield name


def module_name(path: str) -> str:
    return ".".join(Path(path).with_suffix("").parts).removesuffix(".__init__")


class Aliases:
    def __init__(self, trees: dict[str, ast.Module]) -> None:
        self.bindings: dict[str, str] = {}
        for path, tree in trees.items():
            module = module_name(path)
            package = module if Path(path).stem == "__init__" else module.rpartition(".")[0]
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for item in node.names:
                        local = item.asname or item.name.split(".")[0]
                        self.bindings[f"{module}.{local}"] = item.name if item.asname else local
                elif isinstance(node, ast.ImportFrom):
                    prefix = node.module or ""
                    if node.level:
                        parents = package.split(".")[: len(package.split(".")) + 1 - node.level]
                        prefix = ".".join([*parents, prefix]).rstrip(".")
                    for item in node.names:
                        self.bindings[f"{module}.{item.asname or item.name}"] = f"{prefix}.{item.name}"
                elif isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Name | ast.Attribute):
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Name):
                            self.bindings[f"{module}.{target.id}"] = self.resolve(module, node.value)

    def resolve(self, module: str, expr: ast.expr) -> str:
        if isinstance(expr, ast.Name):
            key = f"{module}.{expr.id}"
        elif isinstance(expr, ast.Attribute):
            key = f"{self.resolve(module, expr.value)}.{expr.attr}"
        else:
            return ""
        seen: set[str] = set()
        while key in self.bindings and key not in seen:
            seen.add(key)
            key = self.bindings[key]
        return key

    def banned(self, module: str, expr: ast.expr) -> Iterator[str]:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            try:
                yield from self.banned(module, ast.parse(expr.value, mode="eval").body)
            except SyntaxError:
                return
        if isinstance(expr, ast.Subscript):
            generic = self.resolve(module, expr.value)
            if generic in ("typing.Literal", "typing_extensions.Literal"):
                return
            if generic in ("typing.Annotated", "typing_extensions.Annotated") and isinstance(expr.slice, ast.Tuple):
                yield from self.banned(module, expr.slice.elts[0])
                return
        name = self.resolve(module, expr)
        if name in (
            "typing.Any",
            "typing_extensions.Any",
            "_typeshed.Incomplete",
            "typing.cast",
            "typing_extensions.cast",
        ):
            yield name
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                yield from self.banned(module, child)


def main() -> int:
    files = list(python_files())
    trees = {name: ast.parse(Path(name).read_bytes(), filename=name) for name in files}
    aliases = Aliases(trees)
    failed = False
    for name, tree in trees.items():
        module = module_name(name)
        for node in ast.walk(tree):
            if isinstance(node, ast.arg | ast.AnnAssign):
                expr = node.annotation
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                expr = node.returns
            elif isinstance(node, ast.Call):
                expr = node.func
            elif isinstance(node, ast.Assign) and isinstance(
                node.value, ast.Name | ast.Attribute | ast.Subscript | ast.BinOp
            ):
                expr = node.value
            else:
                continue
            if expr is not None:
                for banned in aliases.banned(module, expr):
                    print(f"{name}:{expr.lineno}: {banned} is banned")
                    failed = True
        with Path(name).open("rb") as source:
            for token in tokenize.tokenize(source.readline):
                if token.type == tokenize.COMMENT and re.search(
                    r"#\s*(?:type\s*:\s*ignore|pyright\s*:)", token.string, re.I
                ):
                    print(f"{name}:{token.start[0]}: remove the type checker directive")
                    failed = True
    lint = subprocess.run(
        ["ruff", "check", "--config", "pyproject.toml", "--ignore-noqa", "--select", "ANN,TID251", *files]
    )
    types = subprocess.run([sys.executable, "-I", "-m", "pyright", "--project", "pyproject.toml", *files])
    return int(failed or lint.returncode != 0 or types.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
