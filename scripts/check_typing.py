import ast
import re
import subprocess
import sys
import tokenize
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import TypeGuard


def is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def python_files() -> Iterator[str]:
    with Path("pyproject.toml").open("rb") as config:
        roots: object = tomllib.load(config)["tool"]["pyright"]["include"]
    if not is_list(roots) or not roots:
        raise ValueError("Pyright needs a list of source paths")
    paths: list[str] = []
    for root in roots:
        if not isinstance(root, str) or not root:
            raise ValueError("Invalid Pyright source path")
        paths.append(root)
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths]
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
        self.modules = {module_name(path) for path in trees}
        self.packages = {module_name(path) for path in trees if Path(path).stem == "__init__"}
        self.bindings: dict[str, str] = {}
        self.parents: dict[str, str] = {}
        self.scopes: dict[tuple[str, int], str] = {}
        for path, tree in trees.items():
            module = module_name(path)
            package = module if Path(path).stem == "__init__" else module.rpartition(".")[0]
            self.collect(module, package, tree.body)
            for scope in ast.walk(tree):
                if not isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                owner = f"{module}:{scope.lineno}"
                self.parents[owner] = self.scopes.get((module, scope.lineno), module)
                args = scope.args
                for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
                    if arg is not None:
                        self.bindings[f"{owner}.{arg.arg}"] = ""
                for line in range(scope.lineno + 1, (scope.end_lineno or scope.lineno) + 1):
                    self.scopes[module, line] = owner
                self.collect(owner, package, scope.body)

    def absolute_import(self, package: str, name: str) -> str:
        while package in self.packages:
            package = package.rpartition(".")[0]
        if package and f"{package}.{name.split('.')[0]}" in self.modules:
            return f"{package}.{name}"
        return name

    def collect(self, module: str, package: str, body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                for item in node.names:
                    local = item.asname or item.name.split(".")[0]
                    self.bindings[f"{module}.{local}"] = self.absolute_import(
                        package, item.name if item.asname else local
                    )
            elif isinstance(node, ast.ImportFrom):
                prefix = node.module or ""
                if node.level:
                    parents = package.split(".")[: len(package.split(".")) + 1 - node.level]
                    prefix = ".".join([*parents, prefix]).rstrip(".")
                else:
                    prefix = self.absolute_import(package, prefix)
                for item in node.names:
                    self.bindings[f"{module}.{item.asname or item.name}"] = f"{prefix}.{item.name}"
            elif isinstance(node, ast.If):
                self.collect(module, package, node.body)
            elif isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Name | ast.Attribute):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name):
                        self.bindings[f"{module}.{target.id}"] = self.resolve(module, node.value)

    def resolve(self, module: str, expr: ast.expr) -> str:
        if isinstance(expr, ast.Name):
            while module in self.parents and f"{module}.{expr.id}" not in self.bindings:
                module = self.parents[module]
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

    def violations(self, module: str, tree: ast.Module) -> Iterator[tuple[int, str]]:
        for node in ast.walk(tree):
            if not isinstance(node, ast.stmt | ast.arg | ast.Call):
                continue
            owner = self.scopes.get((module, node.lineno), module)
            if isinstance(node, ast.AnnAssign):
                for reason in self.banned(owner, node.annotation):
                    yield node.lineno, reason
                expr = node.value
                if isinstance(expr, ast.Constant) and self.resolve(owner, node.annotation) not in (
                    "typing.TypeAlias",
                    "typing_extensions.TypeAlias",
                ):
                    continue
            elif isinstance(node, ast.arg):
                expr = node.annotation
            elif sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias):
                expr = node.value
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
                for reason in self.banned(owner, expr):
                    yield expr.lineno, reason


def main() -> int:
    files = list(python_files())
    if not files:
        raise ValueError("No Python files found")
    trees = {name: ast.parse(Path(name).read_bytes(), filename=name) for name in files}
    aliases = Aliases(trees)
    failed = False
    for name, tree in trees.items():
        for line, reason in aliases.violations(module_name(name), tree):
            print(f"{name}:{line}: {reason} is banned")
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
