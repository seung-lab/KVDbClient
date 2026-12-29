"""Backend registry, resolution and self-registration; no live backend needed."""

import ast
from pathlib import Path

import pytest

import kvdbclient
from kvdbclient import available_backends
from kvdbclient import get_client_class
from kvdbclient import get_config_class
from kvdbclient import get_default_client_info
from kvdbclient import registry
from kvdbclient.base import SimpleClient
from kvdbclient.bigtable import BigTableConfig
from kvdbclient.bigtable import get_client_info as get_bigtable_client_info
from kvdbclient import BigTableClient
from kvdbclient.hbase import HBaseConfig
from kvdbclient.hbase import get_client_info as get_hbase_client_info
from kvdbclient.hbase.client import Client as HBaseClient


@pytest.fixture
def clean_registry():
    """Restores the registry, so throwaway backends cannot leak into other tests."""
    snapshot = dict(registry._REGISTRY)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(snapshot)


def test_builtin_backends_are_available():
    assert set(available_backends()) >= {"bigtable", "hbase"}


def _imported(path: Path) -> set[str]:
    """Every name the module at `path` imports, and every one it imports from."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update(alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
    return found


def test_no_common_module_imports_a_backend():
    """Backend code lives in its backend's package; the package's own names, which hand
    the clients out, are all that knows of one."""
    home = Path(kvdbclient.__path__[0])
    apart = {home / "bigtable", home / "hbase"}
    common = [
        path
        for path in sorted(home.rglob("*.py"))
        if path != home / "__init__.py" and not apart.intersection(path.parents)
    ]
    backends = {"bigtable", "hbase", "google", "requests"}
    assert home / "fork/client.py" in common
    assert not {
        f"{path.relative_to(home)}: {name}"
        for path in common
        for name in _imported(path)
        if backends.intersection(name.split("."))
    }


@pytest.mark.parametrize(
    "name, client_class, config_class",
    [
        ("bigtable", BigTableClient, BigTableConfig),
        ("hbase", HBaseClient, HBaseConfig),
        ("BigTable", BigTableClient, BigTableConfig),
        (None, BigTableClient, BigTableConfig),
    ],
    ids=["bigtable", "hbase", "any_case", "default"],
)
def test_a_name_resolves_its_classes(name, client_class, config_class):
    assert get_client_class(name) is client_class
    assert get_config_class(name) is config_class


@pytest.mark.parametrize("name, opens", [("bigtable", True), ("hbase", False)])
def test_only_the_registered_bigtable_client_opens_forks(name, opens):
    assert get_client_class(name).opens_forks is opens


def test_an_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown backend"):
        get_client_class("redis")


@pytest.mark.parametrize(
    "env, expected",
    [(None, "bigtable"), ("hbase", "hbase"), ("does-not-exist", "bigtable")],
    ids=["unset", "hbase", "unknown"],
)
def test_the_env_selects_the_default_backend(monkeypatch, env, expected):
    if env is None:
        monkeypatch.delenv("PCG_BACKEND_TYPE", raising=False)
    else:
        monkeypatch.setenv("PCG_BACKEND_TYPE", env)
    info = get_default_client_info()
    assert info.TYPE == expected
    assert info.CONFIG is not None


class TestBigTableClientInfo:
    def test_defaults_to_a_read_only_non_admin_client(self):
        config = get_bigtable_client_info()
        assert config.PROJECT is not None
        assert config.INSTANCE is not None
        assert config.ADMIN is False
        assert config.READ_ONLY is True

    def test_arguments_override_the_defaults(self):
        config = get_bigtable_client_info(
            project="my-proj", instance="my-inst", admin=True, read_only=False
        )
        assert config == BigTableConfig("my-proj", "my-inst", True, False)


class TestHBaseClientInfo:
    def test_defaults_to_a_rest_url(self):
        assert get_hbase_client_info().BASE_URL is not None

    def test_the_argument_overrides_the_url(self):
        config = get_hbase_client_info(base_url="http://custom:9090")
        assert config.BASE_URL == "http://custom:9090"


def test_a_customizing_subclass_neither_registers_nor_raises(clean_registry):
    before = set(available_backends())

    class Custom(BigTableClient):
        pass

    assert set(available_backends()) == before
    assert get_client_class("bigtable") is BigTableClient


def test_declaring_a_backend_name_registers_it(clean_registry):
    class FooClient(BigTableClient):
        backend_name = "foo"

    assert "foo" in available_backends()
    assert get_client_class("foo") is FooClient
    assert get_config_class("foo") is BigTableConfig


def test_an_incomplete_backend_fails_fast(clean_registry):
    with pytest.raises(TypeError):

        class BadClient(SimpleClient):
            backend_name = "bad"


def test_a_duplicate_backend_name_fails_fast(clean_registry):
    with pytest.raises(TypeError):

        class DupClient(BigTableClient):
            backend_name = "bigtable"
