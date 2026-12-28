"""Two failures that once stopped whole services from starting."""

import importlib
import sys

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError


def test_backfill_does_not_need_airflow(monkeypatch):
    # None makes "import airflow" fail even where Airflow is installed.
    monkeypatch.setitem(sys.modules, "airflow", None)
    for name in ("pipelines.ingestion", "pipelines.backfill_seasons"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    importlib.import_module("pipelines.backfill_seasons")


def test_api_starts_when_the_database_is_down(monkeypatch):
    import api.main

    def refuse():
        raise OperationalError("connect", {}, Exception("connection refused"))

    monkeypatch.setattr(api.main, "init_db", refuse)
    with TestClient(api.main.app) as client:
        assert client.get("/health").status_code == 200
