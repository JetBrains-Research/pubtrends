import contextlib
import shutil
import tempfile
import warnings

import pytest
from testcontainers.postgres import PostgresContainer

from pysrc.config import PubtrendsConfig
from pysrc.papers.db.migrations import migrate
from pysrc.papers.db.postgres_connector import PostgresConnector

_test_config = None
_test_container_error = None


@pytest.fixture(scope="session", autouse=True)
def postgres_test_container():
    global _test_config, _test_container_error
    pm_temp_dir = tempfile.mkdtemp()
    ss_temp_dir = tempfile.mkdtemp()
    with contextlib.ExitStack() as stack:
        stack.callback(shutil.rmtree, pm_temp_dir, ignore_errors=True)
        stack.callback(shutil.rmtree, ss_temp_dir, ignore_errors=True)
        try:
            pg = stack.enter_context(PostgresContainer(
                "postgres:17",
                username="biolabs",
                password="mysecretpassword",
                dbname="test_pubtrends",
            ))
        except Exception as e:
            # Allow tests which don't need the database to run without Docker.
            # Database tests fail in get_test_config() with this error as the cause.
            _test_container_error = e
            warnings.warn(f'TestContainers PostgreSQL failed to start: {e!r}')
            yield
            return

        override = {
            'host': pg.get_container_host_ip(),
            'port': pg.get_exposed_port(5432),
            'username': 'biolabs',
            'password': 'mysecretpassword',
            'database': 'test_pubtrends',
            'pm_lucene_index_path': pm_temp_dir,
            'ss_lucene_index_path': ss_temp_dir,
        }
        # Set class-level default so any PubtrendsConfig() created by
        # celery tasks or other code also connects to the test container.
        PubtrendsConfig._default_postgres_override = override
        stack.callback(setattr, PubtrendsConfig, '_default_postgres_override', None)
        _test_config = PubtrendsConfig(postgres_override=override)

        # Create the database schema the same way as in production
        connector = PostgresConnector(_test_config, readonly=False)
        connector.check_connection()
        try:
            migrate(connector.postgres_connection)
        finally:
            connector.close_connection()
        yield


def get_test_config():
    """Get the PubtrendsConfig connected to the TestContainers PostgreSQL instance."""
    if _test_container_error is not None:
        raise RuntimeError(
            f'TestContainers PostgreSQL failed to start: {_test_container_error!r}. '
            'Check that Docker is running and its socket is accessible by the current user.'
        ) from _test_container_error
    assert _test_config is not None, "TestContainers PostgreSQL not started. Run tests via pytest."
    return _test_config
