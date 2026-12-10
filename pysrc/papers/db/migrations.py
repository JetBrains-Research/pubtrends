"""
Versioned SQL migrations of the main PostgreSQL database.

Migrations are plain SQL files in the top-level ``migrations`` folder named ``V<version>__<description>.sql``.
Pending migrations are applied in version order, each one in its own transaction together with
its record in the ``schema_migrations`` table, so a failed migration leaves no partial changes.
Applied migrations must never be modified, this is verified by checksums.

Usage: python -m pysrc.papers.db.migrations [migrate|status]
"""
import argparse
import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pysrc.config import PubtrendsConfig
from pysrc.papers.db.postgres_connector import PostgresConnector

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / 'migrations'
MIGRATION_FILE_NAME = re.compile(r'V(?P<version>\d+)__(?P<description>\w+)\.sql')
MIGRATE_COMMAND = 'python -m pysrc.papers.db.migrations'

# Arbitrary constant, serializes concurrent migration runs against the same database
ADVISORY_LOCK_KEY = 7_311_420_215_626_089_521


class MigrationError(Exception):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    description: str
    path: Path

    @property
    def sql(self):
        return self.path.read_text(encoding='utf-8')

    @property
    def checksum(self):
        # Line endings are normalized, so checkouts with CRLF line endings get the same checksum
        return hashlib.sha256(self.path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def load_migrations(directory=MIGRATIONS_DIR):
    migrations = {}
    for path in Path(directory).glob('*.sql'):
        match = MIGRATION_FILE_NAME.fullmatch(path.name)
        if match is None:
            raise MigrationError(f'Wrong migration file name {path}, expected V<version>__<description>.sql')
        version = int(match['version'])
        if version in migrations:
            raise MigrationError(f'Duplicate migration version {version}: {migrations[version].path} and {path}')
        migrations[version] = Migration(version, match['description'].replace('_', ' '), path)
    if not migrations:
        raise MigrationError(f'No migrations found in {directory}')
    return [migrations[version] for version in sorted(migrations)]


def applied_migrations(connection):
    """Returns checksums of applied migrations by versions, empty if the database was never migrated."""
    with connection.cursor() as cursor:
        cursor.execute("SELECT to_regclass('schema_migrations') IS NOT NULL")
        if not cursor.fetchone()[0]:
            return {}
        cursor.execute('SELECT version, checksum FROM schema_migrations')
        return dict(cursor.fetchall())


def pending_migrations(connection, migrations):
    applied = applied_migrations(connection)
    unknown = sorted(set(applied) - {m.version for m in migrations})
    if unknown:
        raise MigrationError(f'Database has applied migrations {unknown} unknown to this version of PubTrends, '
                             f'probably it was migrated by a newer version')
    modified = [m.path.name for m in migrations if m.version in applied and applied[m.version] != m.checksum]
    if modified:
        raise MigrationError(f'Applied migrations {modified} were modified, '
                             f'add a new migration instead of changing an applied one')
    return [m for m in migrations if m.version not in applied]


def check_migrated(connection, directory=MIGRATIONS_DIR):
    """Raises MigrationError if the database schema is not up to date."""
    with connection:
        pending = pending_migrations(connection, load_migrations(directory))
    if pending:
        raise MigrationError(f'Database schema is outdated, pending migrations {[m.path.name for m in pending]}. '
                             f'Apply them with `{MIGRATE_COMMAND}`')


def migrate(connection, directory=MIGRATIONS_DIR):
    """Applies pending migrations in version order, returns the list of applied migrations."""
    migrations = load_migrations(directory)
    # psycopg2 'with connection' block commits the transaction on success and rolls it back on error
    with connection, connection.cursor() as cursor:
        # Session level lock, it is held across the transactions below
        cursor.execute('SELECT pg_advisory_lock(%s)', (ADVISORY_LOCK_KEY,))
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version     INTEGER PRIMARY KEY,
                    description TEXT        NOT NULL,
                    checksum    TEXT        NOT NULL,
                    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                )''')
            pending = pending_migrations(connection, migrations)
        for migration in pending:
            logger.info(f'Applying migration {migration.path.name}')
            with connection, connection.cursor() as cursor:
                cursor.execute(migration.sql)
                cursor.execute(
                    'INSERT INTO schema_migrations (version, description, checksum) VALUES (%s, %s, %s)',
                    (migration.version, migration.description, migration.checksum)
                )
        return pending
    finally:
        with connection, connection.cursor() as cursor:
            cursor.execute('SELECT pg_advisory_unlock(%s)', (ADVISORY_LOCK_KEY,))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Migrate the PostgreSQL database configured in config.properties')
    parser.add_argument('command', nargs='?', choices=['migrate', 'status'], default='migrate',
                        help='migrate (default) applies pending migrations, status lists migrations')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    connector = PostgresConnector(PubtrendsConfig(test=False), readonly=False)
    connector.check_connection()
    try:
        connection = connector.postgres_connection
        if args.command == 'status':
            with connection:
                applied = applied_migrations(connection)
            for m in load_migrations():
                print(f"{'applied' if m.version in applied else 'pending'}\t{m.path.name}")
        else:
            applied = migrate(connection)
            logger.info(f'Applied {len(applied)} migration(s), database schema is up to date')
    finally:
        connector.close_connection()


if __name__ == '__main__':
    main()
