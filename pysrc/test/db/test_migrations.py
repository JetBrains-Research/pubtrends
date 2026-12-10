import shutil
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import psycopg2

from pysrc.papers.db.migrations import MigrationError, check_migrated, load_migrations, migrate, MIGRATIONS_DIR
from pysrc.test.conftest import get_test_config


def write_migrations(directory, migrations):
    for name, sql in migrations.items():
        Path(directory, name).write_text(sql)


class TestLoadMigrations(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_sorted_by_numeric_version(self):
        write_migrations(self.directory, {'V10__ten.sql': '', 'V2__two.sql': '', 'V1__initial_schema.sql': ''})
        migrations = load_migrations(self.directory)
        self.assertEqual([1, 2, 10], [m.version for m in migrations])
        self.assertEqual('initial schema', migrations[0].description)

    def test_wrong_file_name(self):
        write_migrations(self.directory, {'V1__baseline.sql': '', '2_fix.sql': ''})
        with self.assertRaises(MigrationError):
            load_migrations(self.directory)

    def test_duplicate_versions(self):
        write_migrations(self.directory, {'V1__baseline.sql': '', 'V01__other.sql': ''})
        with self.assertRaises(MigrationError):
            load_migrations(self.directory)

    def test_no_migrations(self):
        with self.assertRaises(MigrationError):
            load_migrations(self.directory)

    def test_checksum_ignores_line_endings(self):
        Path(self.directory, 'V1__lf.sql').write_bytes(b'SELECT 1;\nSELECT 2;\n')
        Path(self.directory, 'V2__crlf.sql').write_bytes(b'SELECT 1;\r\nSELECT 2;\r\n')
        lf, crlf = load_migrations(self.directory)
        self.assertEqual(lf.checksum, crlf.checksum)

    def test_project_migrations_start_with_baseline(self):
        migrations = load_migrations(MIGRATIONS_DIR)
        self.assertEqual((1, 'baseline'), (migrations[0].version, migrations[0].description))


class TestMigrate(unittest.TestCase):
    """Every test works in its own schema, so it doesn't interfere with the migrated test database."""

    def setUp(self):
        config = get_test_config()
        self.connection = psycopg2.connect(
            host=config.postgres_host,
            port=config.postgres_port,
            dbname=config.postgres_database,
            user=config.postgres_username,
            password=config.postgres_password,
        )
        self.schema = f'migrations_test_{uuid4().hex}'
        with self.connection, self.connection.cursor() as cursor:
            cursor.execute(f'CREATE SCHEMA {self.schema}')
            cursor.execute(f'SET search_path TO {self.schema}')
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        self.connection.rollback()
        with self.connection, self.connection.cursor() as cursor:
            cursor.execute(f'DROP SCHEMA {self.schema} CASCADE')
        self.connection.close()
        shutil.rmtree(self.directory, ignore_errors=True)

    def query(self, sql):
        with self.connection, self.connection.cursor() as cursor:
            cursor.execute(sql)
            return cursor.fetchall()

    def relations(self):
        return self.query(f'''
            SELECT c.relname, c.relkind, CASE WHEN c.relkind = 'i' THEN pg_get_indexdef(c.oid) END
            FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = '{self.schema}' AND c.relname NOT LIKE 'schema_migrations%'
            ORDER BY c.relname''')

    def test_migrate_applies_pending_migrations_once(self):
        write_migrations(self.directory, {
            'V1__first.sql': 'CREATE TABLE first (id INTEGER);',
            'V2__second.sql': 'CREATE TABLE second (id INTEGER);',
        })
        self.assertEqual([1, 2], [m.version for m in migrate(self.connection, self.directory)])
        self.assertEqual([], migrate(self.connection, self.directory))
        check_migrated(self.connection, self.directory)
        self.assertEqual([(1, 'first'), (2, 'second')],
                         self.query('SELECT version, description FROM schema_migrations ORDER BY version'))

        write_migrations(self.directory, {'V3__third.sql': 'CREATE TABLE third (id INTEGER);'})
        with self.assertRaises(MigrationError):
            check_migrated(self.connection, self.directory)
        self.assertEqual([3], [m.version for m in migrate(self.connection, self.directory)])

    def test_failed_migration_is_rolled_back(self):
        write_migrations(self.directory, {
            'V1__first.sql': 'CREATE TABLE first (id INTEGER);',
            'V2__broken.sql': 'CREATE TABLE second (id INTEGER); INSERT INTO missing VALUES (1);',
        })
        with self.assertRaises(psycopg2.errors.UndefinedTable):
            migrate(self.connection, self.directory)
        self.assertEqual([(1,)], self.query('SELECT version FROM schema_migrations'))
        self.assertEqual([(None,)], self.query('SELECT to_regclass(\'second\')'))

    def test_modified_applied_migration(self):
        write_migrations(self.directory, {'V1__first.sql': 'CREATE TABLE first (id INTEGER);'})
        migrate(self.connection, self.directory)
        write_migrations(self.directory, {'V1__first.sql': 'CREATE TABLE first (id BIGINT);'})
        with self.assertRaises(MigrationError):
            migrate(self.connection, self.directory)
        with self.assertRaises(MigrationError):
            check_migrated(self.connection, self.directory)

    def test_unknown_applied_migration(self):
        write_migrations(self.directory, {
            'V1__first.sql': 'CREATE TABLE first (id INTEGER);',
            'V2__second.sql': 'CREATE TABLE second (id INTEGER);',
        })
        migrate(self.connection, self.directory)
        Path(self.directory, 'V2__second.sql').unlink()
        with self.assertRaises(MigrationError):
            migrate(self.connection, self.directory)

    def test_check_not_migrated_database(self):
        with self.assertRaises(MigrationError):
            check_migrated(self.connection, MIGRATIONS_DIR)

    def test_baseline_keeps_existing_schema(self):
        # Database created before migrations were introduced already contains the baseline objects
        baseline = load_migrations(MIGRATIONS_DIR)[0]
        with self.connection, self.connection.cursor() as cursor:
            cursor.execute(baseline.sql)
        existing = self.relations()
        self.assertIn(('pmpublications', 'r', None), existing)

        self.assertIn(baseline, migrate(self.connection, MIGRATIONS_DIR))
        self.assertEqual(existing, self.relations())
        check_migrated(self.connection, MIGRATIONS_DIR)


if __name__ == "__main__":
    unittest.main()
