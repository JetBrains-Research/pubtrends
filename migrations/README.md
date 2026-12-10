# Database Migrations

Versioned SQL migrations of the main PubTrends PostgreSQL database: PubMed and Semantic Scholar
publications and citations, materialized views and the MeSH vocabulary.
They are the only place where the schema is defined: the Kotlin loaders and Python tools don't create tables,
the loaders only check that the schema is migrated.

Migrations are applied by [pysrc/papers/db/migrations.py](../pysrc/papers/db/migrations.py) to the database
configured in `~/.pubtrends/config.properties`:

```bash
uv run python -m pysrc.papers.db.migrations          # apply pending migrations
uv run python -m pysrc.papers.db.migrations status   # list applied and pending migrations
```

`update.sh` applies migrations before updating the data, and Python tests apply them to the Testcontainers database.

## Baseline

[V1__baseline.sql](V1__baseline.sql) is the schema as it was created by the loaders before migrations were
introduced. All its statements are idempotent and use the same object names, so on an existing database
it only creates missing objects, e.g. Semantic Scholar tables for a PubMed-only installation.

## Adding a Migration

* Add a file `V<version>__<description>.sql` with the next version number, e.g. `V2__drop_tsv.sql`.
* Never modify applied migrations, add a new one instead. Checksums of applied migrations are verified.
* Each migration is applied in a single transaction together with its record in the `schema_migrations` table,
  so it can't contain statements which don't run in a transaction, e.g. `CREATE INDEX CONCURRENTLY`.
* Keep the Kotlin ORM mapping (`src/main/kotlin/org/jetbrains/bio/pubtrends/db/*Model.kt`) and
  `PublicationType` enum in sync with the schema. If the loaders depend on a new migration,
  increase `REQUIRED_SCHEMA_VERSION` in `PostgreSQLUtil.kt`.

## Not Covered

* Embeddings database with pgvector: a table per embeddings model, created by `EmbeddingsDBConnector.init_database`.
* SQLite database of the admin dashboard users, created by Flask-SQLAlchemy.
