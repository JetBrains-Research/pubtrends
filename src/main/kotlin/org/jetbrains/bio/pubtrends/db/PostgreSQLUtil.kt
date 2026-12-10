package org.jetbrains.bio.pubtrends.db

import com.fasterxml.jackson.databind.ObjectMapper
import org.jetbrains.exposed.v1.core.Column
import org.jetbrains.exposed.v1.core.Table
import org.jetbrains.exposed.v1.jdbc.JdbcTransaction
import org.jetbrains.exposed.v1.json.jsonb
import org.postgresql.util.PGobject

internal const val PUBLICATION_MAX_TITLE_LENGTH = 1023
internal val jsonMapper = ObjectMapper()

/**
 * Database schema is created by SQL migrations from the top-level `migrations` folder, see `migrations/README.md`.
 * Increase this version when the writers start to depend on a newly added migration.
 */
internal const val REQUIRED_SCHEMA_VERSION = 1

internal fun JdbcTransaction.checkSchemaVersion() {
    val migrated = exec("SELECT to_regclass('schema_migrations') IS NOT NULL;") { rs ->
        rs.next() && rs.getBoolean(1)
    } ?: false
    val version = if (migrated)
        exec("SELECT COALESCE(MAX(version), 0) FROM schema_migrations;") { rs ->
            if (rs.next()) rs.getInt(1) else 0
        } ?: 0
    else
        0
    check(version >= REQUIRED_SCHEMA_VERSION) {
        "Database schema version $version is older than required $REQUIRED_SCHEMA_VERSION, " +
                "apply migrations with `uv run python -m pysrc.papers.db.migrations`, see docs/DATABASE.md"
    }
}

fun <T : Any> Table.jsonb(name: String, klass: Class<T>, jsonMapper: ObjectMapper): Column<T> =
    jsonb(name, { jsonMapper.writeValueAsString(it) }, { jsonMapper.readValue(it, klass) })

class PGEnum<T : Enum<T>>(enumTypeName: String, enumValue: T?) : PGobject() {
    init {
        value = enumValue?.name
        type = enumTypeName
    }
}