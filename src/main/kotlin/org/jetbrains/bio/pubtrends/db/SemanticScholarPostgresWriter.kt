package org.jetbrains.bio.pubtrends.db

import org.jetbrains.bio.pubtrends.ss.SemanticScholarArticle
import org.jetbrains.bio.pubtrends.ss.crc32id
import org.jetbrains.exposed.v1.jdbc.Database
import org.jetbrains.exposed.v1.jdbc.batchInsert
import org.jetbrains.exposed.v1.jdbc.batchUpsert
import org.jetbrains.exposed.v1.jdbc.transactions.transaction
import org.slf4j.LoggerFactory

open class SemanticScholarPostgresWriter(
    host: String,
    port: Int,
    database: String,
    username: String,
    password: String,
    private val finishFillDatabase: Boolean
) : AbstractDBWriter<SemanticScholarArticle> {
    companion object {
        private val LOG = LoggerFactory.getLogger(SemanticScholarPostgresWriter::class.java)
    }

    init {
        LOG.info("Initializing DB connection")
        Database.connect(
            url = "jdbc:postgresql://$host:$port/$database",
            driver = "org.postgresql.Driver",
            user = username,
            password = password
        )
        LOG.info("Check database schema version")
        transaction {
            checkSchemaVersion()
        }
    }

    override fun reset() {
        LOG.info("Reset transaction started")
        transaction {
            // Schema is managed by migrations, so only data is removed
            LOG.info("Truncate tables")
            exec("TRUNCATE SSPublications, SSCitations;")
            LOG.info("Refresh materialized view")
            exec("REFRESH MATERIALIZED VIEW matview_sscitations;")
        }
        LOG.info("Reset transaction finished")
    }

    override fun store(articles: List<SemanticScholarArticle>, isBaseline: Boolean) {
        LOG.info("Store batch of ${articles.size} articles (baseline: $isBaseline)")
        val citationsList = articles.map { it.citations.distinct().map { cit -> it.ssid to cit } }.flatten()
        store(articles, citationsList)
    }

    internal fun store(
        articles: List<SemanticScholarArticle>,
        citationsList: List<Pair<String, String>>
    ) {
        LOG.info("Store batch transaction started")
        transaction {
            LOG.info("Batch insert articles")
            SSPublications.batchUpsert(
                articles,
                SSPublications.crc32id,
                SSPublications.ssid,
                shouldReturnGeneratedValues = false
            ) { article ->
                this[SSPublications.ssid] = article.ssid
                this[SSPublications.crc32id] = crc32id(article.ssid)
                this[SSPublications.pmid] = article.pmid
                this[SSPublications.title] = article.title.take(PUBLICATION_MAX_TITLE_LENGTH)
                if (!article.abstract.isNullOrEmpty()) {
                    this[SSPublications.abstract] = article.abstract
                }
                this[SSPublications.keywords] = article.keywords
                this[SSPublications.year] = article.year
                this[SSPublications.doi] = article.doi
                this[SSPublications.aux] = article.aux
            }
        }
        LOG.info("Update TSV vector")
        transaction {
            val vals = articles.joinToString(",") { "('${it.ssid}', ${it.crc32id})" }
            exec(
                """
                    UPDATE SSPublications
                    SET tsv = setweight(to_tsvector('english', coalesce(title, '')), 'A') || 
                        setweight(to_tsvector('english', coalesce(abstract, '')), 'B')
                    WHERE (ssid, crc32id) IN (VALUES $vals);
                    """
            )
        }
        LOG.info("Batch insert citations list")
        transaction {
            SSCitations.batchInsert(citationsList, ignore = true, shouldReturnGeneratedValues = false) { citation ->
                this[SSCitations.ssid_out] = citation.first
                this[SSCitations.ssid_in] = citation.second
                this[SSCitations.crc32id_out] = crc32id(citation.first)
                this[SSCitations.crc32id_in] = crc32id(citation.second)
            }
        }
        LOG.info("Store batch transaction finished")
    }


    override fun delete(ids: List<String>) {
        throw IllegalStateException("delete is not supported")
    }

    override fun close() {
        if (finishFillDatabase) {
            LOG.info("Close transaction started")
            LOG.info("Refreshing materialized view")
            transaction {
                exec("REFRESH MATERIALIZED VIEW matview_sscitations;")
            }
            LOG.info("Close transaction finished")
        }
    }
}

