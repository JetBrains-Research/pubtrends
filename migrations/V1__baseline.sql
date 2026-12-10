-- Baseline: schema of the main PubTrends PostgreSQL database before migrations were introduced.
--
-- Previously the schema was created on startup by the Kotlin writers (PubmedPostgresWriter,
-- SemanticScholarPostgresWriter) and by pysrc/preprocess/update_mesh.py.
-- Every statement is idempotent and object names match the ones created by that code,
-- so applying the baseline to an existing database only creates the objects it is missing.

-------------------------------------------------------------------------------
-- PubMed
-------------------------------------------------------------------------------

-- Values must match org.jetbrains.bio.pubtrends.pm.PublicationType
DO
$$
    BEGIN
        IF to_regtype('publicationtype') IS NULL THEN
            CREATE TYPE publicationtype AS ENUM ('ClinicalTrial', 'Dataset', 'TechnicalReport', 'Review', 'Article');
        END IF;
    END
$$;

CREATE TABLE IF NOT EXISTS pmpublications
(
    pmid     INTEGER         NOT NULL,
    year     INTEGER         NOT NULL,
    title    VARCHAR(1023)   NOT NULL,
    abstract TEXT,
    type     publicationtype NOT NULL,
    keywords TEXT,
    mesh     TEXT,
    doi      TEXT,
    aux      JSONB           NOT NULL,
    tsv      TSVECTOR,
    CONSTRAINT pmpublications_pkey PRIMARY KEY (pmid)
);
-- Tables created by early loader versions have no tsv column
ALTER TABLE pmpublications ADD COLUMN IF NOT EXISTS tsv TSVECTOR;

CREATE INDEX IF NOT EXISTS pmpublications_doi ON pmpublications (doi);
CREATE INDEX IF NOT EXISTS pm_doi_index ON pmpublications USING hash (doi);
CREATE INDEX IF NOT EXISTS pmpublications_pmid_year ON pmpublications (pmid, year);
CREATE INDEX IF NOT EXISTS pm_title_abstract_index ON pmpublications USING gin (tsv);

CREATE TABLE IF NOT EXISTS pmcitations
(
    pmid_out INTEGER NOT NULL,
    pmid_in  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS pmcitations_pmid_in ON pmcitations (pmid_in);
CREATE INDEX IF NOT EXISTS pmcitations_pmid_out ON pmcitations (pmid_out);

-- Refreshed by the loader after each update
CREATE MATERIALIZED VIEW IF NOT EXISTS matview_pmcitations AS
SELECT pmid_in AS pmid, COUNT(*) AS count
FROM pmcitations C
GROUP BY pmid_in
HAVING COUNT(*) >= 3; -- Ignore tail of 0,1,2 cited papers

CREATE INDEX IF NOT EXISTS pmcitation_matview_index ON matview_pmcitations USING hash (pmid);

-------------------------------------------------------------------------------
-- Semantic Scholar
-------------------------------------------------------------------------------

-- Fixed size columns go first to optimize the table layout
CREATE TABLE IF NOT EXISTS sspublications
(
    crc32id  INTEGER       NOT NULL,
    pmid     INTEGER,
    year     INTEGER,
    ssid     VARCHAR(40)   NOT NULL,
    title    VARCHAR(1023) NOT NULL,
    abstract TEXT,
    keywords TEXT,
    doi      VARCHAR(100),
    aux      JSONB         NOT NULL,
    tsv      TSVECTOR,
    CONSTRAINT crc32id_ssid_key PRIMARY KEY (crc32id, ssid)
);
-- Tables created by early loader versions have no tsv column
ALTER TABLE sspublications ADD COLUMN IF NOT EXISTS tsv TSVECTOR;

CREATE INDEX IF NOT EXISTS sspublications_doi_index ON sspublications USING hash (doi);
CREATE INDEX IF NOT EXISTS sspublications_ssid_year ON sspublications (ssid, year);
CREATE INDEX IF NOT EXISTS ss_title_abstract_index ON sspublications USING gin (tsv);

CREATE TABLE IF NOT EXISTS sscitations
(
    crc32id_out INTEGER     NOT NULL,
    crc32id_in  INTEGER     NOT NULL,
    ssid_out    VARCHAR(40) NOT NULL,
    ssid_in     VARCHAR(40) NOT NULL
);

CREATE INDEX IF NOT EXISTS sscitations_crc32id_out_index ON sscitations USING hash (crc32id_out);
CREATE INDEX IF NOT EXISTS sscitations_crc32id_in_index ON sscitations USING hash (crc32id_in);

-- Refreshed by the loader with --finish option
CREATE MATERIALIZED VIEW IF NOT EXISTS matview_sscitations AS
SELECT ssid_in AS ssid, crc32id_in AS crc32id, COUNT(*) AS count
FROM sscitations C
GROUP BY ssid_in, crc32id_in
HAVING COUNT(*) >= 3; -- Ignore tail of 0,1,2 cited papers

CREATE INDEX IF NOT EXISTS sscitation_matview_index ON matview_sscitations USING hash (crc32id);

-------------------------------------------------------------------------------
-- MeSH vocabulary for PubMed search terms expansion, see pysrc/preprocess/update_mesh.py
-------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS pmmeshdescriptors
(
    ui      VARCHAR(16) PRIMARY KEY,
    heading VARCHAR(96) NOT NULL
);

CREATE TABLE IF NOT EXISTS pmmeshterms
(
    ui         VARCHAR(16) NOT NULL,
    term       VARCHAR(96) NOT NULL,
    is_heading BOOLEAN     NOT NULL,
    term_key   TEXT GENERATED ALWAYS AS (phraseto_tsquery('english', term)::text) STORED,
    PRIMARY KEY (ui, term)
);
-- Tables created by early updater versions have no term_key column
ALTER TABLE pmmeshterms
    ADD COLUMN IF NOT EXISTS term_key TEXT GENERATED ALWAYS AS (phraseto_tsquery('english', term)::text) STORED;

CREATE INDEX IF NOT EXISTS pmmeshterms_term_key_idx ON pmmeshterms (term_key);
CREATE INDEX IF NOT EXISTS pmmeshterms_ui_idx ON pmmeshterms (ui);

CREATE TABLE IF NOT EXISTS pmmeshtree
(
    ui          VARCHAR(16)  NOT NULL,
    tree_number VARCHAR(128) NOT NULL,
    PRIMARY KEY (ui, tree_number)
);

CREATE INDEX IF NOT EXISTS pmmeshtree_tree_number_idx ON pmmeshtree (tree_number text_pattern_ops);

CREATE TABLE IF NOT EXISTS pmmeshmetadata
(
    key   VARCHAR(32) PRIMARY KEY,
    value TEXT NOT NULL
);
