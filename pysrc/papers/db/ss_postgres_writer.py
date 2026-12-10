import json

from pysrc.papers.db.lucene_searcher import LuceneIndexManager
from pysrc.papers.db.postgres_connector import PostgresConnector
from pysrc.papers.db.ss_postgres_loader import SemanticScholarPostgresLoader


class SemanticScholarPostgresWriter(PostgresConnector):

    def __init__(self, config):
        super(SemanticScholarPostgresWriter, self).__init__(config, readonly=False)
        self.lucene_manager = LuceneIndexManager(config.ss_lucene_index_path, config.bm25_k1, config.bm25_b)

    def init_semantic_scholar_database(self):
        """Removes all the data, database schema is created by migrations, see pysrc.papers.db.migrations"""
        self.check_connection()
        with self.postgres_connection.cursor() as cursor:
            cursor.execute('TRUNCATE SSPublications, SSCitations;')
            cursor.execute('REFRESH MATERIALIZED VIEW matview_sscitations;')
            self.postgres_connection.commit()
        self.lucene_manager.reset()

    def insert_semantic_scholar_publications(self, articles):
        if not articles:
            return
        # For some reason SemanticScholarArticle doesn't have abstract field
        articles_vals = ', '.join(
            str((a.ssid, a.crc32id, a.title, a.year, '',
                 a.doi or '', json.dumps({"journal": {"name": ""}, "authors": []})))
            for a in articles
        )
        query = f'''
            insert into sspublications(ssid, crc32id, title, year, abstract, doi, aux) values {articles_vals};
            '''
        with self.postgres_connection.cursor() as cursor:
            cursor.execute(query)
            self.postgres_connection.commit()
        self.lucene_manager.insert_semantic_scholar_articles(articles)

    def insert_semantic_scholar_citations(self, citations):
        citations_vals = ', '.join(
            f"('{c[0].ssid}', {c[0].crc32id}, '{c[1].ssid}', {c[1].crc32id})" for c in citations
        )

        query = f'insert into sscitations (ssid_out, crc32id_out, ssid_in, crc32id_in) values {citations_vals};'
        query_update_matview = 'refresh materialized view matview_sscitations;'

        with self.postgres_connection.cursor() as cursor:
            cursor.execute(query)
            cursor.execute(query_update_matview)
            self.postgres_connection.commit()

    def delete(self, ids):
        raise Exception('delete is not supported')
