import json

from pysrc.papers.db.lucene_searcher import LuceneIndexManager
from pysrc.papers.db.postgres_connector import PostgresConnector


class PubmedPostgresWriter(PostgresConnector):

    def __init__(self, config):
        super(PubmedPostgresWriter, self).__init__(config, readonly=False)
        self.lucene_manager = LuceneIndexManager(config.pm_lucene_index_path, config.bm25_k1, config.bm25_b)

    def init_pubmed_database(self):
        """Removes all the data, database schema is created by migrations, see pysrc.papers.db.migrations"""
        self.check_connection()
        with self.postgres_connection.cursor() as cursor:
            cursor.execute('TRUNCATE PMPublications, PMCitations;')
            cursor.execute('REFRESH MATERIALIZED VIEW matview_pmcitations;')
            self.postgres_connection.commit()
        self.lucene_manager.reset()

    def insert_pubmed_publications(self, articles):
        if not articles:
            return
        articles_vals = ', '.join(
            str((a.pmid, a.title, a.year, a.abstract or '',
                 a.type, ','.join(a.keywords), ','.join(a.mesh),
                 a.doi or '', json.dumps(a.aux.to_dict())))
            for a in articles
        )

        query = f'''
            insert into PMPublications(pmid, title, year, abstract, type, keywords, mesh, doi, aux)
                values {articles_vals};
            '''
        with self.postgres_connection.cursor() as cursor:
            cursor.execute(query)
            self.postgres_connection.commit()
        self.lucene_manager.insert_pubmed_articles(articles)

    def insert_pubmed_citations(self, citations):
        citations_vals = ', '.join(f"({c[0]}, {c[1]})" for c in citations)

        query = f'insert into PMCitations (pmid_out, pmid_in) values {citations_vals};'
        query_update_matview = 'refresh materialized view matview_pmcitations;'

        with self.postgres_connection.cursor() as cursor:
            cursor.execute(query)
            cursor.execute(query_update_matview)
            self.postgres_connection.commit()

    def delete(self, ids):
        if not ids:
            return
        ids_vals = ','.join(f'({i})' for i in ids)
        query = f'''
                DELETE FROM PMCitations
                WHERE pmid_in IN (VALUES {ids_vals}) OR pmid_out IN (VALUES {ids_vals});
                DELETE FROM PMPublications
                WHERE pmid IN (VALUES {ids_vals});
                '''
        query_update_matview = 'refresh materialized view matview_pmcitations;'
        with self.postgres_connection.cursor() as cursor:
            cursor.execute(query)
            cursor.execute(query_update_matview)
            self.postgres_connection.commit()
        self.lucene_manager.delete(ids)
