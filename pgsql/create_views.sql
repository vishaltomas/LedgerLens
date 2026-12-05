CREATE MATERIALIZED VIEW lexeme_df AS
SELECT word AS lexeme, ndoc AS df
FROM ts_stat('SELECT search_text FROM chunks');

CREATE UNIQUE INDEX ON lexeme_df (lexeme);