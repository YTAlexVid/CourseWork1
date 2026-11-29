import polars as pl

columns = [
    "user_id",
    "timestamp",
    "artist_id",
    "artist_name",
    "track_id",
    "track_name"
]

df = pl.scan_csv(
    "../../data/raw/lastfm-1k.tsv",
    separator="\t",
    has_header=False,
    new_columns=columns,
    infer_schema=False,
    quote_char=None
)

df = df.with_columns(
    pl.col("timestamp").str.to_datetime(
        time_zone="UTC"
    )
)

df.sink_parquet("../../data/raw/lastfm.parquet")