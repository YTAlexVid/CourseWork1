from pathlib import Path
import polars as pl

SOURCE = Path('../../data/raw/lastfm.parquet')
OUT = Path('../../data/processed')
MIN_USER_EVENTS = 100
MIN_TRACK_USERS = 5
MIN_TRACK_EVENTS = 5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(SOURCE)
    strings = ['user_id', 'artist_id', 'artist_name', 'track_id', 'track_name']
    df = df.with_columns([
        pl.when(pl.col(c).str.strip_chars() == '').then(None)
        .otherwise(pl.col(c).str.strip_chars()).alias(c) for c in strings
    ]).drop_nulls(subset=['user_id', 'timestamp']).unique()
    # Split before learning ID correspondences or filtering the catalog.
    dates = df['timestamp']
    t1, t2 = dates.quantile(.8, interpolation='nearest'), dates.quantile(.9, interpolation='nearest')
    if t1 >= t2:
        raise ValueError('Temporal boundaries coincide')
    train = df.filter(pl.col('timestamp') < t1)
    # Restore missing track IDs only from unambiguous training matches.
    keys = ['artist_name', 'track_name']
    lookup = (train.drop_nulls(subset=keys + ['track_id']).group_by(keys)
              .agg(pl.col('track_id').n_unique().alias('n'), pl.col('track_id').first().alias('matched'))
              .filter(pl.col('n') == 1).drop('n'))
    df = df.join(lookup, on=keys, how='left').with_columns(
        pl.coalesce('track_id', 'matched').alias('track_id')).drop('matched')
    # Prefix namespaces; length prefix avoids ambiguity in fallback keys.
    df = df.with_columns(pl.when(pl.col('track_id').is_not_null())
        .then(pl.concat_str([pl.lit('mb:'), pl.col('track_id')]))
        .otherwise(pl.concat_str([pl.lit('name:'), pl.col('artist_name').str.len_bytes().cast(pl.String),
                                   pl.lit(':'), pl.col('artist_name'), pl.lit(':'), pl.col('track_name')]))
        .alias('track_key'))
    train = df.filter(pl.col('timestamp') < t1)
    users = (train.group_by('user_id').len().filter(pl.col('len') >= MIN_USER_EVENTS)
             .select('user_id').sort('user_id').with_row_index('user_index'))
    train = train.join(users, on='user_id', how='semi')
    tracks = (train.drop_nulls(subset=['track_key']).group_by('track_key').agg(
        pl.len().alias('events'), pl.col('user_id').n_unique().alias('listeners'),
        pl.col('track_id').min(), pl.col('track_name').min(),
        pl.col('artist_id').min(), pl.col('artist_name').min())
        .filter((pl.col('events') >= MIN_TRACK_EVENTS) & (pl.col('listeners') >= MIN_TRACK_USERS))
        .sort('track_key').with_row_index('track_index', offset=2))
    if tracks.is_empty():
        raise ValueError('Empty training catalog; lower thresholds')
    users.write_parquet(OUT / 'users.parquet')
    tracks.write_parquet(OUT / 'tracks.parquet')
    # 0 = padding; 1 = unknown. Keep unknown events to preserve chronology.
    encoded = (df.join(users, on='user_id', how='inner')
        .join(tracks.select('track_key', 'track_index'), on='track_key', how='left')
        .select(pl.col('user_index').cast(pl.Int32).alias('user_id'),
                pl.col('track_index').fill_null(1).cast(pl.Int32).alias('track_id'),
                'timestamp')
        .sort(['user_id', 'timestamp', 'track_id']))
    splits = {
        'train': pl.col('timestamp') < t1,
        'validation': (pl.col('timestamp') >= t1) & (pl.col('timestamp') < t2),
        'test': pl.col('timestamp') >= t2,
    }
    print('Boundaries:', t1, t2)
    for name, condition in splits.items():
        part = encoded.filter(condition).with_columns(pl.col('timestamp').dt.epoch('s'))
        part.write_parquet(OUT / f'{name}.parquet', compression='zstd')
        print(name, part.height, 'events;', part.filter(pl.col('track_id') == 1).height, 'unknown')


if __name__ == '__main__':
    main()
