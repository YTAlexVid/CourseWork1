import torch
import polars as pl
import numpy as np

class BPRDataset(torch.utils.data.Dataset):
    def __init__(self,
                 path: str,
                 max_length: int = 256,
                 stride: int | None = None):

        self.max_length = max_length
        self.stride = max_length if stride is None else stride

        df: pl.DataFrame = pl.read_parquet(path).sort(
            ['user_id', 'timestamp']
        )
        grouped = df.group_by('user_id', maintain_order=True).agg(
            pl.col('track_id'),
            pl.col('timestamp')
        )

        self.histories = {}
        indices = []

        for user_id, tracks, timestamps in grouped.iter_rows():
            tracks = np.asarray(tracks, dtype=np.int32)
            timestamps = np.asarray(timestamps, dtype=np.int64)

            self.histories[user_id] = {
                'tracks': tracks,
                'timestamps': timestamps
            }

            positions = np.arange(min_length, len(tracks))
            positions = positions[tracks[positions] > 1]

            indices.append(np.column_stack([
                np.full(len(positions), user_id),
                positions
            ]))

        self.indices = (
            np.concatenate(indices).astype(np.int32)
            if indices
            else np.empty((0, 2), dtype=np.int32)
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]
