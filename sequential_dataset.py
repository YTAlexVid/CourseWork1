import numpy as np
import polars as pl
import torch

from torch.utils.data import Dataset

class SequentialDataset(Dataset):
    def __init__(
            self,
            path: str,
            max_length: int = 256,
            stride: int | None = None
    ):
        self.max_length = max_length
        self.stride = max_length if stride is None else stride

        if not 1 <= self.stride <= self.max_length:
            raise ValueError("Invalid Stride")

        df: pl.DataFrame = pl.read_parquet(
            path,
            columns=['user_id', 'track_id', 'timestamp']
        ).sort(['user_id', 'timestamp'])

        grouped = df.group_by('user_id').agg(
            pl.col('track_id'),
            pl.col('timestamp')
        )

        self.histories = {}
        self.indices = []

        for user_id, tracks, timestamps in grouped.iter_rows():
            tracks = np.asarray(tracks, dtype=np.int32)
            timestamps = np.asarray(timestamps, dtype=np.int64)

            if len(tracks) < 2:
                continue

            self.histories[user_id] = {
                'tracks': tracks,
                'timestamps': timestamps
            }

            for start in range(0, len(tracks) - 1, self.stride):
                end = min(start + self.max_length, len(tracks) - 1)
                self.indices.append((user_id, start, end))
                if end == len(tracks) - 1:
                    break

        self.indices = np.asarray(
            self.indices,
            dtype=np.int32
        ).reshape(-1, 3)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        user_id, start, end = self.indices[index]

        history = self.histories[user_id]

        tracks = history['tracks']
        timestamps = history['timestamps']

        length = end - start

        sequence = np.zeros(self.max_length, dtype=np.int64)
        targets = np.zeros(self.max_length, dtype=np.int64)
        times = np.zeros(self.max_length, dtype=np.int64)

        sequence[:length] = tracks[start:end]
        targets[:length] = tracks[start+1:end+1]
        times[:length] = timestamps[start:end]

        attention_mask = sequence != 0

        loss_mask = targets > 1
        loss_mask[:length] &= (timestamps[start:end] < timestamps[start+1:end+1])

        return {
            'user_id': int(user_id),
            'sequence': torch.from_numpy(sequence),
            'timestamps': torch.from_numpy(times),
            'targets': torch.from_numpy(targets),
            'attention_mask': torch.from_numpy(attention_mask),
            'loss_mask': torch.from_numpy(loss_mask),
            'length': int(length)
        }