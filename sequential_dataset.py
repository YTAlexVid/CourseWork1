from pathlib import Path

import numpy as np
import polars as pl
import torch

from torch.utils.data import Dataset

class SequentialDataset(Dataset):
    SPLITS = ('train', 'validation', 'test')

    PAD_ID = 0
    UNK_ID = 1

    def __init__(
            self,
            split: str = 'train',
            max_length: int = 256,
            stride: int | None = None,
            min_context: int = 1,
            sample_fraction: float = 1.0,
            seed: int = 42,
            data_dir: str = './data/processed'
    ):
        super().__init__()

        if split not in self.SPLITS:
            raise ValueError(f'Unknown split: {split}')

        if not 1 <= min_context <= max_length:
            raise ValueError('Invalid min_context')

        if not 0 < sample_fraction <= 1:
            raise ValueError('Invalid sample_fraction')

        if split != 'train' and sample_fraction != 1:
            raise ValueError('Only train can be sampled')

        self.split = split
        self.split_id = self.SPLITS.index(split)
        self.max_length = max_length
        self.min_context = min_context



        self.stride = stride if stride is not None else (
            max(1, max_length // 2)
            if split == 'train'
            else 1
        )

        if not 1 <= self.stride <= max_length - min_context + 1:
            raise ValueError("Stride is incompatible with min_context")

        frames = []
        previous_max = None

        for split_id, name in enumerate(
            self.SPLITS[:self.split_id + 1]
        ):
            df: pl.DataFrame = pl.read_parquet(
                Path(data_dir) / f'{name}.parquet',
                columns=['user_id', 'track_id', 'timestamp']
            )

            if any(df.null_count().row(0)):
                raise ValueError(f'Null values in {name}')

            if not df.is_empty():
                current_min = df['timestamp'].min()

                if previous_max is not None and current_min <= previous_max:
                    raise ValueError('Overlapping temporal splits')

                previous_max = df['timestamp'].max()

                if df['user_id'].min() < 0 or df['track_id'].min() < 1:
                    raise ValueError(f'Invalid identifiers in {name}')

            frames.append(
                df.with_columns(
                    pl.lit(split_id)
                    .cast(pl.Int8)
                    .alias('split_id')
                )
            )

        df = pl.concat(frames).sort(
            ['user_id', 'timestamp', 'track_id']
        )

        grouped = df.group_by(
            'user_id', maintain_order=True
        ).agg(
            pl.col('track_id'),
            pl.col('timestamp'),
            pl.col('split_id')
        )

        self.histories = {}
        indices = []

        for user_id, tracks, timestamps, split_ids in grouped.iter_rows():
            tracks = np.asarray(tracks, dtype=np.int32)
            timestamps = np.asarray(timestamps, dtype=np.int64)
            split_ids = np.asarray(split_ids, dtype=np.int8)

            if len(tracks) < 2:
                continue

            eligible = (
                (tracks[1:] > self.UNK_ID)
                & (timestamps[:-1] < timestamps[1:])
                & (split_ids[1:] == self.split_id)
            )

            eligible[:-1] &= timestamps[1:-1] < timestamps[2:]

            first = max(
                min_context - 1,
                np.searchsorted(split_ids, self.split_id) - 1
            )

            positions = np.flatnonzero(eligible[first:]) + first

            if len(positions) == 0:
                continue

            self.histories[user_id] = (
                tracks,
                timestamps,
                eligible
            )

            if split == 'train':
                for start in range(0, len(tracks) - 1, self.stride):
                    end = min(start + max_length, len(tracks) - 1)
                    loss_start = start + min_context - 1

                    if loss_start < end and eligible[loss_start:end].any():
                        indices.append(
                            np.array(
                                [[user_id, start, end, loss_start]],
                                dtype=np.int32
                            )
                        )

                    if end == len(tracks) - 1:
                        break

            else:
                loss_starts = np.unique(
                    first + ((positions - first) // self.stride) * self.stride
                )

                ends = np.minimum(
                    loss_starts + self.stride,
                    len(tracks) - 1
                )

                starts = np.maximum(0, ends - max_length)

                indices.append(
                    np.column_stack((
                        np.full(len(starts), user_id),
                        starts,
                        ends,
                        loss_starts
                    )).astype(np.int32)
                )


        self.indices = (
            np.concatenate(indices)
            if indices
            else np.empty((0, 4), dtype=np.int32)
        )

        if sample_fraction < 1 and len(self.indices) > 0:
            rng = np.random.default_rng(seed)

            n_samples = max(
                1, int(len(self.indices) * sample_fraction)
            )

            selected = rng.choice(
                len(self.indices),
                size=n_samples,
                replace=False
            )

            self.indices = self.indices[np.sort(selected)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        user_id, start, end, loss_start = self.indices[index]

        tracks, timestamps, eligible = self.histories[user_id]

        length = end - start

        sequence = np.zeros(self.max_length, dtype=np.int64)
        targets = np.zeros(self.max_length, dtype=np.int64)
        times = np.zeros(self.max_length, dtype=np.int64)
        loss_mask = np.zeros(self.max_length, dtype=bool)

        sequence[:length] = tracks[start:end]
        targets[:length] = tracks[start + 1:end + 1]
        times[:length] = timestamps[start:end]

        attention_mask = sequence != self.PAD_ID

        loss_mask[:length] = eligible[start:end]
        loss_mask[:loss_start - start] = False

        return {
            "user_id": int(user_id),
            "sequence": torch.from_numpy(sequence),
            "timestamps": torch.from_numpy(times),
            "targets": torch.from_numpy(targets),
            "attention_mask": torch.from_numpy(attention_mask),
            "loss_mask": torch.from_numpy(loss_mask),
            "length": int(length)
        }