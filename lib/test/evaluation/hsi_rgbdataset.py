import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text
import os


class HSI_RGBDataset(BaseDataset):
    def __init__(self, split):
        super().__init__()

        self.base_path = self.env_settings.hsi_rgb_path
        self.split_1 = split

        self.sequence_list = self._get_sequence_list(split)
        self.split = split

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_name):
        anno_path = '{}/{}/{}/groundtruth_rect.txt'.format(self.base_path, sequence_name, self.split_1)

        ground_truth_rect = load_text(str(anno_path), delimiter='\t', dtype=np.float64)

        frames_path = '{}/{}/{}'.format(self.base_path, sequence_name, self.split_1)
        frame_list = [frame for frame in os.listdir(frames_path) if frame.endswith(".jpg")]
        frame_list.sort(key=lambda f: int(f[:-4]))
        frames_list = [os.path.join(frames_path, frame) for frame in frame_list]

        if self.split_1.lower() == 'rgb':
            dataset_name = 'hsi_rgb'
        else:
            dataset_name = 'hsi_frgb'
        return Sequence(sequence_name, frames_list, dataset_name, ground_truth_rect.reshape(-1, 4))

    def __len__(self):
        return len(self.sequence_list)

    def _get_sequence_list(self, split):
        with open('{}/list.txt'.format(self.base_path)) as f:
            sequence_list = f.read().splitlines()

        if split == 'ltrval':
            with open('{}/got10k_val_split.txt'.format(self.env_settings.dataspec_path)) as f:
                seq_ids = f.read().splitlines()

            sequence_list = [sequence_list[int(x)] for x in seq_ids]
        return sequence_list
