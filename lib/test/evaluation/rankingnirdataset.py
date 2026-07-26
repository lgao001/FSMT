import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text
import os


class rankingNIRDataset(BaseDataset):
    def __init__(self, split):
        super().__init__()
        self.base_path = self.env_settings.rankingnir_path

        self.sequence_list = self._get_sequence_list(split)
        self.split = split

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_name):
        anno_path = '{}/{}/init_rect.txt'.format(self.base_path, sequence_name)
        ground_truth_rect = load_text(str(anno_path), delimiter='\t', dtype=np.float64)

        frames_path = '{}/{}'.format(self.base_path, sequence_name)
        
        frame_list = [frame for frame in os.listdir(frames_path) if frame.endswith(".png")]
        frame_list.sort(key=lambda f: int(f[:-4]))
        frames_list = [os.path.join(frames_path, frame) for frame in frame_list]

        return Sequence(sequence_name, frames_list, 'rankingnir', ground_truth_rect.reshape(-1, 4))

    def __len__(self):
        return len(self.sequence_list)

    def _get_sequence_list(self, split):
        sequence_list = []
        for seq in os.listdir(self.base_path):
            if os.path.isdir(os.path.join(self.base_path, seq)) and seq=="heartsurgery7":
                sequence_list.append(seq)

        # sequence_list.sort()
        return sequence_list
