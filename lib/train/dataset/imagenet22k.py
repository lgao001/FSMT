import torch

from lib.train.admin import env_settings
from lib.train.data import jpeg4py_loader
from lib.train.dataset.base_video_dataset import BaseVideoDataset
from lib.train.dataset.imagenet22k_dataset import IN22KDataset


class Imagenet22k(BaseVideoDataset):
    """ImageNet-22k image dataset exposed through the video dataset interface."""

    def __init__(self, root=None, image_loader=jpeg4py_loader, split="train"):
        root = env_settings().imagenet22k_dir if root is None else root
        super().__init__('imagenet22k', root, image_loader)
        self.dataset = IN22KDataset(data_root=root, transform=None, fname_format='imagenet5k/{}.JPEG', debug=False)

    def is_video_sequence(self):
        return False

    def get_name(self):
        return 'imagenet22k'

    def get_num_sequences(self):
        return len(self.dataset)

    def get_sequence_info(self, seq_id):
        valid = torch.tensor([True])
        visible = valid.clone().byte()
        return {'bbox': None, 'mask': None, 'valid': valid, 'visible': visible}

    def _get_frames(self, seq_id):
        img, _ = self.dataset.__getitem__(seq_id)
        return img

    def get_frames(self, seq_id=None, frame_ids=None, anno=None):
        frame = self._get_frames(seq_id)
        frame_list = [frame.copy() for _ in frame_ids]
        return frame_list, None, None
