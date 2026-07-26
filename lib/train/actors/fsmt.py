from . import BaseActor
from lib.utils.box_ops import box_xywh_to_xyxy, box_xyxy_to_cxcywh, box_cxcywh_to_xyxy, box_iou
import torch


class FSMTActor(BaseActor):
    """Actor for training FSMT."""

    def __init__(self, net, objective, loss_weight, settings, cfg):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize
        self.BINS = cfg.MODEL.BINS
        self.seq_format = cfg.DATA.SEQ_FORMAT

    def __call__(self, data):
        outputs, target_seqs = self.forward_pass(data)
        loss, status = self.compute_losses(outputs, target_seqs)
        return loss, status

    def forward_pass(self, data):
        n, b, c, _, _ = data['search_images'].shape
        if c != 19:
            raise ValueError(
                f"Unsupported input channel count for FSMT training: {c}. "
                "Expected 19 channels: 16-channel HSI plus 3-channel false-color image."
            )

        search_img = data['search_images'].view(-1, *data['search_images'].shape[2:])
        search_list = search_img.split(b, dim=0)
        template_img = data['template_images'].view(-1, *data['template_images'].shape[2:])
        template_list = template_img.split(b, dim=0)

        hsi_images_list = []
        frgb_images_list = []
        for image_19 in template_list:
            hsi_images_list.append(image_19[:, :16, :, :])
            frgb_images_list.append(image_19[:, 16:, :, :])
        for image_19 in search_list:
            hsi_images_list.append(image_19[:, :16, :, :])
            frgb_images_list.append(image_19[:, 16:, :, :])

        feature_xz = self.net(images_list=frgb_images_list, hsi_images_list=hsi_images_list, mode='encoder')

        bins = self.BINS
        start = bins + 1
        end = bins
        len_embedding = bins + 2

        targets = data['search_anno'].permute(1, 0, 2).reshape(-1, data['search_anno'].shape[2])
        targets = box_xywh_to_xyxy(targets)
        targets = torch.max(targets, torch.tensor([0.]).to(targets))
        targets = torch.min(targets, torch.tensor([1.]).to(targets))

        if self.seq_format != 'corner':
            targets = box_xyxy_to_cxcywh(targets)

        box = (targets * (bins - 1)).int()

        if self.seq_format == 'whxy':
            box = box[:, [2, 3, 0, 1]]

        batch = box.shape[0]
        input_start = torch.ones([batch, 1]).to(box) * start
        input_seqs = torch.cat([input_start, box], dim=1)
        input_seqs = input_seqs.reshape(b, n, input_seqs.shape[-1])
        input_seqs = input_seqs.flatten(1)

        target_end = torch.ones([batch, 1]).to(box) * end
        target_seqs = torch.cat([box, target_end], dim=1)
        target_seqs = target_seqs.reshape(b, n, target_seqs.shape[-1])
        target_seqs = target_seqs.flatten()
        target_seqs = target_seqs.type(dtype=torch.int64)

        outputs = self.net(xz=feature_xz, seq=input_seqs, mode="decoder")
        outputs = outputs[-1].reshape(-1, len_embedding)

        return outputs, target_seqs

    def compute_losses(self, outputs, targets_seq, return_status=True):
        ce_loss = self.objective['ce'](outputs, targets_seq)
        loss = self.loss_weight['ce'] * ce_loss

        outputs = outputs.softmax(-1)
        outputs = outputs[:, :self.BINS]
        _, extra_seq = outputs.topk(dim=-1, k=1)
        boxes_pred = extra_seq.squeeze(-1).reshape(-1, 5)[:, 0:-1]
        boxes_target = targets_seq.reshape(-1, 5)[:, 0:-1]
        boxes_pred = box_cxcywh_to_xyxy(boxes_pred)
        boxes_target = box_cxcywh_to_xyxy(boxes_target)
        iou = box_iou(boxes_pred, boxes_target)[0].mean()

        if return_status:
            status = {"Loss/total": loss.item(), "IoU": iou.item()}
            return loss, status
        return loss

    def to(self, device):
        self.net.to(device)
        self.objective['ce'].to(device)


SeqTrackActor = FSMTActor
