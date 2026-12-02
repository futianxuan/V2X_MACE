"""AP-oriented PointPillar loss used for checkpoint-compatible fine-tuning.

This variant fixes ignored-anchor classification and adds an optional BEV
corner term.  It intentionally reuses the stable focal/regression utilities
from :mod:`point_pillar_loss` and introduces no model parameters.
"""
import torch

from v2xvit.loss.point_pillar_loss import (
    PointPillarLoss, WeightedSmoothL1Loss)


class PointPillarLossAP(PointPillarLoss):
    """PointPillar loss aligned with the target generator's three-way mask."""

    def __init__(self, args):
        super(PointPillarLossAP, self).__init__(args)
        self.corner_weight = float(args.get('corner_weight', 0.0))
        self.corner_beta = float(args.get('corner_beta', 0.1))
        self.anchor_width = float(args.get('anchor_width', 1.6))
        self.anchor_length = float(args.get('anchor_length', 3.9))
        self.anchor_yaws = tuple(float(value) for value in
                                 args.get('anchor_yaws',
                                          [0.0, 1.5707963267948966]))
        if not self.anchor_yaws:
            raise ValueError('anchor_yaws must not be empty')

    def _decode_bev_corners(self, encoded_boxes):
        count = encoded_boxes.shape[1]
        anchor_count = len(self.anchor_yaws)
        if count % anchor_count:
            raise ValueError(
                'encoded box count {} is not divisible by {} anchor yaws'
                .format(count, anchor_count))
        anchor_index = torch.arange(
            count, device=encoded_boxes.device) % anchor_count
        anchor_yaws = encoded_boxes.new_tensor(
            self.anchor_yaws)[anchor_index].view(1, count)
        diagonal = encoded_boxes.new_tensor(
            (self.anchor_width ** 2 + self.anchor_length ** 2) ** 0.5)

        center_x = encoded_boxes[..., 0] * diagonal
        center_y = encoded_boxes[..., 1] * diagonal
        width = torch.exp(encoded_boxes[..., 4].clamp(-5.0, 5.0)) * \
            self.anchor_width
        length = torch.exp(encoded_boxes[..., 5].clamp(-5.0, 5.0)) * \
            self.anchor_length
        yaw = encoded_boxes[..., 6] + anchor_yaws

        x_sign = encoded_boxes.new_tensor([0.5, 0.5, -0.5, -0.5])
        y_sign = encoded_boxes.new_tensor([0.5, -0.5, -0.5, 0.5])
        local_x = length.unsqueeze(-1) * x_sign
        local_y = width.unsqueeze(-1) * y_sign
        cosine = torch.cos(yaw).unsqueeze(-1)
        sine = torch.sin(yaw).unsqueeze(-1)
        corner_x = center_x.unsqueeze(-1) + local_x * cosine - \
            local_y * sine
        corner_y = center_y.unsqueeze(-1) + local_x * sine + \
            local_y * cosine
        return torch.stack((corner_x, corner_y), dim=-1)

    def _corner_localization_loss(self, predictions, targets, weights):
        prediction_corners = self._decode_bev_corners(predictions)
        target_corners = self._decode_bev_corners(targets)
        direct = WeightedSmoothL1Loss.smooth_l1_loss(
            prediction_corners - target_corners, self.corner_beta).mean(
                dim=(-1, -2))
        flipped_target = torch.roll(target_corners, shifts=2, dims=-2)
        flipped = WeightedSmoothL1Loss.smooth_l1_loss(
            prediction_corners - flipped_target, self.corner_beta).mean(
                dim=(-1, -2))
        best_assignment = torch.where(direct <= flipped, direct, flipped)
        return (best_assignment * weights).sum() / predictions.shape[0]

    def forward(self, output_dict, target_dict, prefix=''):
        rm = output_dict['rm{}'.format(prefix)].float()
        psm = output_dict['psm{}'.format(prefix)].float()
        targets = target_dict['targets'].float()

        cls_preds = psm.permute(0, 2, 3, 1).contiguous()
        positive_labels = target_dict['pos_equal_one'].view(
            psm.shape[0], -1).contiguous()
        positives = positive_labels > 0
        if 'neg_equal_one' in target_dict:
            negative_labels = target_dict['neg_equal_one'].view(
                psm.shape[0], -1).contiguous()
            negatives = negative_labels > 0
        else:
            negatives = positive_labels == 0

        cls_weights = (negatives.float() + positives.float())
        reg_weights = positives.float()
        normalizer = positives.sum(1, keepdim=True).float().clamp_min(1.0)
        cls_weights = cls_weights / normalizer
        reg_weights = reg_weights / normalizer

        cls_targets = positive_labels.long()
        one_hot_targets = torch.zeros(
            *list(cls_targets.shape), 2,
            dtype=cls_preds.dtype, device=cls_targets.device)
        one_hot_targets.scatter_(
            -1, cls_targets.unsqueeze(dim=-1), 1.0)
        cls_preds = cls_preds.view(psm.shape[0], -1, 1)
        cls_loss = self.cls_loss_func(
            cls_preds, one_hot_targets[..., 1:], cls_weights).sum()
        conf_loss = cls_loss / psm.shape[0] * self.cls_weight

        raw_rm = rm.permute(0, 2, 3, 1).contiguous().view(
            rm.size(0), -1, 7)
        raw_targets = targets.view(targets.size(0), -1, 7)
        box_preds_sin, reg_targets_sin = self.add_sin_difference(
            raw_rm, raw_targets)
        loc_loss = self.reg_loss_func(
            box_preds_sin, reg_targets_sin, weights=reg_weights).sum()
        reg_loss = loc_loss / raw_rm.shape[0] * self.reg_coe

        corner_loss = reg_loss.new_zeros(())
        if self.corner_weight > 0.0:
            corner_loss = self._corner_localization_loss(
                raw_rm, raw_targets, reg_weights) * self.corner_weight

        flow_loss = output_dict.get(
            'flow_loss', reg_loss.new_zeros(())).float()
        exclusive_loss = output_dict.get(
            'exclusive_loss', reg_loss.new_zeros(())).float()
        total_loss = reg_loss + conf_loss + corner_loss + \
            self.flow_weight * flow_loss + \
            self.exclusive_weight * exclusive_loss

        self.loss_dict.update({
            'total_loss{}'.format(prefix): total_loss,
            'reg_loss{}'.format(prefix): reg_loss,
            'conf_loss{}'.format(prefix): conf_loss,
            'flow_loss{}'.format(prefix): flow_loss,
            'exclusive_loss{}'.format(prefix): exclusive_loss,
            'corner_loss{}'.format(prefix): corner_loss})
        return total_loss

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        total = self.loss_dict['total_loss']
        conf = self.loss_dict['conf_loss']
        reg = self.loss_dict['reg_loss']
        corner = self.loss_dict['corner_loss']
        flow = self.loss_dict.get('flow_loss', total.new_zeros(()))
        exclusive = self.loss_dict.get(
            'exclusive_loss', total.new_zeros(()))
        message = ("[epoch %d][%d/%d], || Loss: %.4f || Conf: %.4f"
                   " || Loc: %.4f || Corner: %.4f || Flow: %.4f"
                   " || Exclusive: %.4f" % (
                       epoch, batch_id + 1, batch_len, total.item(),
                       conf.item(), reg.item(), corner.item(), flow.item(),
                       exclusive.item()))
        if pbar is None:
            print(message)
        else:
            pbar.set_description(message)
        step = epoch * batch_len + batch_id
        writer.add_scalar('Regression_loss', reg.item(), step)
        writer.add_scalar('Confidence_loss', conf.item(), step)
        writer.add_scalar('MACE/Corner_loss', corner.item(), step)
        writer.add_scalar('MACE/Flow_loss', flow.item(), step)
        writer.add_scalar('MACE/Exclusive_loss', exclusive.item(), step)
