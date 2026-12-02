"""Paper-aligned building blocks for V2X-MACE.

All BEV tensors use ``N x C x H x W``.  The code uses native PyTorch only;
there is no dependency on a separately compiled deformable-attention operator.
Search for ``V2X-MACE`` to find every integration point in the SCOPE baseline.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _attention_fp32(module, query, key, value, **kwargs):
    """Run numerically sensitive attention math in FP32 under CUDA AMP."""
    output_dtype = query.dtype
    if query.is_cuda:
        with torch.cuda.amp.autocast(enabled=False):
            output, weights = module(query.float(), key.float(), value.float(),
                                     **kwargs)
    else:
        output, weights = module(query.float(), key.float(), value.float(),
                                 **kwargs)
    return output.to(output_dtype), weights


def _torch_meshgrid(first, second):
    """Use explicit ij indexing when supported and remain torch-1.x compatible."""
    try:
        return torch.meshgrid(first, second, indexing="ij")
    except TypeError:
        return torch.meshgrid(first, second)


def _meshgrid(height, width, reference):
    """Return an align_corners grid while remaining compatible with torch 1.x."""
    yy, xx = _torch_meshgrid(
        torch.linspace(-1.0, 1.0, height, device=reference.device,
                       dtype=reference.dtype),
        torch.linspace(-1.0, 1.0, width, device=reference.device,
                       dtype=reference.dtype))
    return torch.stack((xx, yy), dim=-1)


def _channel_layer_norm(feature, eps=1e-5):
    """Parameter-free per-pixel channel normalization for NCHW BEV maps."""
    normalized = F.layer_norm(
        feature.permute(0, 2, 3, 1), (feature.shape[1],), eps=eps)
    return normalized.permute(0, 3, 1, 2).contiguous()


def warp_feature(feature, flow):
    """Bilinearly warp a BEV feature using flow measured in grid cells."""
    height, width = feature.shape[-2:]
    scale = flow.new_tensor([max(width - 1, 1) / 2.0,
                             max(height - 1, 1) / 2.0])
    grid = _meshgrid(height, width, feature).unsqueeze(0)
    grid = grid + flow.permute(0, 2, 3, 1) / scale
    return F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=True)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1):
        super(Bottleneck, self).__init__()
        out_channels = channels * self.expansion
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, stride=stride, padding=1,
                      bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels))
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride,
                          bias=False), nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + self.shortcut(x))


class ResNet50MultiScale(nn.Module):
    """Shared ResNet-50 image backbone used by the vehicle camera branch."""
    def __init__(self):
        super(ResNet50MultiScale, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1))
        self.in_channels = 64
        self.layer1 = self._make_layer(64, 3, 1)
        self.layer2 = self._make_layer(128, 4, 2)
        self.layer3 = self._make_layer(256, 6, 2)
        self.layer4 = self._make_layer(512, 3, 2)

    def _make_layer(self, channels, blocks, stride):
        layers = [Bottleneck(self.in_channels, channels, stride)]
        self.in_channels = channels * Bottleneck.expansion
        layers.extend(Bottleneck(self.in_channels, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer1(self.stem(x))
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return (c3, c4, c5)


class SparseCrossAttentionBlock(nn.Module):
    """Sparse camera-token to BEV-query update in paper Eqs. (1)-(2)."""
    def __init__(self, channels, heads, dropout=0.0):
        super(SparseCrossAttentionBlock, self).__init__()
        self.attention = nn.MultiheadAttention(channels, heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, channels * 4), nn.ReLU(True),
                                 nn.Dropout(dropout),
                                 nn.Linear(channels * 4, channels))

    def forward(self, query, key, value):
        # MultiheadAttention uses sequence x batch x channel in torch 1.x.
        update, _ = _attention_fp32(
            self.attention, query, key, value, need_weights=False)
        query = self.norm1(query + update)
        return self.norm2(query + self.ffn(query))


class CameraBEVEncoder(nn.Module):
    """ResNet-50 plus three SCA blocks for vehicle-side camera-to-BEV."""
    def __init__(self, channels=256, heads=8, blocks=3, max_views=8,
                 image_tokens=(8, 14), query_grid=(25, 88), dropout=0.0):
        super(CameraBEVEncoder, self).__init__()
        self.backbone = ResNet50MultiScale()
        self.projections = nn.ModuleList([
            nn.Conv2d(512, channels, 1), nn.Conv2d(1024, channels, 1),
            nn.Conv2d(2048, channels, 1)])
        self.image_tokens = tuple(image_tokens)
        self.query = nn.Parameter(torch.randn(1, channels, query_grid[0],
                                              query_grid[1]) * 0.02)
        self.view_embedding = nn.Embedding(max_views, channels)
        self.scale_embedding = nn.Embedding(3, channels)
        self.image_position = nn.Linear(2, channels)
        self.blocks = nn.ModuleList([
            SparseCrossAttentionBlock(channels, heads, dropout)
            for _ in range(blocks)])

    def forward(self, images, output_size):
        """Encode ``B x V x 3 x Hi x Wi`` normalized RGB images."""
        batch, views = images.shape[:2]
        flat_images = images.reshape(batch * views, *images.shape[2:])
        features = self.backbone(flat_images)
        token_groups = []
        pos_y, pos_x = _torch_meshgrid(
            torch.linspace(-1.0, 1.0, self.image_tokens[0], device=images.device,
                           dtype=images.dtype),
            torch.linspace(-1.0, 1.0, self.image_tokens[1], device=images.device,
                           dtype=images.dtype))
        pos = torch.stack((pos_x, pos_y), dim=-1).reshape(-1, 2)
        pos = self.image_position(pos).view(1, 1, -1, self.query.shape[1])
        view_ids = torch.arange(views, device=images.device)
        view_pos = self.view_embedding(view_ids).view(1, views, 1, -1)
        for scale_index, (feature, projection) in enumerate(zip(features, self.projections)):
            feature = projection(feature)
            feature = F.adaptive_avg_pool2d(feature, self.image_tokens)
            feature = feature.reshape(batch, views, feature.shape[1], -1)
            feature = feature.permute(0, 1, 3, 2)
            scale_pos = self.scale_embedding.weight[scale_index].view(1, 1, 1, -1)
            token_groups.append(feature + pos + view_pos + scale_pos)
        image_tokens = torch.cat(token_groups, dim=2).reshape(batch, -1,
                                                               self.query.shape[1])

        q_height = max(int(math.ceil(float(output_size[0]) / 4.0)), 1)
        q_width = max(int(math.ceil(float(output_size[1]) / 4.0)), 1)
        query = F.interpolate(self.query, size=(q_height, q_width),
                              mode="bilinear", align_corners=True)
        query = query.expand(batch, -1, -1, -1).flatten(2).permute(2, 0, 1)
        key_value = image_tokens.permute(1, 0, 2)
        for block in self.blocks:
            query = block(query, key_value, key_value)
        bev = query.permute(1, 2, 0).reshape(batch, -1, q_height, q_width)
        return F.interpolate(bev, size=output_size, mode="bilinear",
                             align_corners=True)


class PredictiveFeatureFlowAlignment(nn.Module):
    """PFFA in paper Eqs. (3)-(6)."""
    def __init__(self, channels, history=2, max_flow=8.0, max_delay=5.0):
        super(PredictiveFeatureFlowAlignment, self).__init__()
        self.history = history
        self.max_flow = float(max_flow)
        self.max_delay = float(max_delay)
        hidden = max(channels // 2, 32)
        self.generator = nn.Sequential(
            nn.Conv2d(channels * history, hidden, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(hidden, 3, 3, padding=1))
        nn.init.zeros_(self.generator[-1].weight)
        nn.init.zeros_(self.generator[-1].bias)

    def forward(self, history_features, delta_t=1.0, target=None):
        if not history_features:
            raise ValueError("PFFA requires at least one collaborator history")
        history_features = list(history_features)
        while len(history_features) < self.history:
            history_features.insert(0, history_features[0])
        history_features = history_features[-self.history:]
        prediction = self.generator(torch.cat(history_features, dim=1))
        flow = torch.tanh(prediction[:, :2]) * self.max_flow
        scale = torch.sigmoid(prediction[:, 2:]) * 2.0
        if not torch.is_tensor(delta_t):
            delta_t = flow.new_tensor(delta_t)
        delta_t = delta_t.to(device=flow.device, dtype=flow.dtype).clamp(
            0.0, self.max_delay)
        while delta_t.dim() < flow.dim():
            delta_t = delta_t.unsqueeze(-1)
        aligned = warp_feature(history_features[-1], flow * delta_t) * scale
        aligned = _channel_layer_norm(aligned)
        flow_loss = aligned.new_zeros(())
        if target is not None:
            similarity = F.cosine_similarity(
                aligned.float().flatten(1),
                target.detach().float().flatten(1), dim=1, eps=1e-8)
            flow_loss = (1.0 - similarity).mean()
        return aligned, flow, scale, flow_loss


class GatedMotionUnit(nn.Module):
    """Motion-enhanced mechanism in paper Eqs. (7)-(10)."""
    def __init__(self, channels, deform_kernel=7, offset_limit=8.0):
        super(GatedMotionUnit, self).__init__()
        self.offset_limit = float(offset_limit)
        self.offset = nn.Conv2d(channels, 2, 3, padding=1)
        self.deform_filter = nn.Conv2d(channels, channels, deform_kernel,
                                       padding=deform_kernel // 2)
        reduced = max(channels // 8, 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels * 2, reduced, 1),
            nn.ReLU(True), nn.Conv2d(reduced, channels, 1))
        self.spatial_gate = nn.Conv2d(channels * 2, 1, 7, padding=3)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def step(self, previous, current, hidden):
        motion = current - previous
        offset = torch.tanh(self.offset(motion)) * self.offset_limit
        aligned = self.deform_filter(warp_feature(hidden, offset))
        # Fuse aligned memory with the current observation. The old update
        # used current only for offset prediction and lost current geometry.
        joined = torch.cat((aligned, current), dim=1)
        gate = torch.sigmoid(
            self.channel_gate(joined) + self.spatial_gate(joined))
        return _channel_layer_norm(
            gate * current + (1.0 - gate) * aligned)

    def forward(self, sequence):
        if not sequence:
            raise ValueError("GMU requires a non-empty ego feature sequence")
        hidden = sequence[0]
        for index in range(1, len(sequence)):
            hidden = self.step(sequence[index - 1], sequence[index], hidden)
        return hidden


class EgoComplementarySparseTransmission(nn.Module):
    """ECST in paper Eqs. (11)-(16), plus feature-exclusive supervision."""
    def __init__(self, channels, anchor_number=2, threshold=0.01,
                 hsic_samples=256, feature_bytes=4, index_bytes=4,
                 metadata_bytes=64):
        super(EgoComplementarySparseTransmission, self).__init__()
        self.threshold = threshold
        self.hsic_samples = hsic_samples
        self.feature_bytes = feature_bytes
        self.index_bytes = index_bytes
        self.metadata_bytes = metadata_bytes
        self.request = nn.Conv2d(channels, channels, 1)
        self.signature = nn.Conv2d(channels, channels, 1)
        self.importance_fallback = nn.Conv2d(channels, anchor_number, 1)
        self.graph_weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def _hsic(self, x, y):
        # Stable normalized linear HSIC. Clamp the energy before sqrt so the
        # all-zero sparse mask has a finite backward derivative.
        x = x.float().flatten(2).transpose(1, 2)
        y = y.float().flatten(2).transpose(1, 2)
        if x.shape[1] > self.hsic_samples:
            indices = torch.linspace(
                0, x.shape[1] - 1, self.hsic_samples,
                device=x.device).long()
            x, y = x[:, indices], y[:, indices]
        x = x - x.mean(1, keepdim=True)
        y = y - y.mean(1, keepdim=True)
        x_scale = x.detach().abs().reshape(x.shape[0], -1).max(1)[0]
        y_scale = y.detach().abs().reshape(y.shape[0], -1).max(1)[0]
        x = x / x_scale.view(-1, 1, 1).clamp_min(1e-6)
        y = y / y_scale.view(-1, 1, 1).clamp_min(1e-6)
        cross = torch.bmm(x.transpose(1, 2), y)
        self_x = torch.bmm(x.transpose(1, 2), x)
        self_y = torch.bmm(y.transpose(1, 2), y)
        numerator = cross.square().sum(dim=(1, 2))
        energy = (self_x.square().sum(dim=(1, 2)) *
                  self_y.square().sum(dim=(1, 2))).clamp_min(1e-12)
        denominator = torch.sqrt(energy)
        return (numerator / denominator).clamp(0.0, 1.0).mean()

    def forward(self, ego, collaborators, collaborator_logits=None):
        if collaborators.shape[0] == 0:
            empty = ego.new_zeros((0, 1, *ego.shape[-2:]))
            zero = ego.new_zeros(())
            return collaborators, empty, zero, zero, zero
        request = self.request(ego)
        signature = self.signature(collaborators)
        request_unit = F.normalize(request.float(), dim=1, eps=1e-6)
        signature_unit = F.normalize(signature.float(), dim=1, eps=1e-6)
        graph_weight = torch.tanh(self.graph_weight.float())
        attention_logits = (
            request_unit * graph_weight * signature_unit
        ).sum(1, keepdim=True)
        attention = torch.sigmoid(attention_logits.clamp(-20.0, 20.0))
        if collaborator_logits is None:
            logits = self.importance_fallback(collaborators)
        else:
            logits = collaborator_logits
        importance = logits.float().sigmoid().max(dim=1, keepdim=True)[0]
        scores = attention * importance
        hard_mask = (scores >= self.threshold).to(scores.dtype)
        training_mask = hard_mask + scores - scores.detach()
        sparse = collaborators * training_mask.to(collaborators.dtype)
        rate = hard_mask.mean()
        exclusive_loss = self._hsic(ego.expand_as(sparse), sparse)
        selected = hard_mask.detach().sum()
        request_bytes = request[0].numel() * self.feature_bytes
        payload_bytes = selected * (
            collaborators.shape[1] * self.feature_bytes + self.index_bytes)
        communication_bytes = (
            payload_bytes + request_bytes + self.metadata_bytes)
        return (sparse, hard_mask.to(collaborators.dtype), rate,
                exclusive_loss, communication_bytes)


class MetricPositionEmbedding(nn.Module):
    """Branch-specific unified metric BEV positional encoding, Eqs. (17)-(18)."""
    def __init__(self, channels, origin, resolution, height):
        super(MetricPositionEmbedding, self).__init__()
        self.origin = tuple(origin)
        self.resolution = tuple(resolution)
        self.height = float(height)
        self.mlp = nn.Sequential(
            nn.Linear(3, channels), nn.ReLU(True),
            nn.Linear(channels, channels))
        self.norm = nn.LayerNorm(channels)

    def forward(self, feature):
        height, width = feature.shape[-2:]
        y = self.origin[1] + (
            torch.arange(height, device=feature.device,
                         dtype=feature.dtype) + 0.5) * self.resolution[1]
        x = self.origin[0] + (
            torch.arange(width, device=feature.device,
                         dtype=feature.dtype) + 0.5) * self.resolution[0]
        yy, xx = _torch_meshgrid(y, x)
        zz = torch.full_like(xx, self.height)
        points = torch.stack((xx, yy, zz), dim=-1)
        embedding = self.norm(self.mlp(points))
        return embedding.permute(2, 0, 1).unsqueeze(0)


class DeformableCrossAgentAttention(nn.Module):
    """Memory-bounded multi-head, multi-point deformable attention, Eq. (28)."""
    def __init__(self, channels, heads=8, samples=15, offset_limit=8.0,
                 sample_chunk=1):
        super(DeformableCrossAgentAttention, self).__init__()
        if channels % heads:
            raise ValueError("DHFF channels must be divisible by heads")
        self.heads = heads
        self.samples = samples
        self.head_dim = channels // heads
        self.offset_limit = float(offset_limit)
        self.sample_chunk = sample_chunk
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.offsets = nn.Conv2d(channels, heads * samples * 2, 3, padding=1)
        self.output = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)

    def _sample_chunk(self, tensor, grids, start, end):
        # tensor: N x D x H x W; grids: S x H x W x 2
        agents = tensor.shape[0]
        chosen = grids[start:end]
        count = chosen.shape[0]
        expanded_tensor = tensor.unsqueeze(1).expand(-1, count, -1, -1, -1)
        expanded_tensor = expanded_tensor.reshape(agents * count, *tensor.shape[1:])
        expanded_grid = chosen.unsqueeze(0).expand(agents, -1, -1, -1, -1)
        expanded_grid = expanded_grid.reshape(agents * count, *chosen.shape[1:])
        sampled = F.grid_sample(expanded_tensor, expanded_grid, mode="bilinear",
                                padding_mode="zeros", align_corners=True)
        return sampled.reshape(agents, count, *sampled.shape[1:])

    def forward(self, fused, neighbors, neighbor_masks=None):
        if neighbors.shape[0] == 0:
            return fused.new_zeros(fused.shape)
        height, width = fused.shape[-2:]
        query = self.query(fused).view(1, self.heads, self.head_dim, height, width)
        key = self.key(neighbors).view(neighbors.shape[0], self.heads,
                                       self.head_dim, height, width)
        value = self.value(neighbors).view(neighbors.shape[0], self.heads,
                                           self.head_dim, height, width)
        offsets = self.offsets(fused).view(1, self.heads, self.samples, 2,
                                           height, width)
        offsets = torch.tanh(offsets) * self.offset_limit
        normalizer = offsets.new_tensor([max(width - 1, 1) / 2.0,
                                         max(height - 1, 1) / 2.0])
        base = _meshgrid(height, width, fused)
        head_outputs = []
        for head in range(self.heads):
            grids = base.unsqueeze(0) + offsets[0, head].permute(0, 2, 3, 1) / normalizer
            score_chunks, valid_chunks = [], []
            for start in range(0, self.samples, self.sample_chunk):
                end = min(start + self.sample_chunk, self.samples)
                sampled_key = self._sample_chunk(key[:, head], grids, start, end)
                # Sparse masks can leave every sample invalid at a location.
                # Keep score/normalization math in FP32: in FP16, the former
                # 1e-8 denominator underflows to zero and creates 0/0 NaNs.
                scores = (sampled_key.float() *
                          query[:, head].float().unsqueeze(1)).sum(2)
                scores = scores / math.sqrt(float(self.head_dim))
                valid = ((grids[start:end, ..., 0].abs() <= 1.0) &
                         (grids[start:end, ..., 1].abs() <= 1.0))
                valid = valid.unsqueeze(0).expand(neighbors.shape[0], -1, -1, -1)
                if neighbor_masks is not None:
                    sampled_mask = self._sample_chunk(neighbor_masks, grids, start, end)
                    valid = valid & (sampled_mask.squeeze(2) > 0.5)
                score_chunks.append(scores)
                valid_chunks.append(valid)
            scores = torch.cat(score_chunks, dim=1)
            valid = torch.cat(valid_chunks, dim=1)
            flat_scores = scores.reshape(-1, height, width)
            flat_valid = valid.reshape(-1, height, width)
            weights = torch.softmax(
                flat_scores.float().masked_fill(~flat_valid, -1e4), dim=0)
            weights = weights * flat_valid.float()
            weights = weights / weights.sum(0, keepdim=True).clamp_min(1e-6)
            weights = weights.view(neighbors.shape[0], self.samples,
                                   height, width).to(value.dtype)

            output = fused.new_zeros((1, self.head_dim, height, width))
            for start in range(0, self.samples, self.sample_chunk):
                end = min(start + self.sample_chunk, self.samples)
                sampled_value = self._sample_chunk(value[:, head], grids, start, end)
                chunk_weight = weights[:, start:end].unsqueeze(2)
                output = output + (sampled_value * chunk_weight).sum((0, 1), keepdim=False).unsqueeze(0)
            head_outputs.append(output)
        return self.output(torch.cat(head_outputs, dim=1))


class LocalGlobalRefinement(nn.Module):
    """Efficient local-window plus axial global self-attention."""
    def __init__(self, channels, heads=8, window=4):
        super(LocalGlobalRefinement, self).__init__()
        self.window = window
        self.local_attention = nn.MultiheadAttention(channels, heads)
        self.global_attention = nn.MultiheadAttention(channels, heads)
        self.norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Conv2d(channels, channels * 2, 1), nn.ReLU(True),
                                 nn.Conv2d(channels * 2, channels, 1))

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        window = self.window
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        x = F.pad(feature, (0, pad_w, 0, pad_h))
        padded_h, padded_w = x.shape[-2:]
        nh, nw = padded_h // window, padded_w // window
        windows = x.view(batch, channels, nh, window, nw, window)
        windows = windows.permute(3, 5, 0, 2, 4, 1).reshape(window * window,
                                                             batch * nh * nw,
                                                             channels)
        local, _ = _attention_fp32(
            self.local_attention, windows, windows, windows,
            need_weights=False)
        local = self.norm(windows + local)
        local = local.view(window, window, batch, nh, nw, channels)
        local = local.permute(2, 5, 3, 0, 4, 1).reshape(batch, channels,
                                                         padded_h, padded_w)

        pooled = F.avg_pool2d(local, window, stride=window)
        rows = pooled.permute(3, 0, 2, 1).reshape(nw, batch * nh, channels)
        rows, _ = _attention_fp32(
            self.global_attention, rows, rows, rows, need_weights=False)
        rows = rows.view(nw, batch, nh, channels).permute(1, 3, 2, 0)
        columns = rows.permute(2, 0, 3, 1).reshape(nh, batch * nw, channels)
        columns, _ = _attention_fp32(
            self.global_attention, columns, columns, columns,
            need_weights=False)
        global_context = columns.view(nh, batch, nw, channels).permute(1, 3, 0, 2)
        global_context = F.interpolate(global_context, size=(padded_h, padded_w),
                                       mode="bilinear", align_corners=True)
        refined = local + global_context
        refined = refined + self.ffn(refined)
        # Post-normalize the residual output.  Without this final norm the
        # recurrent/fusion feature scale can grow across optimizer steps until
        # subsequent AMP heads overflow, even while the scalar loss is finite.
        refined = self.norm(refined.permute(0, 2, 3, 1))
        refined = refined.permute(0, 3, 1, 2).contiguous()
        return refined[:, :, :height, :width]


class DualStageHeterogeneousFeatureFusion(nn.Module):
    """Complete DHFF pipeline in paper Eqs. (17)-(29) and Fig. 5."""
    def __init__(self, channels, heads=8, samples=15, window=4,
                 origin=(-140.8, -40.0), resolution=(0.8, 0.8),
                 heights=(1.5, 0.0, 1.5), use_local_global=True):
        super(DualStageHeterogeneousFeatureFusion, self).__init__()
        self.ego_position = MetricPositionEmbedding(channels, origin, resolution,
                                                     heights[0])
        self.infra_position = MetricPositionEmbedding(channels, origin, resolution,
                                                       heights[1])
        self.vehicle_position = MetricPositionEmbedding(channels, origin, resolution,
                                                         heights[2])
        self.ego_query = nn.Conv2d(channels, channels, 1)
        self.infra_key = nn.Conv2d(channels, channels, 1)
        self.infra_value = nn.Conv2d(channels, channels, 1)
        self.infrastructure_attention = nn.MultiheadAttention(channels, heads)
        self.fusion_norm = nn.LayerNorm(channels)
        self.fusion_ffn = nn.Sequential(nn.Linear(channels, channels * 2),
                                        nn.ReLU(True), nn.Linear(channels * 2, channels))
        self.deformable = DeformableCrossAgentAttention(channels, heads, samples)
        self.local_global = LocalGlobalRefinement(channels, heads, window)
        self.use_local_global = use_local_global

    def _infrastructure_fusion(self, ego, infrastructure, masks):
        if infrastructure.shape[0] == 0:
            return ego
        selected = masks.bool().any(dim=0).squeeze(0)
        if not selected.any():
            return ego
        ego_pos = self.ego_position(ego)
        infra_pos = self.infra_position(infrastructure)
        query_map = self.ego_query(ego) + ego_pos
        key_map = self.infra_key(infrastructure) + infra_pos
        value_map = self.infra_value(infrastructure) + infra_pos
        # K selected locations are independent batches; source length is the
        # number of infrastructure agents at that metric BEV location.
        query = query_map[0, :, selected].transpose(0, 1).unsqueeze(0)
        key = key_map[:, :, selected].permute(0, 2, 1)
        value = value_map[:, :, selected].permute(0, 2, 1)
        key_padding = ~masks[:, 0, selected].transpose(0, 1).bool()
        update, _ = _attention_fp32(
            self.infrastructure_attention, query, key, value,
            key_padding_mask=key_padding, need_weights=False)
        tokens = self.fusion_norm(query + update)
        tokens = self.fusion_norm(tokens + self.fusion_ffn(tokens))
        result = ego.clone()
        result[0, :, selected] = tokens.squeeze(0).transpose(0, 1)
        return result

    def forward(self, ego, infrastructure, infrastructure_masks,
                vehicles=None, vehicle_masks=None):
        fused = self._infrastructure_fusion(ego, infrastructure,
                                            infrastructure_masks)
        if vehicles is not None and vehicles.shape[0]:
            vehicle_pos = self.vehicle_position(vehicles)
            update = self.deformable(fused + self.ego_position(fused),
                                     vehicles + vehicle_pos, vehicle_masks)
            fused = fused + update
        return self.local_global(fused) if self.use_local_global else fused


class V2XMACE(nn.Module):
    """Scene-level orchestration of MEM, PFFA, ECST and DHFF."""
    def __init__(self, channels, anchor_number=2, history=2, threshold=0.01,
                 heads=8, samples=15, gmu_kernel=7, window=4,
                 origin=(-140.8, -40.0), resolution=(0.8, 0.8),
                 heights=(1.5, 0.0, 1.5), ablation=None):
        super(V2XMACE, self).__init__()
        ablation = {} if ablation is None else ablation
        self.use_pffa = ablation.get('pffa', True)
        self.use_mem = ablation.get('mem', True)
        self.use_ecst = ablation.get('ecst', True)
        self.use_dhff = ablation.get('dhff', True)
        self.use_exclusive = ablation.get('exclusive_supervision', True)
        self.use_neighbor_refinement = ablation.get('neighbor_refinement', True)
        self.pffa = PredictiveFeatureFlowAlignment(channels, history)
        self.gmu = GatedMotionUnit(channels, gmu_kernel)
        self.ecst = EgoComplementarySparseTransmission(
            channels, anchor_number, threshold)
        self.dhff = DualStageHeterogeneousFeatureFusion(
            channels, heads, samples, window, origin, resolution, heights,
            ablation.get('local_global', True))

    @staticmethod
    def _masked_mean_fusion(ego, collaborators, masks):
        """Parameter-free fallback used when DHFF is ablated.

        Dense transmission uses all-one masks. ECST uses its sparse masks.
        """
        if collaborators.shape[0] == 0:
            return ego

        weights = masks.to(collaborators.dtype)
        weighted = collaborators * weights
        numerator = ego + weighted.sum(dim=0, keepdim=True)
        denominator = 1.0 + weights.sum(dim=0, keepdim=True)
        return numerator / denominator.clamp_min(1.0)

    def forward(self, current, history, confidence, infrastructure_flags,
                delta_t=None, history_valid=None, flow_targets=None):
        # Normalize LiDAR/camera BEV features at the MACE boundary.  This
        # gives both modalities a common scale and prevents recurrent feature
        # growth from propagating back into the shared backbone.
        current = _channel_layer_norm(current.float())
        history = [_channel_layer_norm(frame.float()) for frame in history]
        # MEM is the vehicle-side ego memory bank (paper Sec. II-C).
        ego_sequence = []
        for frame_index, frame in enumerate(history):
            if history_valid is None or bool(history_valid[frame_index][0]):
                ego_sequence.append(frame[0:1])
        ego_sequence.append(current[0:1])
        enhanced_ego = self.gmu(ego_sequence) if self.use_mem else current[0:1]

        collaborator_features, flow_losses = [], []
        for agent in range(1, current.shape[0]):
            agent_history = []
            for frame_index, frame in enumerate(history):
                valid = history_valid is None or bool(history_valid[frame_index][agent])
                if valid:
                    agent_history.append(frame[agent:agent + 1])
            delay = (current.new_zeros(1) if delta_t is None else
                     delta_t[agent:agent + 1])
            # The latest received collaborator observation is current[agent].
            # Older code passed only preceding dataset frames to PFFA and thus
            # discarded the current collaborator even when delay == 0.  The
            # paper's sequence ends at t0, so append that latest observation
            # and bypass prediction entirely for synchronous input.
            has_delay = bool((delay.detach().abs() > 1e-6).any())
            if agent_history and self.use_pffa and has_delay:
                pffa_sequence = agent_history + [current[agent:agent + 1]]
                target = (current[agent:agent + 1] if flow_targets is None else
                           flow_targets[agent:agent + 1])
                aligned, _, _, flow_loss = self.pffa(
                    pffa_sequence, delay, target=target)
                collaborator_features.append(aligned)
                flow_losses.append(flow_loss)
            else:
                collaborator_features.append(current[agent:agent + 1])
        if collaborator_features:
            collaborators = torch.cat(collaborator_features, dim=0)
        else:
            collaborators = current[:0]
        # Detection confidence supervises ECST selection, but the hard/STE
        # communication mask must not feed its auxiliary gradient back into
        # the shared dense classification head.
        logits = (confidence[1:current.shape[0]].detach()
                  if confidence is not None else None)
        if self.use_ecst:
            sparse, masks, rate, exclusive_loss, communication_bytes = self.ecst(
                enhanced_ego, collaborators, logits)
        else:
            sparse = collaborators
            masks = collaborators.new_ones((collaborators.shape[0], 1,
                                            *collaborators.shape[-2:]))
            rate = current.new_tensor(1.0 if collaborators.shape[0] else 0.0)
            exclusive_loss = current.new_zeros(())
            communication_bytes = current.new_tensor(
                float(collaborators.numel() * 4))
        if not self.use_exclusive:
            exclusive_loss = exclusive_loss * 0.0

        flags = infrastructure_flags[1:current.shape[0]].bool()
        infrastructure = sparse[flags]
        infrastructure_masks = masks[flags]
        vehicles = sparse[~flags]
        vehicle_masks = masks[~flags]
        if not self.use_neighbor_refinement:
            vehicles = vehicles[:0]
            vehicle_masks = vehicle_masks[:0]
        if self.use_dhff:
            fused = self.dhff(
                enhanced_ego,
                infrastructure,
                infrastructure_masks,
                vehicles,
                vehicle_masks)
        else:
            # Use all transmitted agents regardless of semantic role.
            fused = self._masked_mean_fusion(
                enhanced_ego, sparse, masks)
        flow_loss = (torch.stack(flow_losses).mean() if flow_losses
                     else current.new_zeros(()))
        return fused, {
            "flow_loss": flow_loss,
            "exclusive_loss": exclusive_loss,
            "comm_rate": rate,
            "comm_bytes": communication_bytes,
            "communication_mask": masks
        }
