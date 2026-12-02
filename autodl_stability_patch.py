"""Apply the numerically-stable V2X-MACE patch without exact text matching.

The patch replaces complete class/method regions, so it is insensitive to
comments, whitespace and earlier partial hotfixes.  It is also idempotent.
"""
from pathlib import Path
import shutil


PATH = Path("v2xvit/models/mace_modules.py")
BACKUP = Path(str(PATH) + ".before_stability_patch")


def replace_region(source, start_marker, end_marker, replacement, start_at=0):
    start = source.index(start_marker, start_at)
    end = source.index(end_marker, start + len(start_marker))
    return source[:start] + replacement.rstrip() + "\n\n\n" + source[end:]


def main():
    if not PATH.exists():
        raise SystemExit("Run this script from the SCOPE_V2X_MACE_AutoDL root")
    if not BACKUP.exists():
        shutil.copy2(str(PATH), str(BACKUP))

    text = PATH.read_text()

    if "def _channel_layer_norm(" not in text:
        position = text.index("def warp_feature")
        helper = '''def _channel_layer_norm(feature, eps=1e-5):
    """Parameter-free per-pixel channel normalization for NCHW maps."""
    normalized = F.layer_norm(
        feature.permute(0, 2, 3, 1),
        (feature.shape[1],),
        eps=eps
    )
    return normalized.permute(0, 3, 1, 2).contiguous()


'''
        text = text[:position] + helper + text[position:]

    pffa = '''class PredictiveFeatureFlowAlignment(nn.Module):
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
        return aligned, flow, scale, flow_loss'''
    text = replace_region(
        text, "class PredictiveFeatureFlowAlignment", "class GatedMotionUnit",
        pffa)

    gmu = '''class GatedMotionUnit(nn.Module):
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
        joined = torch.cat((aligned, hidden), dim=1)
        gate = torch.sigmoid(
            self.channel_gate(joined) + self.spatial_gate(joined))
        return _channel_layer_norm(
            gate * hidden + (1.0 - gate) * aligned)

    def forward(self, sequence):
        if not sequence:
            raise ValueError("GMU requires a non-empty ego feature sequence")
        hidden = sequence[0]
        for index in range(1, len(sequence)):
            hidden = self.step(sequence[index - 1], sequence[index], hidden)
        return hidden'''
    text = replace_region(
        text, "class GatedMotionUnit", "class EgoComplementarySparseTransmission",
        gmu)

    ecst = '''class EgoComplementarySparseTransmission(nn.Module):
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
                exclusive_loss, communication_bytes)'''
    text = replace_region(
        text, "class EgoComplementarySparseTransmission",
        "class MetricPositionEmbedding", ecst)

    position_embedding = '''class MetricPositionEmbedding(nn.Module):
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
        return embedding.permute(2, 0, 1).unsqueeze(0)'''
    text = replace_region(
        text, "class MetricPositionEmbedding",
        "class DeformableCrossAgentAttention", position_embedding)

    mace_start = text.index("class V2XMACE")
    if "Normalize LiDAR/camera BEV features" not in text[mace_start:]:
        forward_start = text.index("    def forward(self, current", mace_start)
        signature_end = text.index("):", forward_start) + 2
        normalization = '''
        # Normalize LiDAR/camera BEV features at the MACE boundary.
        current = _channel_layer_norm(current.float())
        history = [
            _channel_layer_norm(frame.float()) for frame in history
        ]'''
        text = text[:signature_end] + normalization + text[signature_end:]

    mace_start = text.index("class V2XMACE")
    mace_tail = text[mace_start:]
    bare_confidence = "confidence[1:current.shape[0]]"
    detached_confidence = bare_confidence + ".detach()"
    if detached_confidence not in mace_tail and bare_confidence in mace_tail:
        absolute = mace_start + mace_tail.index(bare_confidence)
        text = (text[:absolute] + detached_confidence +
                text[absolute + len(bare_confidence):])

    PATH.write_text(text)
    print("STABILITY_PATCH_APPLIED")
    print("backup:", BACKUP)


if __name__ == "__main__":
    main()
