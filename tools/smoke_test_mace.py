"""Small CPU forward/backward check for the V2X-MACE modules."""
import torch

from v2xvit.models.mace_modules import CameraBEVEncoder, V2XMACE


def main():
    torch.manual_seed(7)
    model = V2XMACE(channels=32, anchor_number=2, history=2, heads=8)
    current = torch.randn(3, 32, 12, 16, requires_grad=True)
    history = [torch.randn_like(current), torch.randn_like(current)]
    confidence = torch.randn(3, 2, 12, 16)
    infrastructure = torch.tensor([0.0, 1.0, 0.0])
    delay = torch.tensor([1.0, 2.0, 1.0])
    output, auxiliary = model(
        current, history, confidence, infrastructure, delay)
    loss = output.mean() + auxiliary["flow_loss"] + \
        1e-3 * auxiliary["exclusive_loss"]
    loss.backward()
    assert output.shape == (1, 32, 12, 16)
    assert current.grad is not None and torch.isfinite(current.grad).all()
    assert 0.0 <= auxiliary["comm_rate"].item() <= 1.0

    # A synchronous collaborator is already at the current ego timestamp.
    # PFFA must not replace it with an older history frame.
    pffa_calls = []
    hook = model.pffa.register_forward_hook(
        lambda module, inputs, output: pffa_calls.append(True))
    with torch.no_grad():
        model(current.detach(), history, confidence, infrastructure,
              torch.zeros_like(delay))
    hook.remove()
    assert not pffa_calls, 'PFFA must be bypassed when collaborator delay is 0'

    # Vehicle-side ResNet-50 + three sparse cross-attention blocks.
    camera = CameraBEVEncoder(channels=32, heads=8, blocks=3,
                              image_tokens=(3, 4), query_grid=(3, 4))
    camera.train()
    images = torch.randn(1, 2, 3, 64, 96, requires_grad=True)
    camera_bev = camera(images, (12, 16))
    camera_bev.mean().backward()
    assert camera_bev.shape == (1, 32, 12, 16)
    assert images.grad is not None and torch.isfinite(images.grad).all()

    # A single ego agent must bypass communication without producing NaNs.
    ego_only = torch.randn(1, 32, 8, 8, requires_grad=True)
    ego_output, ego_aux = model(
        ego_only, [], torch.randn(1, 2, 8, 8), torch.tensor([0.0]))
    ego_output.mean().backward()
    assert ego_output.shape == ego_only.shape
    assert ego_aux["comm_rate"].item() == 0.0
    assert torch.isfinite(ego_output).all()

    # All independent ablation switches must remain executable.
    ablated = V2XMACE(
        channels=32, anchor_number=2, history=2, heads=8,
        ablation={'pffa': False, 'mem': False, 'ecst': False,
                  'exclusive_supervision': False,
                  'neighbor_refinement': False, 'local_global': False})
    ablated_output, ablated_aux = ablated(
        current.detach(), history, confidence, infrastructure, delay)
    assert ablated_output.shape == (1, 32, 12, 16)
    assert ablated_aux['flow_loss'].item() == 0.0
    assert ablated_aux['exclusive_loss'].item() == 0.0
    print("V2X-MACE smoke test passed")


if __name__ == "__main__":
    main()
