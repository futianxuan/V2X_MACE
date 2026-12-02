"""Check a SCOPE/V2X-MACE model checkpoint before resume or evaluation."""
import argparse
import os

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', help='Path to net_epochN.pth')
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)
    state = torch.load(args.checkpoint, map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    if not isinstance(state, dict):
        raise TypeError('Checkpoint is not a state dictionary')
    bad = []
    tensor_count = 0
    parameter_count = 0
    for name, value in state.items():
        if not torch.is_tensor(value):
            continue
        tensor_count += 1
        parameter_count += value.numel()
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            bad.append(name)
    if bad:
        print('BAD checkpoint: {}'.format(args.checkpoint))
        print('Non-finite tensors ({}):'.format(len(bad)))
        for name in bad[:50]:
            print('  {}'.format(name))
        raise SystemExit(2)
    print('OK checkpoint: {}'.format(args.checkpoint))
    print('finite tensors: {}, values: {}'.format(
        tensor_count, parameter_count))


if __name__ == '__main__':
    main()
