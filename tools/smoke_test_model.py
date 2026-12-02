"""End-to-end synthetic forward/backward test for PointPillarScope + V2X-MACE."""
import copy

import numpy as np
import torch

from v2xvit.hypes_yaml.yaml_utils import load_yaml
from v2xvit.loss.point_pillar_loss import PointPillarLoss
from v2xvit.models.point_pillar_scope import PointPillarScope


def make_frame(seed):
    generator = torch.Generator().manual_seed(seed)
    agent_count, voxels_per_agent, max_points = 3, 16, 5
    features, coordinates, counts = [], [], []
    for agent in range(agent_count):
        features.append(torch.randn(voxels_per_agent, max_points, 4,
                                    generator=generator))
        count = torch.randint(1, max_points + 1, (voxels_per_agent,),
                              generator=generator)
        counts.append(count)
        coord = torch.zeros(voxels_per_agent, 4, dtype=torch.long)
        coord[:, 0] = agent
        coord[:, 2] = torch.randint(0, 24, (voxels_per_agent,),
                                    generator=generator)
        coord[:, 3] = torch.randint(0, 32, (voxels_per_agent,),
                                    generator=generator)
        coordinates.append(coord)

    pairwise = torch.eye(4).view(1, 1, 1, 4, 4).repeat(1, 5, 5, 1, 1)
    prior = torch.zeros(1, 5, 3)
    prior[0, :3, 1] = torch.tensor([0.0, 1.0, 1.0])
    prior[0, :3, 2] = torch.tensor([0.0, 1.0, 0.0])
    return {'ego': {
        'processed_lidar': {
            'voxel_features': torch.cat(features),
            'voxel_coords': torch.cat(coordinates),
            'voxel_num_points': torch.cat(counts)},
        'record_len': torch.tensor([agent_count]),
        'pairwise_t_matrix': pairwise,
        'prior_encoding': prior,
        'agent_ids': [['0', '-1', '1']]
    }}


def main():
    hypes = load_yaml('v2xvit/hypes_yaml/point_pillar_scope.yaml')
    args = copy.deepcopy(hypes['model']['args'])
    # Keep the paper camera branch enabled while omitting images from the
    # synthetic sample. Non-strict mode must silently use ego LiDAR.
    args['camera']['enabled'] = True
    args['camera']['strict'] = False
    args['lidar_range'] = [0.0, 0.0, -3.0, 12.8, 9.6, 1.0]
    args['point_pillar_scatter']['grid_size'] = np.array([32, 24, 1])
    args['mace']['bev_resolution'] = [0.8, 0.8]
    model = PointPillarScope(args)
    model.train()
    frames = [make_frame(3), make_frame(2), make_frame(1)]
    frames[0]['ego']['pffa_target_lidar'] = make_frame(4)['ego'][
        'processed_lidar']
    output = model(frames)
    batch, anchors, height, width = output['psm'].shape
    positive = torch.zeros(batch, height, width, anchors)
    positive[:, height // 2, width // 2, 0] = 1.0
    targets = torch.zeros(batch, height, width, anchors * 7)
    criterion = PointPillarLoss(hypes['loss']['args'])
    loss = criterion(output, {'pos_equal_one': positive, 'targets': targets})
    loss.backward()
    assert output['psm'].shape[0] == 1
    assert output['rm'].shape[0] == 1
    assert torch.isfinite(loss)
    assert output['comm_bytes'].item() > 0
    assert torch.isfinite(output['psm']).all()
    assert torch.isfinite(output['rm']).all()
    print('PointPillarScope V2X-MACE end-to-end smoke test passed')


if __name__ == '__main__':
    main()
