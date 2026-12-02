import argparse
import os
import time

import matplotlib
# AutoDL/SSH containers usually have no desktop display. Agg can save PNGs
# without opening a GUI window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader

import v2xvit.hypes_yaml.yaml_utils as yaml_utils
from v2xvit.tools import train_utils, infrence_utils
from v2xvit.data_utils.datasets import build_dataset
from v2xvit.visualization import vis_utils
from v2xvit.utils import eval_utils

import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy('file_system')


def test_parser():
    """Parse inference and visualization arguments."""
    parser = argparse.ArgumentParser(
        description='SCOPE collaborative perception inference'
    )
    parser.add_argument(
        '--model_dir', type=str, required=True,
        help='Checkpoint directory containing config.yaml and model weights'
    )
    parser.add_argument(
        '--fusion_method', type=str,
        default='intermediate_with_comm',
        choices=['late', 'early', 'intermediate', 'intermediate_with_comm'],
        help='Fusion method used during inference'
    )
    parser.add_argument(
        '--show_vis', action='store_true',
        help='Show Open3D single-frame visualization; requires a GUI display'
    )
    parser.add_argument(
        '--show_sequence', action='store_true',
        help='Show an Open3D visualization sequence; requires a GUI display'
    )
    parser.add_argument(
        '--eval_epoch', type=str, default=None,
        help='Checkpoint epoch number, "loop", or omit to use the last epoch'
    )

    # Visualization is enabled by default, so the original command saves PNGs.
    parser.add_argument(
        '--save_vis', dest='save_vis', action='store_true', default=True,
        help='Save BEV visualization PNGs (enabled by default)'
    )
    parser.add_argument(
        '--no_save_vis', dest='save_vis', action='store_false',
        help='Disable BEV visualization saving'
    )
    parser.add_argument(
        '--save_3d_vis', action='store_true',
        help='Save headless 3D point-cloud visualizations with 3D boxes'
    )
    parser.add_argument(
        '--view_elev', type=float, default=22.0,
        help='Elevation angle of the saved 3D view; default: 22 degrees'
    )
    parser.add_argument(
        '--view_azim', type=float, default=-70.0,
        help='Azimuth angle of the saved 3D view; default: -70 degrees'
    )
    parser.add_argument(
        '--vis_interval', type=int, default=1,
        help='Save one visualization every N test samples; default: 1'
    )
    parser.add_argument(
        '--max_vis', type=int, default=-1,
        help='Maximum number of visualizations to save; -1 saves all samples'
    )
    parser.add_argument(
        '--vis_point_size', type=float, default=0.15,
        help='Point size used in saved BEV images'
    )
    parser.add_argument(
        '--num_workers', type=int, default=10,
        help='Number of DataLoader worker processes; use 0 if workers fail'
    )
    parser.add_argument(
        '--save_npy', action='store_true',
        help='Save prediction, ground truth and point cloud arrays'
    )
    parser.add_argument(
        '--comm_thre', type=float, default=None,
        help='Communication confidence threshold; omit to keep config.yaml value'
    )
    parser.add_argument(
        '--score_thre', type=float, default=None,
        help='Detection score threshold; omit to keep config.yaml value'
    )
    parser.add_argument(
        '--xyz_std', type=float, default=None,
        help='Position-error standard deviation; omit to keep config.yaml value'
    )
    parser.add_argument(
        '--ryp_std', type=float, default=None,
        help='Rotation-error standard deviation; omit to keep config.yaml value'
    )
    return parser.parse_args()


def to_numpy(data):
    """Safely convert tensors/lists/arrays to a detached NumPy array."""
    while isinstance(data, (list, tuple)) and len(data) == 1:
        data = data[0]
    if data is None:
        return None
    if torch.is_tensor(data):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def normalize_point_cloud(origin_lidar):
    """Convert point cloud to an (N, >=3) NumPy array."""
    points = to_numpy(origin_lidar)
    if points is None:
        return np.empty((0, 4), dtype=np.float32)

    # Common shapes are (1, N, 4) and (N, 4).
    while points.ndim > 2 and points.shape[0] == 1:
        points = points[0]
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(
            f'Unsupported origin_lidar shape for visualization: {points.shape}'
        )

    # Some pipelines prepend a batch/CAV index, producing (N, 5).
    if points.shape[1] > 4:
        points = points[:, -4:]
    return points.copy()


def normalize_boxes(box_tensor):
    """Convert box corners to an (N, 8, 3) NumPy array."""
    boxes = to_numpy(box_tensor)
    if boxes is None or boxes.size == 0:
        return np.empty((0, 8, 3), dtype=np.float32)
    if boxes.ndim == 2 and boxes.shape == (8, 3):
        boxes = boxes[None, ...]
    if boxes.ndim != 3 or boxes.shape[1:] != (8, 3):
        raise ValueError(
            f'Expected boxes with shape (N, 8, 3), but got {boxes.shape}'
        )
    return boxes.copy()


def draw_bev_boxes(ax, boxes, color, label, scores=None):
    """Draw the first four box corners in bird's-eye view."""
    for box_index, box in enumerate(boxes):
        # In OpenCOOD, corners 0:4 form one horizontal face. Its x-y polygon
        # is sufficient for a BEV outline.
        corners = box[:4, :2]
        closed = np.vstack((corners, corners[0]))
        ax.plot(closed[:, 0], closed[:, 1], color=color, linewidth=1.2)

        # Emphasize the front edge following the OpenCOOD plotting convention.
        ax.plot(
            corners[[2, 3], 0], corners[[2, 3], 1],
            color=color, linewidth=2.2
        )

        if scores is not None and box_index < len(scores):
            center = corners.mean(axis=0)
            ax.text(
                center[0], center[1], f'{scores[box_index]:.2f}',
                color=color, fontsize=6, ha='center', va='center'
            )


def save_bev_visualization(
        pred_box_tensor,
        pred_score,
        gt_box_tensor,
        origin_lidar,
        lidar_range,
        save_path,
        epoch_id,
        sample_index,
        point_size=0.15):
    """Save a headless-friendly BEV PNG with points, GT and predictions."""
    points = normalize_point_cloud(origin_lidar)
    pred_boxes = normalize_boxes(pred_box_tensor)
    gt_boxes = normalize_boxes(gt_box_tensor)
    scores = to_numpy(pred_score)
    if scores is not None:
        scores = scores.reshape(-1)

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=160)

    # Downsample only for plotting to avoid very large PNG creation time.
    if len(points) > 0:
        max_plot_points = 120000
        stride = max(1, int(np.ceil(len(points) / max_plot_points)))
        plot_points = points[::stride]
        ax.scatter(
            plot_points[:, 0], plot_points[:, 1],
            s=point_size, c='#777777', alpha=0.60,
            linewidths=0, rasterized=True
        )

    draw_bev_boxes(ax, gt_boxes, '#18a558', 'Ground truth')
    draw_bev_boxes(ax, pred_boxes, '#e63946', 'Prediction', scores=scores)

    if lidar_range is not None and len(lidar_range) >= 6:
        ax.set_xlim(float(lidar_range[0]), float(lidar_range[3]))
        ax.set_ylim(float(lidar_range[1]), float(lidar_range[4]))

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(
        f'Epoch {epoch_id} | sample {sample_index:05d} | '
        f'predictions: {len(pred_boxes)} | ground truth: {len(gt_boxes)}'
    )
    ax.grid(True, linewidth=0.35, alpha=0.30)

    legend_items = [
        Line2D([0], [0], color='#e63946', lw=2, label='Prediction'),
        Line2D([0], [0], color='#18a558', lw=2, label='Ground truth'),
        Line2D([0], [0], marker='.', linestyle='None', color='#777777',
               markersize=5, label='LiDAR points')
    ]
    ax.legend(handles=legend_items, loc='upper right')

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)



# Twelve edges of an OpenCOOD 3D box represented by eight corners.
BOX_EDGE_INDICES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7)
)


def draw_3d_boxes(ax, boxes, color, scores=None):
    """Draw complete 3D cuboids using eight corners and twelve edges."""
    for box_index, box in enumerate(boxes):
        for start, end in BOX_EDGE_INDICES:
            ax.plot(
                box[[start, end], 0],
                box[[start, end], 1],
                box[[start, end], 2],
                color=color,
                linewidth=1.15
            )

        # Make the front face easier to identify.
        for start, end in ((2, 3), (6, 7), (2, 6), (3, 7)):
            ax.plot(
                box[[start, end], 0],
                box[[start, end], 1],
                box[[start, end], 2],
                color=color,
                linewidth=2.0
            )

        if scores is not None and box_index < len(scores):
            center = box.mean(axis=0)
            ax.text(
                center[0], center[1], center[2],
                f'{scores[box_index]:.2f}',
                color=color,
                fontsize=6,
                ha='center',
                va='center'
            )


def save_3d_visualization(
        pred_box_tensor,
        pred_score,
        gt_box_tensor,
        origin_lidar,
        lidar_range,
        save_path,
        epoch_id,
        sample_index,
        point_size=0.15,
        elev=22.0,
        azim=-70.0):
    """Save a headless 3D point-cloud PNG with prediction and GT cuboids."""
    points = normalize_point_cloud(origin_lidar)
    pred_boxes = normalize_boxes(pred_box_tensor)
    gt_boxes = normalize_boxes(gt_box_tensor)

    scores = to_numpy(pred_score)
    if scores is not None:
        scores = scores.reshape(-1)

    fig = plt.figure(figsize=(13, 8), dpi=160)
    ax = fig.add_subplot(111, projection='3d')

    # Downsample only for drawing; inference and evaluation remain unchanged.
    if len(points) > 0:
        max_plot_points = 80000
        stride = max(1, int(np.ceil(len(points) / max_plot_points)))
        plot_points = points[::stride]
        ax.scatter(
            plot_points[:, 0],
            plot_points[:, 1],
            plot_points[:, 2],
            s=max(point_size, 0.1),
            c='#777777',
            alpha=0.45,
            linewidths=0,
            depthshade=False,
            rasterized=True
        )

    draw_3d_boxes(ax, gt_boxes, '#18a558')
    draw_3d_boxes(ax, pred_boxes, '#e63946', scores=scores)

    if lidar_range is not None and len(lidar_range) >= 6:
        x_min, y_min, z_min, x_max, y_max, z_max = map(
            float, lidar_range[:6]
        )
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)

        # Keep x/y proportional. Slightly enlarge the visual z dimension so
        # vehicle heights remain visible; axis values are not changed.
        x_span = max(x_max - x_min, 1.0)
        y_span = max(y_max - y_min, 1.0)
        z_span = max(z_max - z_min, 1.0)
        ax.set_box_aspect((x_span, y_span, max(z_span, x_span * 0.08)))

    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_zlabel('z (m)')
    ax.set_title(
        f'3D view | epoch {epoch_id} | sample {sample_index:05d} | '
        f'predictions: {len(pred_boxes)} | ground truth: {len(gt_boxes)}'
    )

    legend_items = [
        Line2D([0], [0], color='#e63946', lw=2, label='Prediction'),
        Line2D([0], [0], color='#18a558', lw=2, label='Ground truth'),
        Line2D(
            [0], [0], marker='.', linestyle='None',
            color='#777777', markersize=5, label='LiDAR points'
        )
    ]
    ax.legend(handles=legend_items, loc='upper right')
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def update_lineset_slots(visualizer, slots, new_linesets, add=False):
    """Safely update fixed Open3D line-set slots, including empty results."""
    empty_lineset = o3d.geometry.LineSet()
    for index, slot in enumerate(slots):
        source = new_linesets[index] if index < len(new_linesets) \
            else empty_lineset
        slots[index] = vis_utils.lineset_assign(slot, source)
        if add:
            visualizer.add_geometry(slots[index])
        else:
            visualizer.update_geometry(slots[index])


def main():
    opt = test_parser()
    assert not (opt.show_vis and opt.show_sequence), (
        'Only one of --show_vis and --show_sequence can be enabled.'
    )
    if opt.vis_interval < 1:
        raise ValueError('--vis_interval must be at least 1')
    if opt.num_workers < 0:
        raise ValueError('--num_workers cannot be negative')
    if opt.max_vis < -1:
        raise ValueError('--max_vis must be -1 or a non-negative integer')

    # In inference mode, load config.yaml from model_dir.
    hypes = yaml_utils.load_yaml(None, opt)
    print(f'Test dataset: {hypes["validate_dir"]}')

    # Only override YAML values when the user explicitly passes an option.
    fusion_args = hypes.get('model', {}).get('args', {}).get(
        'fusion_args', {}
    )
    communication_cfg = fusion_args.get('communication')

    if opt.comm_thre is not None:
        if communication_cfg is None:
            raise KeyError(
                'The selected config has no '
                'model.args.fusion_args.communication section.'
            )
        communication_cfg['thre'] = opt.comm_thre

    target_args = hypes.get('postprocess', {}).get('target_args')
    if target_args is None:
        raise KeyError('config.yaml has no postprocess.target_args section.')
    if opt.score_thre is not None:
        target_args['score_threshold'] = opt.score_thre

    wild_setting = hypes.setdefault('wild_setting', {})
    if opt.xyz_std is not None:
        wild_setting['xyz_std'] = opt.xyz_std
    if opt.ryp_std is not None:
        wild_setting['ryp_std'] = opt.ryp_std

    comm_threshold = (
        float(communication_cfg.get('thre', 0.0))
        if communication_cfg is not None else 0.0
    )
    score_threshold = float(target_args['score_threshold'])
    xyz_std = float(wild_setting.get('xyz_std', 0.0))
    ryp_std = float(wild_setting.get('ryp_std', 0.0))

    lidar_range = hypes.get('postprocess', {}).get(
        'gt_range', hypes.get('preprocess', {}).get('cav_lidar_range')
    )

    print('Dataset Building')
    opencood_dataset = build_dataset(hypes, visualize=True, train=False)
    print(f'{len(opencood_dataset)} test samples found')
    data_loader = DataLoader(
        opencood_dataset,
        batch_size=1,
        num_workers=opt.num_workers,
        collate_fn=opencood_dataset.collate_batch_test,
        shuffle=False,
        pin_memory=False,
        drop_last=False
    )

    print('Creating Model')
    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    print('Loading Model from checkpoint')
    saved_path = opt.model_dir
    last_epoch = train_utils.findLastCheckpoint(saved_path)
    if last_epoch == 0 and opt.eval_epoch is None:
        raise FileNotFoundError(
            f'No net_epoch*.pth checkpoint was found in {saved_path}'
        )

    if opt.eval_epoch == 'loop':
        # Modify this range when multiple checkpoints must be evaluated.
        epoch_id_list = list(range(11, 12))
    elif opt.eval_epoch is None:
        epoch_id_list = [last_epoch]
    else:
        epoch_id_list = [opt.eval_epoch]

    sequence_vis = None
    vis_pcd = None
    vis_aabbs_gt = None
    vis_aabbs_pred = None
    if opt.show_sequence:
        sequence_vis = o3d.visualization.Visualizer()
        sequence_vis.create_window()
        render_option = sequence_vis.get_render_option()
        render_option.background_color = np.asarray([0.05, 0.05, 0.05])
        render_option.point_size = 1.0
        render_option.show_coordinate_frame = True
        vis_pcd = o3d.geometry.PointCloud()
        vis_aabbs_gt = [o3d.geometry.LineSet() for _ in range(50)]
        vis_aabbs_pred = [o3d.geometry.LineSet() for _ in range(50)]

    for epoch_to_load in epoch_id_list:
        epoch_id, model = train_utils.load_saved_model(
            saved_path, model, epoch_to_load
        )
        model.eval()

        result_stat = {
            0.3: {'tp': [], 'fp': [], 'gt': 0},
            0.5: {'tp': [], 'fp': [], 'gt': 0},
            0.7: {'tp': [], 'fp': [], 'gt': 0}
        }
        total_comm_rates = []
        saved_vis_count = 0

        vis_save_dir = None
        if opt.save_vis:
            vis_save_dir = os.path.join(
                saved_path, f'vis_epoch_{epoch_id}'
            )
            os.makedirs(vis_save_dir, exist_ok=True)
            print(f'BEV visualizations will be saved to: {vis_save_dir}')

        vis_3d_save_dir = None
        if opt.save_3d_vis:
            vis_3d_save_dir = os.path.join(
                saved_path, f'vis3d_epoch_{epoch_id}'
            )
            os.makedirs(vis_3d_save_dir, exist_ok=True)
            print(f'3D visualizations will be saved to: {vis_3d_save_dir}')

        npy_save_dir = None
        if opt.save_npy:
            npy_save_dir = os.path.join(saved_path, f'npy_epoch_{epoch_id}')
            os.makedirs(npy_save_dir, exist_ok=True)

        for i, batch_data_list in enumerate(data_loader):
            print(f'Processing sample {i + 1}/{len(data_loader)}')

            with torch.no_grad():
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                batch_data_list = train_utils.to_device(
                    batch_data_list, device
                )
                batch_data = batch_data_list[0]

                if opt.fusion_method == 'late':
                    pred_box_tensor, pred_score, gt_box_tensor = \
                        infrence_utils.inference_late_fusion(
                            batch_data, model, opencood_dataset
                        )
                elif opt.fusion_method == 'early':
                    pred_box_tensor, pred_score, gt_box_tensor = \
                        infrence_utils.inference_early_fusion(
                            batch_data, model, opencood_dataset
                        )
                elif opt.fusion_method == 'intermediate':
                    pred_box_tensor, pred_score, gt_box_tensor = \
                        infrence_utils.inference_intermediate_fusion(
                            batch_data_list, model, opencood_dataset
                        )
                elif opt.fusion_method == 'intermediate_with_comm':
                    pred_box_tensor, pred_score, gt_box_tensor, comm_rate = \
                        infrence_utils.inference_intermediate_fusion_withcomm(
                            batch_data_list, model, opencood_dataset
                        )
                    if torch.is_tensor(comm_rate):
                        total_comm_rates.append(float(comm_rate.detach().cpu()))
                    else:
                        total_comm_rates.append(float(comm_rate))
                else:
                    raise NotImplementedError(
                        f'Unsupported fusion method: {opt.fusion_method}'
                    )

                eval_utils.caluclate_tp_fp(
                    pred_box_tensor, pred_score, gt_box_tensor,
                    result_stat, 0.3
                )
                eval_utils.caluclate_tp_fp(
                    pred_box_tensor, pred_score, gt_box_tensor,
                    result_stat, 0.5
                )
                eval_utils.caluclate_tp_fp(
                    pred_box_tensor, pred_score, gt_box_tensor,
                    result_stat, 0.7
                )

                origin_lidar = batch_data['ego']['origin_lidar']
                origin_lidar_single = origin_lidar
                if torch.is_tensor(origin_lidar) and origin_lidar.ndim > 2:
                    origin_lidar_single = origin_lidar[0]
                elif isinstance(origin_lidar, np.ndarray) and \
                        origin_lidar.ndim > 2:
                    origin_lidar_single = origin_lidar[0]

                # Select samples for visualization. When both BEV and 3D
                # saving are enabled, the same sample index is saved in both
                # directories and counts once toward max_vis.
                should_save_sample = (
                    (opt.save_vis or opt.save_3d_vis)
                    and i % opt.vis_interval == 0
                    and (opt.max_vis < 0 or saved_vis_count < opt.max_vis)
                )
                if should_save_sample:
                    if opt.save_vis:
                        vis_save_path = os.path.join(
                            vis_save_dir, f'{i:05d}.png'
                        )
                        save_bev_visualization(
                            pred_box_tensor=pred_box_tensor,
                            pred_score=pred_score,
                            gt_box_tensor=gt_box_tensor,
                            origin_lidar=origin_lidar,
                            lidar_range=lidar_range,
                            save_path=vis_save_path,
                            epoch_id=epoch_id,
                            sample_index=i,
                            point_size=opt.vis_point_size
                        )

                    if opt.save_3d_vis:
                        vis_3d_save_path = os.path.join(
                            vis_3d_save_dir, f'{i:05d}.png'
                        )
                        save_3d_visualization(
                            pred_box_tensor=pred_box_tensor,
                            pred_score=pred_score,
                            gt_box_tensor=gt_box_tensor,
                            origin_lidar=origin_lidar,
                            lidar_range=lidar_range,
                            save_path=vis_3d_save_path,
                            epoch_id=epoch_id,
                            sample_index=i,
                            point_size=opt.vis_point_size,
                            elev=opt.view_elev,
                            azim=opt.view_azim
                        )

                    saved_vis_count += 1

                if opt.save_npy:
                    infrence_utils.save_prediction_gt(
                        pred_box_tensor,
                        gt_box_tensor,
                        origin_lidar_single,
                        i,
                        npy_save_dir
                    )

                # Optional interactive Open3D mode. Do not use this in a
                # headless AutoDL terminal unless a display is configured.
                if opt.show_vis:
                    opencood_dataset.visualize_result(
                        pred_box_tensor,
                        gt_box_tensor,
                        origin_lidar_single,
                        True,
                        '',
                        dataset=opencood_dataset
                    )

                if opt.show_sequence:
                    pcd, pred_o3d_box, gt_o3d_box = \
                        vis_utils.visualize_inference_sample_dataloader(
                            pred_box_tensor,
                            gt_box_tensor,
                            origin_lidar,
                            vis_pcd,
                            mode='constant'
                        )
                    if i == 0:
                        sequence_vis.add_geometry(pcd)
                        update_lineset_slots(
                            sequence_vis, vis_aabbs_pred,
                            pred_o3d_box, add=True
                        )
                        update_lineset_slots(
                            sequence_vis, vis_aabbs_gt,
                            gt_o3d_box, add=True
                        )
                    else:
                        update_lineset_slots(
                            sequence_vis, vis_aabbs_pred, pred_o3d_box
                        )
                        update_lineset_slots(
                            sequence_vis, vis_aabbs_gt, gt_o3d_box
                        )
                    sequence_vis.update_geometry(pcd)
                    sequence_vis.poll_events()
                    sequence_vis.update_renderer()
                    time.sleep(0.001)

        mean_comm_rate = (
            sum(total_comm_rates) / len(total_comm_rates)
            if total_comm_rates else 0.0
        )
        ap_30, ap_50, ap_70 = eval_utils.eval_final_results(
            result_stat, opt.model_dir
        )

        msg = (
            f'Epoch: {epoch_id} | AP @0.3: {ap_30:.4f} | '
            f'AP @0.5: {ap_50:.4f} | AP @0.7: {ap_70:.4f} | '
            f'comm_rate: {mean_comm_rate:.6f} | '
            f'comm_thre: {comm_threshold:.4f} | '
            f'score_threshold: {score_threshold:.2f} | '
            f'xyz_std: {xyz_std:.1f} | ryp_std: {ryp_std:.1f} | '
            f'visualized_samples: {saved_vis_count} | '
            f'BEV: {opt.save_vis} | 3D: {opt.save_3d_vis}\n'
        )
        with open(os.path.join(saved_path, 'result.txt'), 'a+') as file:
            file.write(msg)
        print(msg)

    if sequence_vis is not None:
        sequence_vis.destroy_window()


if __name__ == '__main__':
    main()