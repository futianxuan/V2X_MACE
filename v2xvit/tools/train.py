import argparse
import gc
import os,sys
import statistics
import copy
import random

import numpy as np

import torch
import os
import tqdm
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

import v2xvit.hypes_yaml.yaml_utils as yaml_utils
from v2xvit.tools import train_utils
from v2xvit.data_utils.datasets import build_dataset


def _report_nonfinite(name, value):
    """Print compact tensor diagnostics without dumping full feature maps."""
    if torch.is_tensor(value):
        if value.is_floating_point():
            finite = torch.isfinite(value.detach())
            bad = int((~finite).sum().item())
            if bad:
                print('[non-finite] {}: {}/{} values, dtype={}, shape={}'.format(
                    name, bad, value.numel(), value.dtype, tuple(value.shape)))
    elif isinstance(value, dict):
        for key, item in value.items():
            _report_nonfinite('{}.{}'.format(name, key), item)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _report_nonfinite('{}[{}]'.format(name, index), item)


def _report_loss_components(criterion):
    for name, value in criterion.loss_dict.items():
        if torch.is_tensor(value) and value.numel() == 1:
            print('[loss] {}={}'.format(name, value.detach().float().item()))


def _nonfinite_gradient_names(model):
    """Return parameter names whose unscaled gradients contain NaN/Inf."""
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and \
                not bool(torch.isfinite(parameter.grad.detach()).all()):
            bad.append(name)
    return bad


def _nonfinite_parameter_names(model):
    """Return parameter names that have already been corrupted."""
    bad = []
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter.detach()).all()):
            bad.append(name)
    return bad


def _nonfinite_buffer_names(model):
    """Return state-buffer names (especially BatchNorm) containing NaN/Inf."""
    bad = []
    for name, value in model.named_buffers():
        if value.is_floating_point() and \
                not bool(torch.isfinite(value.detach()).all()):
            bad.append(name)
    return bad


def _nonfinite_state_names(model):
    """Audit both learned parameters and persistent model buffers."""
    return (_nonfinite_parameter_names(model) +
            _nonfinite_buffer_names(model))


def _snapshot_batchnorm_buffers(model):
    """Snapshot BatchNorm state so a rejected batch can be fully rolled back."""
    snapshots = []
    batchnorm_base = torch.nn.modules.batchnorm._BatchNorm
    for module in model.modules():
        if not isinstance(module, batchnorm_base):
            continue
        values = []
        for attribute in ('running_mean', 'running_var',
                          'num_batches_tracked'):
            value = getattr(module, attribute, None)
            values.append(None if value is None else value.detach().clone())
        snapshots.append((module, values))
    return snapshots


def _restore_batchnorm_buffers(snapshots):
    """Restore running statistics changed by a rejected forward pass."""
    with torch.no_grad():
        for module, values in snapshots:
            for attribute, saved in zip(
                    ('running_mean', 'running_var', 'num_batches_tracked'),
                    values):
                if saved is not None:
                    getattr(module, attribute).copy_(saved)


# def train_parser():
#     parser = argparse.ArgumentParser(description="synthetic data generation")
#     parser.add_argument("--hypes_yaml", type=str, required=True,
#                         help='data generation yaml file needed ')
#     parser.add_argument('--model_dir', default='',
#                         help='Continued training path')
#     parser.add_argument("--half", action='store_true', help="whether train with half precision")
#     opt = parser.parse_args()
#     return opt

def train_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--hypes_yaml",
        type=str,
        default=os.path.join(os.path.dirname(__file__), '..', 'hypes_yaml',
                             'point_pillar_scope.yaml')
    )

    parser.add_argument(
        "--model_dir",
        default=""
    )

    parser.add_argument(
        "--resume_epoch",
        type=int,
        default=None,
        help="Load this exact net_epochN.pth instead of the largest epoch"
    )

    parser.add_argument(
        "--resume_lr",
        type=float,
        default=None,
        help="Restart fine-tuning from a selected checkpoint at this LR"
    )

    parser.add_argument(
        "--restart_scheduler",
        action="store_true",
        help="Restart the configured LR milestones from the resume point"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="DataLoader workers for both training and validation"
    )

    parser.add_argument(
        "--half",
        action="store_true"
    )

    parser.add_argument(
        "--detect_anomaly",
        action="store_true",
        help="Enable expensive autograd anomaly checks for debugging only"
    )

    parser.add_argument(
        "--grad_clip",
        type=float,
        default=5.0,
        help="Maximum gradient norm; set to 0 to disable clipping"
    )

    parser.add_argument(
        "--amp_init_scale",
        type=float,
        default=256.0,
        help="Initial AMP loss scale (lower than the PyTorch default for this loss)"
    )

    parser.add_argument(
        "--max_nonfinite_skips",
        type=int,
        default=3,
        help="Maximum isolated non-finite batches to skip before aborting"
    )

    opt = parser.parse_args()
    return opt


def _prepare_resume_schedule(hypes, init_epoch, restart_scheduler):
    """Shift an epoch-based schedule without calling step before optimizer."""
    if init_epoch <= 0 or restart_scheduler:
        return hypes
    hypes = copy.deepcopy(hypes)
    schedule = hypes['lr_scheduler']
    gamma = float(schedule.get('gamma', 1.0))
    if schedule['core_method'] == 'multistep':
        milestones = list(schedule['step_size'])
        completed = sum(int(milestone) <= init_epoch
                        for milestone in milestones)
        hypes['optimizer']['lr'] *= gamma ** completed
        schedule['step_size'] = [int(milestone) - init_epoch
                                 for milestone in milestones
                                 if int(milestone) > init_epoch]
    elif schedule['core_method'] == 'step':
        step_size = int(schedule['step_size'])
        completed = init_epoch // step_size
        hypes['optimizer']['lr'] *= gamma ** completed
        remainder = init_epoch % step_size
        schedule['step_size'] = step_size - remainder if remainder else step_size
    return hypes


def _atomic_torch_save(value, path):
    """Avoid leaving a partially written checkpoint after interruption."""
    temporary = path + '.tmp'
    torch.save(value, temporary)
    os.replace(temporary, path)


def _restore_training_state(saved_path, epoch, optimizer, scheduler, scaler,
                            reset_optimization):
    state_path = os.path.join(saved_path, 'training_state_latest.pth')
    if reset_optimization or not os.path.isfile(state_path):
        return False
    state = torch.load(state_path, map_location='cpu')
    if int(state.get('epoch', -1)) != int(epoch):
        return False
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    if scaler is not None and state.get('scaler') is not None:
        scaler.load_state_dict(state['scaler'])
    print('restored optimizer/scheduler state at epoch {}'.format(epoch))
    return True

def main():
    opt = train_parser()
    # Anomaly detection turns recoverable AMP overflows into hard failures.
    # Keep it opt-in and let GradScaler skip/reduce overflowing steps normally.
    torch.autograd.set_detect_anomaly(opt.detect_anomaly)
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)
    seed = int(hypes.get('wild_setting', {}).get('seed', 20))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print('Dataset Building')
    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)
    opencood_validate_dataset = build_dataset(hypes,
                                              visualize=False,
                                              train=False)

    train_loader = DataLoader(opencood_train_dataset,
                              batch_size=hypes['train_params']['batch_size'],
                              num_workers=opt.num_workers,
                              collate_fn=opencood_train_dataset.collate_batch_train,
                              shuffle=True,
                              pin_memory=False,
                              drop_last=True)
    val_loader = DataLoader(opencood_validate_dataset,
                            batch_size=hypes['train_params']['batch_size'],
                            num_workers=opt.num_workers,
                            collate_fn=opencood_train_dataset.collate_batch_train,
                            shuffle=False,
                            pin_memory=False,
                            drop_last=True)

    print('Creating Model')
    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # we assume gpu is necessary
    if torch.cuda.is_available():
        model.to(device)

    # if we want to train from last checkpoint.
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(
            saved_path, model, opt.resume_epoch)

    else:
        init_epoch = 0
        # if we train the model from scratch, we need to create a folder
        # to save the model,
        saved_path = train_utils.setup_train(hypes)

    # A user-specified resume LR intentionally begins a new fine-tuning
    # schedule.  Otherwise preserve the absolute paper milestones.
    restart_scheduler = opt.restart_scheduler or opt.resume_lr is not None
    hypes = _prepare_resume_schedule(
        hypes, init_epoch, restart_scheduler)
    if opt.resume_lr is not None:
        if opt.resume_lr <= 0:
            raise ValueError('--resume_lr must be positive')
        hypes['optimizer']['lr'] = opt.resume_lr

    # define the loss and optimization only after checkpoint selection and
    # effective resume schedule have been finalized.
    criterion = train_utils.create_loss(hypes)
    optimizer = train_utils.setup_optimizer(hypes, model)
    scheduler = train_utils.setup_lr_schedular(hypes, optimizer)

    # record training
    writer = SummaryWriter(saved_path)

    # half precision training
    if opt.half:
        # Keep the scale close to the explicitly selected stable value.  The
        # default 2000-step growth repeatedly raised 128 to 512/1024 and made
        # otherwise finite PillarVFE gradients overflow.
        scaler = torch.cuda.amp.GradScaler(
            init_scale=opt.amp_init_scale,
            growth_interval=1000000)
    else:
        scaler = None
    if opt.model_dir:
        _restore_training_state(
            saved_path, init_epoch, optimizer, scheduler, scaler,
            reset_optimization=restart_scheduler)
    nonfinite_skips = 0
    gradient_skips = 0
    no_gradient_path_skips = 0

    print('Training start')
    epoches = hypes['train_params']['epoches']
    # used to help schedule learning rate
    for epoch in range(init_epoch, max(epoches, init_epoch)):
        for param_group in optimizer.param_groups:
            print('learning rate %f' % param_group["lr"])
        pbar2 = tqdm.tqdm(total=len(train_loader), leave=True)
        for i, batch_data_list in enumerate(train_loader):
            # the model will be evaluation mode during validation
            model.train()
            model.zero_grad()
            optimizer.zero_grad()
            
            batch_data = batch_data_list[0]

            batch_data_list = train_utils.to_device(batch_data_list, device)
            batch_data = train_utils.to_device(batch_data, device)

            # BatchNorm buffers are mutated during forward, before loss and
            # gradient checks.  Snapshot them so rejecting a bad batch is
            # atomic and cannot poison all subsequent model.eval() calls.
            batchnorm_snapshot = _snapshot_batchnorm_buffers(model)

            # case1 : late fusion train --> only ego needed
            # case2 : early fusion train --> all data projected to ego
            # case3 : intermediate fusion --> ['ego']['processed_lidar']
            # becomes a list, which containing all data from other cavs
            # as well
            if not opt.half:
                ouput_dict = model(batch_data_list)
                final_loss = criterion(ouput_dict, batch_data['ego']['label_dict'])
            else:
                with torch.cuda.amp.autocast():
                    ouput_dict = model(batch_data_list)
                # The dense detection loss and auxiliary covariance loss use
                # FP32 reductions even when the feature extractor uses AMP.
                with torch.cuda.amp.autocast(enabled=False):
                    final_loss = criterion(ouput_dict, batch_data['ego']['label_dict'])

            bad_buffers = _nonfinite_buffer_names(model)
            if not torch.isfinite(final_loss) or bad_buffers:
                _report_loss_components(criterion)
                _report_nonfinite('output', ouput_dict)
                if bad_buffers:
                    print('[non-finite buffers] {}'.format(bad_buffers[:16]))
                _restore_batchnorm_buffers(batchnorm_snapshot)
                nonfinite_skips += 1
                if not opt.half or nonfinite_skips > opt.max_nonfinite_skips:
                    raise FloatingPointError(
                        'Non-finite loss at epoch {} batch {}; skipped {} '
                        'batches (limit {}).'.format(
                            epoch, i, nonfinite_skips,
                            opt.max_nonfinite_skips))

                print('[AMP] Skipping isolated non-finite batch {}/{} at '
                      'epoch {} batch {}; no optimizer step was applied.'.format(
                          nonfinite_skips, opt.max_nonfinite_skips, epoch, i))
                del final_loss
                del ouput_dict
                criterion.loss_dict.clear()
                optimizer.zero_grad()
                gc.collect()
                torch.cuda.empty_cache()
                pbar2.update(1)
                continue

            # Selective vehicle-first fine-tuning can encounter an ego-only
            # sample with no positive regression targets. In that case every
            # branch contributing to the loss is intentionally frozen, so the
            # finite loss has no autograd graph. Skip the optimizer step
            # instead of calling backward() on a constant tensor.
            if not final_loss.requires_grad:
                no_gradient_path_skips += 1
                _restore_batchnorm_buffers(batchnorm_snapshot)

                criterion.logging(
                    epoch, i, len(train_loader), writer, pbar=pbar2)
                pbar2.update(1)

                if (no_gradient_path_skips <= 5 or
                        no_gradient_path_skips % 100 == 0):
                    print(
                        '\n[train] Skipping batch with no trainable path '
                        '{} at epoch {} batch {}; loss={:.6f}.'.format(
                            no_gradient_path_skips,
                            epoch,
                            i,
                            final_loss.item()))

                del final_loss
                del ouput_dict
                criterion.loss_dict.clear()
                optimizer.zero_grad(set_to_none=True)
                continue

            criterion.logging(epoch, i, len(train_loader), writer, pbar=pbar2)
            pbar2.update(1)
            # back-propagation
            if not opt.half:
                final_loss.backward()
                if opt.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), opt.grad_clip)
                    if not torch.isfinite(grad_norm):
                        _restore_batchnorm_buffers(batchnorm_snapshot)
                        optimizer.zero_grad()
                        raise FloatingPointError(
                            'Non-finite FP32 gradient at epoch {} batch {}; '
                            'optimizer step was not applied.'.format(epoch, i))
                optimizer.step()
            else:
                scaler.scale(final_loss).backward()
                scaler.unscale_(optimizer)

                # GradScaler records overflows during unscale_, but gradient
                # clipping happens afterwards.  Explicitly reject the update
                # before clip/Adam can turn one bad tensor into NaN parameters.
                bad_gradients = _nonfinite_gradient_names(model)
                if bad_gradients:
                    gradient_skips += 1
                    old_scale = scaler.get_scale()
                    print('\n[AMP] Rejected non-finite gradient step {}. '
                          'scale {} -> {}; first tensors: {}'.format(
                              gradient_skips, old_scale,
                              max(old_scale * 0.5, 1.0),
                              bad_gradients[:8]))
                    _restore_batchnorm_buffers(batchnorm_snapshot)
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update(max(old_scale * 0.5, 1.0))
                    if gradient_skips >= 20:
                        raise FloatingPointError(
                            '20 consecutive non-finite gradient steps; '
                            'last tensors: {}'.format(bad_gradients[:8]))
                    continue

                if opt.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), opt.grad_clip)
                    if not torch.isfinite(grad_norm):
                        gradient_skips += 1
                        old_scale = scaler.get_scale()
                        print('\n[AMP] Rejected step with non-finite global '
                              'gradient norm; scale {} -> {}.'.format(
                                  old_scale, max(old_scale * 0.5, 1.0)))
                        _restore_batchnorm_buffers(batchnorm_snapshot)
                        optimizer.zero_grad(set_to_none=True)
                        scaler.update(max(old_scale * 0.5, 1.0))
                        continue
                scaler.step(optimizer)
                scaler.update()
                gradient_skips = 0
                nonfinite_skips = 0

                # A finite loss is not sufficient evidence that parameters
                # are healthy.  Audit periodically so corruption is reported
                # at the responsible step instead of several batches later.
                if (i + 1) % 100 == 0:
                    bad_state = _nonfinite_state_names(model)
                    if bad_state:
                        raise FloatingPointError(
                            'Model produced non-finite state at '
                            'epoch {} batch {}: {}'.format(
                                epoch, i, bad_state[:8]))
        if epoch % hypes['train_params']['eval_freq'] == 0:
            valid_ave_loss = []

            bad_state = _nonfinite_state_names(model)
            if bad_state:
                raise FloatingPointError(
                    'Refusing validation with non-finite model state at '
                    'epoch {}: {}'.format(epoch, bad_state[:16]))

            with torch.no_grad():
                for i, batch_data_list in enumerate(val_loader):
                    model.eval()
                    
                    batch_data = batch_data_list[0]

                    batch_data_list = train_utils.to_device(batch_data_list, device)
                    batch_data = train_utils.to_device(batch_data, device)
                    if opt.half:
                        with torch.cuda.amp.autocast():
                            ouput_dict = model(batch_data_list)
                        with torch.cuda.amp.autocast(enabled=False):
                            final_loss = criterion(
                                ouput_dict, batch_data['ego']['label_dict'])
                    else:
                        ouput_dict = model(batch_data_list)
                        final_loss = criterion(
                            ouput_dict, batch_data['ego']['label_dict'])
                    if not torch.isfinite(final_loss):
                        _report_loss_components(criterion)
                        _report_nonfinite('validation_output', ouput_dict)
                        raise FloatingPointError(
                            'Non-finite validation loss at epoch {} batch '
                            '{}; checkpoint will not be saved.'.format(
                                epoch, i))
                    valid_ave_loss.append(final_loss.item())
            valid_ave_loss = statistics.mean(valid_ave_loss)
            print('At epoch %d, the validation loss is %f' % (epoch,
                                                               valid_ave_loss))

            writer.add_scalar('Validate_Loss', valid_ave_loss, epoch)

        # Step after completing training/validation for this epoch.  Saving the
        # scheduler afterwards makes an interrupted run resume exactly.
        scheduler.step()

        if epoch % hypes['train_params']['save_freq'] == 0:
            bad_state = _nonfinite_state_names(model)
            if bad_state:
                raise FloatingPointError(
                    'Refusing to save non-finite checkpoint at epoch {}: '
                    '{}'.format(epoch, bad_state[:16]))
            completed_epoch = epoch + 1
            _atomic_torch_save(
                model.state_dict(),
                os.path.join(saved_path,
                             'net_epoch%d.pth' % completed_epoch))
            _atomic_torch_save(
                {'epoch': completed_epoch,
                 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(),
                 'scaler': None if scaler is None else scaler.state_dict()},
                os.path.join(saved_path, 'training_state_latest.pth'))

    print('Training Finished, checkpoints saved to %s' % saved_path)


if __name__ == '__main__':
    main()
