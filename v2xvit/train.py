import argparse
import os,sys
import statistics

import torch
import os
torch.autograd.set_detect_anomaly(False)
import tqdm
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

import v2xvit.hypes_yaml.yaml_utils as yaml_utils
from v2xvit.tools import train_utils
from v2xvit.data_utils.datasets import build_dataset


# def train_parser():
#     parser = argparse.ArgumentParser(description="synthetic data generation")
#     parser.add_argument("--hypes_yaml", type=str, required=True,
#                         help='data generation yaml file needed ')
#     parser.add_argument('--model_dir', default='',
#                         help='Continued training path')
#     parser.add_argument("--half", action='store_true', help="whether train with half precision")
#     opt = parser.parse_args()
#     return opt


def _nonfinite_gradient_names(model):
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            if not bool(torch.isfinite(parameter.grad.detach()).all()):
                bad.append(name)
    return bad


def _nonfinite_parameter_names(model):
    bad = []
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter.detach()).all()):
            bad.append(name)
    return bad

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
        "--half",
        action="store_true"
    )

    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp_init_scale", type=float, default=128.0)

    opt = parser.parse_args()
    return opt

def main():
    opt = train_parser()
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)

    print('Dataset Building')
    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)
    opencood_validate_dataset = build_dataset(hypes,
                                              visualize=False,
                                              train=False)

    train_loader = DataLoader(opencood_train_dataset,
                              batch_size=hypes['train_params']['batch_size'],
                              num_workers=8,
                              collate_fn=opencood_train_dataset.collate_batch_train,
                              shuffle=True,
                              pin_memory=False,
                              drop_last=True)
    val_loader = DataLoader(opencood_validate_dataset,
                            batch_size=hypes['train_params']['batch_size'],
                            num_workers=8,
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

    # define the loss
    criterion = train_utils.create_loss(hypes)

    # optimizer setup
    optimizer = train_utils.setup_optimizer(hypes, model)
    # lr scheduler setup
    scheduler = train_utils.setup_lr_schedular(hypes, optimizer)

    # if we want to train from last checkpoint.
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(saved_path, model)

    else:
        init_epoch = 0
        # if we train the model from scratch, we need to create a folder
        # to save the model,
        saved_path = train_utils.setup_train(hypes)

    # record training
    writer = SummaryWriter(saved_path)

    # half precision training
    if opt.half:
        scaler = torch.cuda.amp.GradScaler(init_scale=opt.amp_init_scale)

    nonfinite_skips = 0
    gradient_skips = 0

    print('Training start')
    epoches = hypes['train_params']['epoches']
    # used to help schedule learning rate
    for epoch in range(init_epoch, max(epoches, init_epoch)):
        scheduler.step(epoch)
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
                with torch.cuda.amp.autocast(enabled=False):
                    final_loss = criterion(
                        ouput_dict, batch_data['ego']['label_dict'])

            if not torch.isfinite(final_loss):
                components = {}
                for key, value in criterion.loss_dict.items():
                    if torch.is_tensor(value) and value.numel() == 1:
                        components[key] = value.detach().float().item()
                print("\n[non-finite loss components]", components)

                for key, value in ouput_dict.items():
                    if torch.is_tensor(value) and value.is_floating_point():
                        bad = int(
                            (~torch.isfinite(value.detach())).sum().item())
                        if bad:
                            print(
                                "[non-finite output] {}: {}/{} values".format(
                                    key, bad, value.numel()))

                nonfinite_skips += 1
                if not opt.half or nonfinite_skips > 3:
                    raise FloatingPointError(
                        "Non-finite loss at epoch {} batch {}; "
                        "skip limit {}/3 exceeded".format(
                            epoch, i, nonfinite_skips))

                print(
                    "[AMP] Skipping isolated non-finite batch {}/3; "
                    "no optimizer step was applied.".format(
                        nonfinite_skips))

                del final_loss
                del ouput_dict
                criterion.loss_dict.clear()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                pbar2.update(1)
                continue

            criterion.logging(epoch, i, len(train_loader), writer, pbar=pbar2)
            pbar2.update(1)
            # back-propagation
            if not opt.half:
                final_loss.backward()
                if opt.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), opt.grad_clip)
                optimizer.step()
            else:
                scaler.scale(final_loss).backward()
                scaler.unscale_(optimizer)

                # Reject the step before clipping/Adam can contaminate
                # otherwise healthy model parameters.
                bad_gradients = _nonfinite_gradient_names(model)

                if bad_gradients:
                    gradient_skips += 1
                    old_scale = scaler.get_scale()
                    new_scale = max(old_scale * 0.5, 1.0)

                    print(
                        "\n[AMP] Rejected non-finite gradient step {}. "
                        "scale {} -> {}; first tensors: {}".format(
                            gradient_skips,
                            old_scale,
                            new_scale,
                            bad_gradients[:8]
                        )
                    )

                    optimizer.zero_grad(set_to_none=True)
                    scaler.update(new_scale)

                    if gradient_skips >= 20:
                        raise FloatingPointError(
                            "20 consecutive invalid gradient steps: {}"
                            .format(bad_gradients[:8]))
                    continue

                if opt.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), opt.grad_clip)

                    if not torch.isfinite(grad_norm):
                        gradient_skips += 1
                        old_scale = scaler.get_scale()
                        new_scale = max(old_scale * 0.5, 1.0)

                        print(
                            "\n[AMP] Rejected non-finite gradient norm. "
                            "scale {} -> {}".format(
                                old_scale, new_scale))

                        optimizer.zero_grad(set_to_none=True)
                        scaler.update(new_scale)
                        continue

                scaler.step(optimizer)
                scaler.update()

                gradient_skips = 0
                nonfinite_skips = 0

                # Detect optimizer corruption at the responsible step.
                if (i + 1) % 100 == 0:
                    bad_parameters = _nonfinite_parameter_names(model)
                    if bad_parameters:
                        raise FloatingPointError(
                            "Optimizer produced non-finite parameters at "
                            "epoch {} batch {}: {}".format(
                                epoch, i, bad_parameters[:8]))

        if epoch % hypes['train_params']['eval_freq'] == 0:
            valid_ave_loss = []

            with torch.no_grad():
                for i, batch_data_list in enumerate(val_loader):
                    model.eval()
                    
                    batch_data = batch_data_list[0]

                    batch_data_list = train_utils.to_device(batch_data_list, device)
                    batch_data = train_utils.to_device(batch_data, device)
                    ouput_dict = model(batch_data_list)

                    final_loss = criterion(ouput_dict,
                                           batch_data['ego']['label_dict'])
                    valid_ave_loss.append(final_loss.item())
            valid_ave_loss = statistics.mean(valid_ave_loss)
            print('At epoch %d, the validation loss is %f' % (epoch,
                                                               valid_ave_loss))

            writer.add_scalar('Validate_Loss', valid_ave_loss, epoch)

        if epoch % hypes['train_params']['save_freq'] == 0:
            torch.save(model.state_dict(),
                       os.path.join(saved_path,
                                    'net_epoch%d.pth' % (epoch + 1)))

    print('Training Finished, checkpoints saved to %s' % saved_path)


if __name__ == '__main__':
    main()
