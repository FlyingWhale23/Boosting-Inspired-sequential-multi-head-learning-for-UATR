import os
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from meltrain import Trainer
from dataset import ASDDataset1, ASDDatasetNoise
import utils
import random
import numpy as np
from resnet18_net import ResNet18, ResBlock

sep = os.sep


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"[Info] Random seed set to: {seed}")


def main(args):
    # Note: Seed is now set in the run() loop before calling main

    # set device
    cuda = args.cuda
    pretrained = True
    device_ids = args.device_ids
    args.dp = False
    if not cuda or device_ids is None:
        args.device = torch.device('cpu')
    else:
        args.device = torch.device(f'cuda:{device_ids[0]}')
        if len(device_ids) > 1: args.dp = True

    # load data
    train_dirs = args.train_dirs
    args.meta2label, args.label2meta = utils.metadata_to_label(train_dirs)
    train_file_list = []
    for train_dir in train_dirs:
        train_file_list.extend(utils.get_filename_list(train_dir))

    train_dataset = ASDDataset1(args, train_file_list, load_in_memory=False)

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.num_workers)

    # set model
    args.num_classes = len(args.meta2label.keys())
    args.logger.info(f'Num classes: {args.num_classes}')

    # net = Xception(num_classes=args.num_classes, in_channels=1)
    net = ResNet18(ResBlock, num_classes=args.num_classes)
    # net = DenseNet121(num_classes=args.num_classes, in_channels=1)
    # net = MobileNetV3(num_classes=5)
    # net = efficientnetv2_s(num_classes=5, in_channels=1)
    # net = shufflenet_v2_x2_0()
    # net = convnext_femto(num_classes=5)
    # net = build_uatr_transformer(num_classes=5)
    if args.dp:
        net = nn.DataParallel(net, device_ids=args.device_ids)
    net = net.to(args.device)

    # optimizer & scheduler
    optimizer = torch.optim.Adam(net.parameters(), lr=float(args.lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.1 * float(args.lr))

    trainer = Trainer(args=args,
                      net=net,
                      optimizer=optimizer,
                      scheduler=scheduler,
                      transform=train_dataset.transform,
                      pretrained=pretrained)

    if not args.load_epoch:
        trainer.train(train_dataloader)

    # test model
    load_epoch = args.load_epoch if args.load_epoch else 'best'
    # Ensure we load from the current specific log directory
    model_path = os.path.join(args.writer.log_dir, 'model', f'{load_epoch}_checkpoint.pth.tar')
    # model_path = os.path.join(args.writer.log_dir, 'model', f'{load_epoch}_best_checkpoint.pth.tar')

    if args.dp:
        trainer.net.module.load_state_dict(torch.load(model_path)['model'])
    else:
        trainer.net.load_state_dict(torch.load(model_path)['model'])

    trainer.test(save=True, gmm_n=args.gmm_n)
    trainer.evaluator(save=True, gmm_n=args.gmm_n)


def run():
    # 1. Define your 10 seeds here
    seeds = [48]

    # Optional: If you want random seeds every time, uncomment below
    # seeds = [random.randint(0, 10000) for _ in range(10)]

    # init config parameters
    params = utils.load_yaml(file_path='./config1.yaml')

    # Store base version name to avoid appending strings recursively
    base_version_name = f'baseline(resnet18)'
    time_str = time.strftime('%Y-%m-%d-%H', time.localtime(time.time()))

    for i, seed in enumerate(seeds):
        print(f"\n{'=' * 20} Running Loop {i + 1}/{len(seeds)} with Seed {seed} {'=' * 20}")

        # Set the seed for this iteration
        set_seed(seed)

        # Parse args again (or deepcopy) to ensure fresh start for each run
        parser = argparse.ArgumentParser(description=params['description'])
        for key, value in params.items():
            parser.add_argument(f'--{key}', default=value, type=utils.set_type)
        args = parser.parse_args()

        # Update args with seed info so logic inside main/trainer can use it if needed
        args.random_seed = seed

        # Create unique version name for this seed to separate logs
        # Structure: YYYY-MM-DD-HH-MO-xception-seed_42
        if not args.load_epoch and args.time_version:
            args.version = f'{time_str}-{base_version_name}-seed_{seed}'
        else:
            args.version = f'{base_version_name}-seed_{seed}'

        log_dir = f'runs/{args.version}'

        # Init writer and logger for this specific run
        writer = SummaryWriter(log_dir=log_dir)
        logger = utils.get_logger(filename=os.path.join(log_dir, 'running.log'))

        # save version files (only need to do this once, but doing it every time is safer for independent logs)
        if args.save_version_files:
            utils.save_load_version_files(log_dir, args.save_version_file_patterns, args.pass_dirs)

        # Attach to args
        args.writer, args.logger = writer, logger
        args.logger.info(f"Version: {args.version}, Seed: {seed}")

        # Run the main logic
        try:
            main(args)
        except Exception as e:
            args.logger.error(f"Error occurred during run with seed {seed}: {e}")
            raise e
        finally:
            # Clean up to prevent memory leaks or file handle issues
            writer.close()
            # If your utils.get_logger adds handlers, you might want to remove them here
            # to avoid duplicate logs in console for subsequent runs.
            handlers = logger.handlers[:]
            for handler in handlers:
                logger.removeHandler(handler)
                handler.close()


if __name__ == '__main__':
    run()