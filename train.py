import os
import time
import json
import argparse

import torch
import torch.nn as nn
from torch.optim import Adam

from model import C_patch
from dataset import GANImageDataset, get_data_loaders, get_transforms
from util import save_checkpoint, AverageMeter, setup_logger, format_time


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, logger):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        correct = (preds == labels).float().sum().item()
        batch_acc = correct / labels.size(0)

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(batch_acc, images.size(0))

        if (batch_idx + 1) % 50 == 0:
            logger.info(
                f"Epoch [{epoch}] Batch [{batch_idx + 1}/{len(train_loader)}] "
                f"Loss: {loss_meter.avg:.4f} Acc: {acc_meter.avg:.4f}"
            )

    return loss_meter.avg, acc_meter.avg


def validate(model, val_loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            correct = (preds == labels).float().sum().item()
            batch_acc = correct / labels.size(0)

            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(batch_acc, images.size(0))

    return loss_meter.avg, acc_meter.avg


def main():
    parser = argparse.ArgumentParser(description='GAN Fingerprints Classifier Training')
    parser.add_argument('--data_root', type=str, default='datasets',
                        help='Root directory containing class subdirectories')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='Validation set ratio')
    parser.add_argument('--seed', type=int, default=1000,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--resolution', type=int, default=128,
                        help='Input image resolution')
    # Model hyperparameters
    parser.add_argument('--fmap_base', type=int, default=1024,
                        help='Base number of feature maps')
    parser.add_argument('--fmap_max', type=int, default=512,
                        help='Maximum number of feature maps')
    parser.add_argument('--fmap_decay', type=float, default=1.0,
                        help='Feature map decay factor')
    parser.add_argument('--latent_res', type=int, default=-1,
                        help='Latent resolution (-1 for fully connected head)')
    parser.add_argument('--mode', type=str, default='postpool',
                        choices=['postpool', 'predownscale'],
                        help='Downsampling mode')
    parser.add_argument('--switching_res', type=int, default=4,
                        help='Switching resolution')
    parser.add_argument('--mbstd_group_size', type=int, default=0,
                        help='Minibatch stddev group size (0=disable)')
    # GPU
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device index (-1 for CPU)')

    args = parser.parse_args()

    # Seed
    torch.manual_seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)

    # Device
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger('train', os.path.join(args.output_dir, 'train.log'))
    
    # Log config
    config_dict = vars(args)
    config_dict['device'] = str(device)
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=2)
    logger.info(f"Config: {json.dumps(config_dict, indent=2)}")

    # Data
    logger.info("Loading dataset...")
    train_loader, val_loader, num_classes, class_to_idx = get_data_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        resolution=args.resolution,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Class mapping: {class_to_idx}")

    # Save class mapping
    with open(os.path.join(args.output_dir, 'class_to_idx.json'), 'w') as f:
        json.dump(class_to_idx, f, indent=2)

    # Model
    model = C_patch(
        num_channels=3,
        resolution=args.resolution,
        label_size=num_classes,
        fmap_base=args.fmap_base,
        fmap_decay=args.fmap_decay,
        fmap_max=args.fmap_max,
        latent_res=args.latent_res,
        mode=args.mode,
        switching_res=args.switching_res,
        use_wscale=True,
        mbstd_group_size=args.mbstd_group_size,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: C_patch")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(str(model))

    # Loss, optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr, betas=(0.0, 0.99), eps=1e-8)

    # Resume
    start_epoch = 1
    best_val_acc = 0.0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            logger.info(f"Resuming from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
            logger.info(f"Resumed from epoch {start_epoch}, best_val_acc={best_val_acc:.4f}")
        else:
            logger.warning(f"Checkpoint not found: {args.resume}")

    # Training loop
    logger.info("Starting training...")
    train_start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, logger
        )

        val_loss, val_acc = validate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start_time

        logger.info(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"Time: {format_time(epoch_time)}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'num_classes': num_classes,
                'class_to_idx': class_to_idx,
                'config': config_dict,
            }, os.path.join(args.output_dir, 'best_model.pth'))
            logger.info(f"  -> Best model saved (val_acc={best_val_acc:.4f})")

        # Save periodic checkpoint every 10 epochs
        if epoch % 10 == 0:
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'num_classes': num_classes,
                'class_to_idx': class_to_idx,
                'config': config_dict,
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch:04d}.pth'))

    # Save final model
    save_checkpoint({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_acc': best_val_acc,
        'num_classes': num_classes,
        'class_to_idx': class_to_idx,
        'config': config_dict,
    }, os.path.join(args.output_dir, 'final_model.pth'))

    total_time = time.time() - train_start_time
    logger.info(f"Training complete. Total time: {format_time(total_time)}")
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == '__main__':
    main()