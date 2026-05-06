import os
import time
import json
import argparse
from collections import Counter

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

from model_resnet import build_resnet
from dataset import GANImageDataset, get_data_loaders, get_transforms
from torchvision import transforms
from util import save_checkpoint, AverageMeter, setup_logger, format_time


def compute_class_weights(dataset):
    labels = [label for _, label in dataset.samples]
    counter = Counter(labels)
    num_classes = len(counter)
    total = len(labels)
    weights = torch.zeros(num_classes)
    for cls_idx in range(num_classes):
        count = counter.get(cls_idx, 1)
        weights[cls_idx] = total / (num_classes * count)
    return weights


def get_resnet_transforms(split='train', resolution=224):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            normalize,
        ])


def get_data_loaders_resnet(data_root, batch_size=32, resolution=224, val_ratio=0.2, num_workers=4, seed=1000):
    from dataset import TransformDataset
    from torch.utils.data import Subset, DataLoader

    full_dataset = GANImageDataset(data_root, transform=None)

    train_transform = get_resnet_transforms('train', resolution)
    val_transform = get_resnet_transforms('val', resolution)

    n_total = len(full_dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)

    train_dataset = TransformDataset(train_subset, train_transform)
    val_dataset = TransformDataset(val_subset, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=False)

    num_classes = len(full_dataset.class_to_idx)
    class_to_idx = full_dataset.class_to_idx

    class_weights = compute_class_weights(full_dataset)

    return train_loader, val_loader, num_classes, class_to_idx, class_weights


def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, epoch, logger, grad_clip=1.0):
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

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        preds = logits.argmax(dim=1)
        correct = (preds == labels).float().sum().item()
        batch_acc = correct / labels.size(0)

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(batch_acc, images.size(0))

        if (batch_idx + 1) % 50 == 0:
            logger.info(
                f"Epoch [{epoch}] Batch [{batch_idx + 1}/{len(train_loader)}] "
                f"Loss: {loss_meter.avg:.4f} Acc: {acc_meter.avg:.4f} LR: {optimizer.param_groups[0]['lr']:.6f}"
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
    parser = argparse.ArgumentParser(description='ResNet Transfer Learning - GAN Fingerprints Classifier')
    parser.add_argument('--data_root', type=str, default='datasets',
                        help='Root directory containing class subdirectories')
    parser.add_argument('--output_dir', type=str, default='results_resnet',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate for FC layer')
    parser.add_argument('--lr_backbone', type=float, default=0.0001,
                        help='Learning rate for backbone (only used when fine_tune=full or freeze_partial)')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='Validation set ratio')
    parser.add_argument('--seed', type=int, default=1000,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--resolution', type=int, default=224,
                        help='Input image resolution (ResNet default=224)')
    parser.add_argument('--fine_tune', type=str, default='full',
                        choices=['full', 'freeze_all', 'freeze_partial'],
                        help='Fine-tuning strategy: full=all layers, '
                             'freeze_all=only train FC, '
                             'freeze_partial=train layer4+FC')
    parser.add_argument('--class_weights', action='store_true', default=False,
                        help='Use class weights to handle imbalance')
    parser.add_argument('--no_class_weights', dest='class_weights', action='store_false',
                        help='Disable class weights')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping value (0=disable)')
    parser.add_argument('--lr_scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'none'],
                        help='Learning rate scheduler type')
    parser.add_argument('--step_size', type=int, default=10,
                        help='Step size for step LR scheduler')
    parser.add_argument('--step_gamma', type=float, default=0.1,
                        help='Gamma for step LR scheduler')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device index (-1 for CPU)')

    args = parser.parse_args()

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger('train_resnet', os.path.join(args.output_dir, 'train.log'))

    # Log config
    config_dict = vars(args)
    config_dict['device'] = str(device)
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=2)
    logger.info(f"Config: {json.dumps(config_dict, indent=2)}")

    # Data
    logger.info("Loading dataset...")
    train_loader, val_loader, num_classes, class_to_idx, class_weights = get_data_loaders_resnet(
        data_root=args.data_root,
        batch_size=args.batch_size,
        resolution=args.resolution,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Class mapping: {class_to_idx}")
    logger.info(f"Class weights: {class_weights.tolist()}")

    # Save class mapping
    with open(os.path.join(args.output_dir, 'class_to_idx.json'), 'w') as f:
        json.dump(class_to_idx, f, indent=2)

    # Model
    model = build_resnet(
        num_classes=num_classes,
        pretrained=True,
        fine_tune=args.fine_tune,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: ResNet-18 (fine_tune={args.fine_tune})")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Loss with optional class weights
    if args.class_weights:
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        logger.info("Using weighted CrossEntropyLoss")
    else:
        criterion = nn.CrossEntropyLoss()
        logger.info("Using standard CrossEntropyLoss")

    # Optimizer: different LR for backbone and FC
    if args.fine_tune == 'freeze_all':
        optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    else:
        param_groups = model.get_param_groups(lr_backbone=args.lr_backbone, lr_fc=args.lr)
        optimizer = Adam(param_groups)

    # LR Scheduler
    total_steps = args.epochs * len(train_loader)
    if args.lr_scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        step_scheduler_per_batch = False
        logger.info(f"Using CosineAnnealing LR scheduler (T_max={args.epochs})")
    elif args.lr_scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.step_gamma)
        step_scheduler_per_batch = False
        logger.info(f"Using StepLR scheduler (step={args.step_size}, gamma={args.step_gamma})")
    else:
        scheduler = None
        step_scheduler_per_batch = False
        logger.info("No LR scheduler")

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
            model, train_loader, criterion, optimizer, None, device, epoch, logger,
            grad_clip=args.grad_clip,
        )

        # Step per-epoch scheduler
        if scheduler is not None and not step_scheduler_per_batch:
            scheduler.step()

        val_loss, val_acc = validate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start_time

        logger.info(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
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
                'model_type': 'resnet18',
                'fine_tune': args.fine_tune,
                'resolution': args.resolution,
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
                'model_type': 'resnet18',
                'fine_tune': args.fine_tune,
                'resolution': args.resolution,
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
        'model_type': 'resnet18',
        'fine_tune': args.fine_tune,
        'resolution': args.resolution,
    }, os.path.join(args.output_dir, 'final_model.pth'))

    total_time = time.time() - train_start_time
    logger.info(f"Training complete. Total time: {format_time(total_time)}")
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == '__main__':
    main()