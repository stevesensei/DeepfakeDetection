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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

    batch_losses = []
    batch_accs = []
    batch_lrs = []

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

        current_lr = optimizer.param_groups[0]['lr']
        batch_losses.append(loss.item())
        batch_accs.append(batch_acc)
        batch_lrs.append(current_lr)

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(batch_acc, images.size(0))

        if (batch_idx + 1) % 50 == 0:
            logger.info(
                f"Epoch [{epoch}] Batch [{batch_idx + 1}/{len(train_loader)}] "
                f"Loss: {loss_meter.avg:.4f} Acc: {acc_meter.avg:.4f} LR: {current_lr:.6f}"
            )

    return loss_meter.avg, acc_meter.avg, batch_losses, batch_accs, batch_lrs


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


def plot_training_curves(history, output_dir, epoch):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    os.makedirs(output_dir, exist_ok=True)

    epochs = history['epochs']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Accuracy Curve
    ax = axes[0]
    ax.plot(epochs, history['train_acc'], 'b-o', label='训练准确率', markersize=3)
    ax.plot(epochs, history['val_acc'], 'r-o', label='验证准确率', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('准确率')
    ax.set_title('GAN分类器训练集与验证集准确率表')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)

    # Loss Curve
    ax = axes[1]
    ax.plot(epochs, history['train_loss'], 'b-o', label='训练损失', markersize=3)
    ax.plot(epochs, history['val_loss'], 'r-o', label='验证损失', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失')
    ax.set_title('GAN分类器训练集与验证集损失表')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)

    # Learning Rate Schedule
    ax = axes[2]
    ax.plot(epochs, history['lr'], 'g-o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('学习率')
    ax.set_title('GAN分类器学习率')
    ax.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Individual high-res plots
    # Accuracy
    fig_acc, ax_acc = plt.subplots(figsize=(8, 6))
    ax_acc.plot(epochs, history['train_acc'], 'b-o', label='Train Acc', markersize=4)
    ax_acc.plot(epochs, history['val_acc'], 'r-o', label='Val Acc', markersize=4)
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_title(f'Accuracy Curve (Epoch {epoch})')
    ax_acc.legend()
    ax_acc.grid(True, linestyle='--', alpha=0.7)
    fig_acc.savefig(os.path.join(output_dir, 'accuracy_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_acc)

    # Loss
    fig_loss, ax_loss = plt.subplots(figsize=(8, 6))
    ax_loss.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', markersize=4)
    ax_loss.plot(epochs, history['val_loss'], 'r-o', label='Val Loss', markersize=4)
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.set_title(f'Loss Curve (Epoch {epoch})')
    ax_loss.legend()
    ax_loss.grid(True, linestyle='--', alpha=0.7)
    fig_loss.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_loss)

    # LR
    fig_lr, ax_lr = plt.subplots(figsize=(8, 6))
    ax_lr.plot(epochs, history['lr'], 'g-o', markersize=4)
    ax_lr.set_xlabel('Epoch')
    ax_lr.set_ylabel('Learning Rate')
    ax_lr.set_title(f'Learning Rate Schedule (Epoch {epoch})')
    ax_lr.grid(True, linestyle='--', alpha=0.7)
    fig_lr.savefig(os.path.join(output_dir, 'lr_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_lr)


def plot_batch_curves(batch_history, output_dir, epoch):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    os.makedirs(output_dir, exist_ok=True)

    steps = batch_history['steps']
    batch_accs = batch_history['batch_accs']
    batch_losses = batch_history['batch_losses']
    batch_lrs = batch_history['batch_lrs']

    step_epoch_map = batch_history['step_epoch_map']

    # Batch Accuracy Curve
    fig_acc, ax_acc = plt.subplots(figsize=(12, 6))
    ax_acc.plot(steps, batch_accs, 'b-', linewidth=0.8, alpha=0.7, label='Batch Acc')
    unique_epochs = sorted(set(step_epoch_map))
    for ep in unique_epochs:
        ep_steps = [s for s, e in zip(steps, step_epoch_map) if e == ep]
        if ep_steps:
            ax_acc.axvline(x=ep_steps[0], color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
            ax_acc.text(ep_steps[0], ax_acc.get_ylim()[1] * 0.02 + ax_acc.get_ylim()[0],
                        f'Ep{ep}', fontsize=7, color='gray', alpha=0.6)
    ax_acc.set_xlabel('Global Step')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_title(f'Batch-Level Training Accuracy (up to Epoch {epoch})')
    ax_acc.legend()
    ax_acc.grid(True, linestyle='--', alpha=0.5)
    fig_acc.savefig(os.path.join(output_dir, 'batch_accuracy_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_acc)

    # Batch Loss Curve
    fig_loss, ax_loss = plt.subplots(figsize=(12, 6))
    ax_loss.plot(steps, batch_losses, 'b-', linewidth=0.8, alpha=0.7, label='Batch Loss')
    for ep in unique_epochs:
        ep_steps = [s for s, e in zip(steps, step_epoch_map) if e == ep]
        if ep_steps:
            ax_loss.axvline(x=ep_steps[0], color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
            ax_loss.text(ep_steps[0], ax_loss.get_ylim()[1] * 0.02 + ax_loss.get_ylim()[0],
                         f'Ep{ep}', fontsize=7, color='gray', alpha=0.6)
    ax_loss.set_xlabel('Global Step')
    ax_loss.set_ylabel('Loss')
    ax_loss.set_title(f'Batch-Level Training Loss (up to Epoch {epoch})')
    ax_loss.legend()
    ax_loss.grid(True, linestyle='--', alpha=0.5)
    fig_loss.savefig(os.path.join(output_dir, 'batch_loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_loss)

    # Batch LR Curve
    fig_lr, ax_lr = plt.subplots(figsize=(12, 6))
    ax_lr.plot(steps, batch_lrs, 'g-', linewidth=0.8, alpha=0.7)
    ax_lr.set_xlabel('Global Step')
    ax_lr.set_ylabel('Learning Rate')
    ax_lr.set_title(f'Batch-Level Learning Rate Schedule (up to Epoch {epoch})')
    ax_lr.grid(True, linestyle='--', alpha=0.5)
    fig_lr.savefig(os.path.join(output_dir, 'batch_lr_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_lr)

    # Combined batch-level plot
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    axes[0].plot(steps, batch_accs, 'b-', linewidth=0.6, alpha=0.7)
    axes[0].set_xlabel('Global Step')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Batch Accuracy')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    axes[1].plot(steps, batch_losses, 'b-', linewidth=0.6, alpha=0.7)
    axes[1].set_xlabel('Global Step')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Batch Loss')
    axes[1].grid(True, linestyle='--', alpha=0.5)

    axes[2].plot(steps, batch_lrs, 'g-', linewidth=0.6, alpha=0.7)
    axes[2].set_xlabel('Global Step')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Batch LR')
    axes[2].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'batch_curves.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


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

    # History tracking
    history = {
        'epochs': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': [],
    }

    batch_history = {
        'steps': [],
        'batch_losses': [],
        'batch_accs': [],
        'batch_lrs': [],
        'step_epoch_map': [],
    }
    global_step = 0

    # Training loop
    logger.info("Starting training...")
    train_start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start_time = time.time()

        train_loss, train_acc, ep_batch_losses, ep_batch_accs, ep_batch_lrs = train_one_epoch(
            model, train_loader, criterion, optimizer, None, device, epoch, logger,
            grad_clip=args.grad_clip,
        )

        for bl, ba, blr in zip(ep_batch_losses, ep_batch_accs, ep_batch_lrs):
            global_step += 1
            batch_history['steps'].append(global_step)
            batch_history['batch_losses'].append(bl)
            batch_history['batch_accs'].append(ba)
            batch_history['batch_lrs'].append(blr)
            batch_history['step_epoch_map'].append(epoch)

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

        current_lr = optimizer.param_groups[0]['lr']
        history['epochs'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        plot_training_curves(history, os.path.join(args.output_dir, 'curves'), epoch)

        plot_batch_curves(batch_history, os.path.join(args.output_dir, 'curves'), epoch)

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

    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(args.output_dir, 'batch_history.json'), 'w') as f:
        json.dump(batch_history, f, indent=2)

    logger.info(f"Training complete. Total time: {format_time(total_time)}")
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == '__main__':
    main()