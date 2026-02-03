import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import pandas as pd
from model import U2NET_FPN, SegmentationDataset, SurfaceAwareLoss, calculate_iou

def train(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    results = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'train_iou': [],
        'val_iou': [],
        'lr': []
    }

    best_iou = 0.0
    best_epoch = 0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        model.train()
        train_loss = 0.0
        train_iou = 0.0

        for images, masks in tqdm(train_loader, desc='Training'):
            images = images.to(device)
            masks = masks.to(device).long()

            optimizer.zero_grad()
            outputs = model(images)

            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            with torch.no_grad():
                preds = torch.argmax(outputs[0], dim=1)
                iou = calculate_iou(preds, masks, model.out_ch)
                train_iou += iou.item()

        model.eval()
        val_loss = 0.0
        val_iou = 0.0

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc='Validation'):
                images = images.to(device)
                masks = masks.to(device).long()

                outputs = model(images)

                loss = criterion(outputs, masks)
                val_loss += loss.item()

                preds = torch.argmax(outputs[0], dim=1)
                iou = calculate_iou(preds, masks, model.out_ch)
                val_iou += iou.item()

        train_loss /= len(train_loader)
        train_iou /= len(train_loader)
        val_loss /= len(val_loader)
        val_iou /= len(val_loader)

        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            scheduler.step(val_loss)

        results['epoch'].append(epoch + 1)
        results['train_loss'].append(train_loss)
        results['val_loss'].append(val_loss)
        results['train_iou'].append(train_iou)
        results['val_iou'].append(val_iou)
        results['lr'].append(current_lr)

        print(f"Epoch {epoch + 1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Train IoU: {train_iou:.4f} | Val IoU: {val_iou:.4f} | "
              f"LR: {current_lr:.6f}")

        if val_iou > best_iou:
            best_iou = val_iou
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'val_iou': val_iou
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"Best model saved with IoU: {val_iou:.4f}")

        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'val_iou': val_iou
        }, os.path.join(save_dir, 'last_model.pth'))

    print(f"Training completed! Best model at epoch {best_epoch} with IoU: {best_iou:.4f}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(save_dir, 'training_results.csv'), index=False)

    print("Training completed!")
    return results

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    DATA_DIR = r'autodl-tmp/hjk/256datasets/datasets/datasets'
    x_train_dir = os.path.join(DATA_DIR, 'train_images')
    y_train_dir = os.path.join(DATA_DIR, 'train_labels')
    x_valid_dir = os.path.join(DATA_DIR, 'valid_images')
    y_valid_dir = os.path.join(DATA_DIR, 'valid_labels')

    print("Creating datasets...")
    img_size = 224
    train_dataset = SegmentationDataset(
        x_train_dir,
        y_train_dir,
        img_size=img_size
    )
    val_dataset = SegmentationDataset(
        x_valid_dir,
        y_valid_dir,
        img_size=img_size
    )

    batch_size = 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=4)
    print(f"Train set size: {len(train_dataset)}, Validation set size: {len(val_dataset)}")

    num_classes = 2
    model = U2NET_FPN(in_ch=3, out_ch=num_classes).to(device)
    model.out_ch = num_classes

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = SurfaceAwareLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    num_epochs = 200
    save_dir = 'autodl-tmp/hjk/256fpn_u2net_lka_ASPP_loss1022'

    print("Starting training...")
    results = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=num_epochs,
        device=device,
        save_dir=save_dir
    )

if __name__ == "__main__":
    main()