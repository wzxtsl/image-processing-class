import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from model import RetinexNet
from loss import RetinexLoss
from data_loader import LOLDataset
from torch.optim.lr_scheduler import MultiStepLR 

PROJECT_ROOT = '../../'
DATASET_DIR = os.path.join(PROJECT_ROOT, 'lol_dataset')
CHECKPOINT_DIR = './checkpoints'
BATCH_SIZE = 16
PATCH_SIZE = 96  
EPOCHS = 200      
LR = 0.001

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print(f"Using device: {device}")

    train_dataset = LOLDataset(DATASET_DIR, mode='train', patch_size=PATCH_SIZE)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        drop_last=True, 
        num_workers=0, 
        pin_memory=True
    )

    model = RetinexNet().to(device)
    loss_fn = RetinexLoss(device)

    optimizer_decom = optim.Adam(model.decom_net.parameters(), lr=LR)
    optimizer_relight = optim.Adam(model.relight_net.parameters(), lr=LR)
    optimizer_all = optim.Adam(model.parameters(), lr=LR * 0.1) 

    scheduler_decom = MultiStepLR(optimizer_decom, milestones=[20], gamma=0.1)
    scheduler_relight = MultiStepLR(optimizer_relight, milestones=[20], gamma=0.1)

    print(f"\n>>> Training DecomNet (Epochs: {EPOCHS})")
    for epoch in range(EPOCHS):
        model.decom_net.train()
        model.relight_net.eval()
        
        epoch_loss = 0
        for low, high, _ in train_loader:
            low, high = low.to(device), high.to(device)
            
            R_low, I_low = model.decom_net(low)
            R_high, I_high = model.decom_net(high)
            
            loss = loss_fn.decom_loss(low, high, R_low, I_low, R_high, I_high)
            
            optimizer_decom.zero_grad()
            loss.backward()
            optimizer_decom.step()
            epoch_loss += loss.item()
        
        # 【修改点3】：更新学习率
        scheduler_decom.step()

        if (epoch+1) % 10 == 0:
            current_lr = scheduler_decom.get_last_lr()[0]
            print(f"  Epoch [{epoch+1}/{EPOCHS}] Decom Loss: {epoch_loss/len(train_loader):.4f}")
        
    torch.save(model.decom_net.state_dict(), os.path.join(CHECKPOINT_DIR, 'decom_net.pth'))

    print(f"\n>>> Training RelightNet (Epochs: {EPOCHS})")
    for param in model.decom_net.parameters():
        param.requires_grad = False
        
    for epoch in range(EPOCHS):
        model.decom_net.eval()
        model.relight_net.train()
        
        epoch_loss = 0
        for low, high, _ in train_loader:
            low, high = low.to(device), high.to(device)
            
            with torch.no_grad():
                R_low, I_low = model.decom_net(low)
            
            I_delta = model.relight_net(R_low, I_low)
            loss = loss_fn.relight_loss(high, R_low, I_delta)
            
            optimizer_relight.zero_grad()
            loss.backward()
            optimizer_relight.step()
            epoch_loss += loss.item()

        scheduler_relight.step()
            
        if (epoch+1) % 10 == 0:
            current_lr = scheduler_relight.get_last_lr()[0]
            print(f"  Epoch [{epoch+1}/{EPOCHS}] Relight Loss: {epoch_loss/len(train_loader):.4f}")

    print("\n>>> End-to-End Fine-tuning...")
    for param in model.decom_net.parameters():
        param.requires_grad = True

    FINE_TUNE_EPOCHS = 100
    for epoch in range(FINE_TUNE_EPOCHS):
        model.train()
        
        epoch_loss = 0
        for low, high, _ in train_loader:
            low, high = low.to(device), high.to(device)
            
            R_low, I_low = model.decom_net(low)
            R_high, I_high = model.decom_net(high)
            I_delta = model.relight_net(R_low, I_low)

            loss_d = loss_fn.decom_loss(low, high, R_low, I_low, R_high, I_high)
            loss_r = loss_fn.relight_loss(high, R_low, I_delta)
            total_loss = loss_d + loss_r
            
            optimizer_all.zero_grad()
            total_loss.backward()
            optimizer_all.step()
            epoch_loss += total_loss.item()
            
        if (epoch+1) % 10 == 0:
            print(f"  Epoch [{epoch+1}/{FINE_TUNE_EPOCHS}] Total Loss: {epoch_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'retinex_model.pth'))
    print("Training Finished. Model saved.")

if __name__ == '__main__':
    train()