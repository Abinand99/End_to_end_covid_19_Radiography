import yaml
import torch
from torch.utils.data import DataLoader
import pandas as pd
from src.training.utils import set_seed,get_device
from src.data_preprocessing.dataset import load_data,split_data,X_RayDataset
from src.data_preprocessing.preprocessing import get_transforms
from src.models.model import EfficientNetCOVID
from src.training.train import train_model, setup_training


def main():
    with open('configs/config.yaml','r') as f:
        config = yaml.safe_load(f)
    
    set_seed(config.get('random_state',42))

    device = get_device(config)
    print(f"Using device: {device}")

    df = load_data(config['data']['base_path'],config['data']['classes'])

    train_df, val_df, test_df = split_data(
        df,
        config['data']['test_size'],
        config['data']['val_size'],
        config['data']['random_state']
        )

    train_df.to_csv('data/processed/train.csv', index=False)
    val_df.to_csv('data/processed/val.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)

    train_transform, val_transform = get_transforms(config)

    train_dataset = X_RayDataset(train_df,transform=train_transform,is_train=True)
    val_dataset = X_RayDataset(val_df, transform=val_transform, is_train=False)

    class_weights = train_dataset.get_class_weights()
    class_weights_tensor = torch.tensor(
        [class_weights[i] for i in range(len(class_weights))], 
        dtype=torch.float32
    ).to(device)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=True, 
        num_workers=4 if torch.cuda.is_available() else 0
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=False, 
        num_workers=4 if torch.cuda.is_available() else 0
    )


    model = EfficientNetCOVID(
        num_classes=len(config['data']['classes']),
        pretrained=config['model']['pretrained'],
        unfreeze_layers=config['model']['unfreeze_layers']
    )
    model = model.to(device)

    criterion, optimizer, scheduler = setup_training(
        model, 
        class_weights_tensor, 
        device,
        config['training']['learning_rate'],
        config['training']['weight_decay']
    )

    model, train_losses, val_losses, val_accuracies = train_model(
        model, 
        train_loader, 
        val_loader, 
        criterion, 
        optimizer, 
        scheduler, 
        device, 
        config['training']['num_epochs']
    )

    torch.save(model.state_dict(), 'models/final_model.pth')

    from src.evaluation.visualization import plot_training_history
    plot_training_history(train_losses, val_losses, val_accuracies, 'models/training_history.png')

if __name__ == "__main__":
    main()
