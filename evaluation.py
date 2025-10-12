# evaluate.py
import yaml
import torch
from torch.utils.data import DataLoader

from src.data_preprocessing.dataset import COVID19Dataset
from src.data_preprocessing.preprocessing import get_transforms
from src.models.model import EfficientNetCOVID
from src.training.utils import get_device
from src.evaluation.metrics import evaluate_model, calculate_metrics
from src.evaluation.visualization import plot_confusion_matrix, plot_roc_curves

def main():
    # Load configuration
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Get device
    device = get_device(config)
    
    # Load test data
    test_df = pd.read_csv('data/processed/test.csv')
    
    # Get transforms
    _, val_transform = get_transforms(config)
    
    # Create test dataset
    test_dataset = COVID19Dataset(test_df, transform=val_transform, is_train=False)
    
    # Create test loader
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=False, 
        num_workers=4 if torch.cuda.is_available() else 0
    )
    
    # Load model
    model = EfficientNetCOVID(
        num_classes=len(config['data']['classes']),
        pretrained=config['model']['pretrained'],
        unfreeze_layers=config['model']['unfreeze_layers']
    )
    model.load_state_dict(torch.load('models/best_model.pth', map_location=device))
    model.to(device)
    
    # Evaluate model
    test_preds, test_labels, test_probs = evaluate_model(model, test_loader, device)
    
    # Calculate metrics
    metrics = calculate_metrics(test_labels, test_preds, test_probs, config['data']['classes'])
    
    # Print results
    print(f'Test Accuracy: {metrics["accuracy"]:.4f}')
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=config['data']['classes']))
    
    # Plot visualizations
    plot_confusion_matrix(metrics['confusion_matrix'], config['data']['classes'], 'evaluation/confusion_matrix.png')
    plot_roc_curves(metrics['fpr'], metrics['tpr'], metrics['roc_auc'], config['data']['classes'], 'evaluation/roc_curves.png')
    
    # Save metrics
    import json
    with open('evaluation/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    main()