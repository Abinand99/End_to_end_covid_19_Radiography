import numpy as np
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import torch

def evaluate_model(model, test_loader,device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device),labels.to(device)
            
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs,1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return all_preds, all_labels, all_probs

def calculate_metrics(test_preds,test_labels,test_probs,classes):
    test_accuracy = np.mean(np.array(test_preds) == np.array(test_labels))
    clf_report = classification_report(test_labels, test_preds, target_names=classes, output_dict=True)

    cm = confusion_matrix(test_labels, test_preds)
    
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i, class_name in enumerate(classes):
        fpr[class_name], tpr[class_name], _ = roc_curve(np.array(test_labels) == i, np.array(test_probs)[:, i])
        roc_auc[class_name] = auc(fpr[class_name], tpr[class_name])
    
    return {
        'accuracy': test_accuracy,
        'classification_report': clf_report,
        'confusion_matrix': cm,
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc
    }