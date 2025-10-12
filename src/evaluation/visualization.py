import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_training_history(train_losses,val_losses,val_accuracies, save_path=None):
    plt.figure(figsize=(12,5))

    plt.subplot(1, 2, 1)

    plt.plot(train_losses, label = 'Training Loss')
    plt.plot(val_losses, label = 'validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label = 'Validation Loss')
    plt.title('Validation Accuracy')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    # plt.savefig('training_history.png')
    plt.show()

def plot_confusion_matrix(cm , classes, save_path=None):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    # plt.savefig('confusion_matrix.png')
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_roc_curves(fpr, tpr, roc_auc, classes, save_path=None):
    plt.figure(figsize=(10, 8))
    for class_name in classes:
        plt.plot(fpr[class_name], tpr[class_name], 
                 label=f'{class_name} (AUC = {roc_auc[class_name]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path)
    plt.show()