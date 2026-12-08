import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(targets, predictions, num_classes):
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=np.arange(num_classes), average='macro', zero_division=0
    )
    return {
        'accuracy': float(accuracy_score(targets, predictions)),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }
