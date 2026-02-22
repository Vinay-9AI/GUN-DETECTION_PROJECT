import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

class ModelEvaluator:
    def __init__(self, model_path: str, data_config: str):
        """
        Initialize the Model Evaluator.
        
        Args:
            model_path: Path to the trained YOLO model
            data_config: Path to the dataset YAML file
        """
        self.model_path = model_path
        self.data_config = data_config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.class_names = {}
        self.load_model()
        self.load_data_config()
    
    def load_model(self):
        """Load the YOLO model."""
        try:
            print(f"Loading model from {self.model_path}...")
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def load_data_config(self):
        """Load dataset configuration."""
        try:
            with open(self.data_config, 'r') as f:
                config = yaml.safe_load(f)
            self.class_names = config.get('names', {})
            print(f"Loaded {len(self.class_names)} classes")
        except Exception as e:
            print(f"Error loading data config: {e}")
            raise
    
    def evaluate(self, split: str = 'val', conf_threshold: float = 0.5, iou_threshold: float = 0.5):
        """
        Evaluate the model on the specified dataset split.
        
        Args:
            split: Dataset split to evaluate on ('train', 'val', or 'test')
            conf_threshold: Confidence threshold for detections
            iou_threshold: IOU threshold for mAP calculation
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.model:
            raise ValueError("Model not loaded!")
        
        print(f"\nEvaluating on {split} set...")
        
        # Run evaluation using YOLO's built-in validation
        metrics = self.model.val(
            data=self.data_config,
            split=split,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=True
        )
        
        # Calculate additional metrics
        metrics_dict = {
            'mAP50': metrics.box.map50,
            'mAP50-95': metrics.box.map,
            'precision': metrics.box.precision,
            'recall': metrics.box.recall,
            'f1_score': 2 * (metrics.box.precision * metrics.box.recall) / 
                        (metrics.box.precision + metrics.box.recall + 1e-16)
        }
        
        # Print results
        print("\nEvaluation Results:")
        print(f"mAP@0.5: {metrics_dict['mAP50']:.4f}")
        print(f"mAP@0.5:0.95: {metrics_dict['mAP50-95']:.4f}")
        print(f"Precision: {metrics_dict['precision']:.4f}")
        print(f"Recall: {metrics_dict['recall']:.4f}")
        print(f"F1 Score: {metrics_dict['f1_score']:.4f}")
        
        return metrics_dict
    
    def plot_precision_recall_curve(self, y_true, y_scores, class_name):
        """Plot precision-recall curve for a single class."""
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'{class_name} (AP = {ap:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {class_name}')
        plt.legend()
        plt.grid(True)
        
        # Save the plot
        output_dir = Path('runs/eval/plots')
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f'pr_curve_{class_name}.png'
        plt.savefig(output_path)
        plt.close()
        
        print(f"Precision-Recall curve saved to {output_path}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Evaluate Gun Detection Model')
    parser.add_argument('--model', type=str, default='runs/train/weights/best.pt',
                        help='Path to the trained model')
    parser.add_argument('--data', type=str, default='gun_detection_clean/dataset.yaml',
                        help='Path to dataset YAML file')
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate on')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5,
                        help='IOU threshold for mAP calculation')
    
    args = parser.parse_args()
    
    try:
        # Initialize the evaluator
        evaluator = ModelEvaluator(args.model, args.data)
        
        # Run evaluation
        metrics = evaluator.evaluate(
            split=args.split,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
        
        # Save metrics to file
        output_dir = Path('runs/eval')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / 'evaluation_metrics.txt', 'w') as f:
            f.write("Evaluation Metrics\n")
            f.write("================\n\n")
            f.write(f"Model: {args.model}\n")
            f.write(f"Dataset: {args.data}\n")
            f.write(f"Split: {args.split}\n")
            f.write(f"Confidence Threshold: {args.conf}\n")
            f.write(f"IOU Threshold: {args.iou}\n\n")
            f.write("Results:\n")
            f.write(f"mAP@0.5: {metrics['mAP50']:.4f}\n")
            f.write(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}\n")
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall: {metrics['recall']:.4f}\n")
            f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
        
        print(f"\nEvaluation complete! Results saved to {output_dir}")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        raise

if __name__ == "__main__":
    main()
