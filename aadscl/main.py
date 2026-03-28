#!/usr/bin/env python3
"""
Self-Supervised Acoustic Anomaly Detection via Contrastive Learning
Main entry point for training and evaluation.
"""
import argparse
import torch
import numpy as np
from .train_test import train_test
from .trainer import trainer
from .test import test

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser(description='SADCL: Self-Supervised Acoustic Anomaly Detection')
    parser.add_argument('--machine', type=str, default='Pump', help='Machine type (Pump/Fan/Valve/Slider)')
    parser.add_argument('--id', type=int, default=0, help='Machine ID')
    parser.add_argument('--epochs', type=int, default=400, help='Number of training epochs')
    parser.add_argument('--pretrain', action='store_true', help='Load pretrained model instead of training')
    parser.add_argument('--save_path', type=str, default='state_dict_model.pt', help='Path to save/load model')
    parser.add_argument('--verbosity', type=int, default=1, help='Verbosity level (0=silent, 1=epoch loss)')
    parser.add_argument('--num_runs', type=int, default=5, help='Number of evaluation runs to average')
    args = parser.parse_args()

    print(f"Using device: {device}")
    print(f"{'='*50}")

    # Prepare data
    print("Preparing data...")
    Train, Test = train_test(machine=args.machine, id=args.id)
    print(f"{'='*50}")

    # Train or load model
    print("Training..." if not args.pretrain else "Loading pretrained model...")
    f, g, CLS = trainer(
        Train,
        num_epochs=args.epochs,
        verbosity=args.verbosity,
        pretrain=args.pretrain,
        save_path=args.save_path,
    )
    print(f"{'='*50}")

    # Evaluate
    print(f"Evaluating ({args.num_runs} runs)...")
    aucs = []
    for run in range(args.num_runs):
        auc = test(Test, f, Train)
        aucs.append(auc)

    avg_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    print(f"{'='*50}")
    print(f"Results for {args.machine} (ID {args.id}):")
    print(f"  Average AUC: {avg_auc:.4f} ({avg_auc*100:.2f}%) ± {std_auc*100:.2f}%")
    print(f"  Individual runs: {[f'{a:.4f}' for a in aucs]}")


if __name__ == '__main__':
    main()
