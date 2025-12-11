import torch
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from datasets import Dataset, DatasetDict, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

def load_dataset_from_excel(file_path):
    """
    Load dataset from an Excel file and convert labels to binary format.
    Args:
        file_path: Path to the Excel file
    Return:
        Dataset object with 'text' and binary 'label' columns
    """
    df = pd.read_excel(file_path, usecols=["sentence", "Label_bias"])
    dataset = Dataset.from_pandas(df)["train"]
    bias_label = {"Biased":1, "Non-biased":0}
    dataset = dataset.map(lambda x: {"label": bias_label[x["Label_bias"]]})
    return dataset

def tokenize_function(tokenizer,
                      example,):
    """
    Function to tokenize the 'text' column
    Padding is set to max_length to pad all sentences to the same length
    Trunction is set to true to cut sentences that are too long

    Args:
        tokenizer: AutoTokenizer to use to do the tokenization task
        example: Dataset containing of text column

    Return:
        Tokenized output
    """
    return tokenizer(example["text"], padding="max_length", truncation=True)

def freeze_layers(model, num_frozen_layers):
    """
    Freeze the first num_frozen_layers transformer layers of the model (botton layers).
    
    Args:
        model: RoBERTa model to freeze layers in
        num_frozen_layers: Number of transformer layers to freeze from the bottom (0-12 for roberta-base)
    """
    
    # Calculate which layers to freeze 
    end_freeze_idx = min(12, num_frozen_layers)
    
    # Freeze specified number of layers from the bottom
    for layer_idx in range(0, end_freeze_idx):
        for param in model.roberta.encoder.layer[layer_idx].parameters():
            param.requires_grad = False

def count_trainable_params(model):
    """
    Count the number of trainable parameters in the model.
    
    Args:
        model: Model to count trainable parameters for
        
    Return:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def compute_metrics(eval_pred):
    """
    Computes metric in the form that will be called by Trainer during evaluation

    Args:
        eval_pred: prediction output from the model

    Returns:
        dictionary in form "accuracy": accuracy
    """
    predictions, labels = eval_pred

    # Get the predictions by finding the class with the highest logit
    predictions = np.argmax(predictions, axis=1)
    f1_scores = f1_score(labels, predictions, average='weighted')
    
    return {"f1": f1_scores}

def train_model(train_dataset,
                eval_dataset,
                num_frozen_layers,
                output_dir):
    """
    Function to train(fine-tune) the model with specified number of frozen layers

    Args:
        train_dataset: Dataset to use for training
        eval_dataset: Dataset to use for evaluation
        num_frozen_layers: Number of transformer layers to freeze
        output_dir: Directory to save results for this model

    Return:
        Tuple of (model, metrics, train_time)
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        "roberta-base", num_labels=2)
    
    # Freeze specified number of layers
    freeze_layers(model, num_frozen_layers)
    
    trainable_params = count_trainable_params(model)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"\n{'='*60}")
    print(f"Training with {num_frozen_layers} frozen layers")
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")
    print(f"Trainable ratio: {trainable_params/total_params*100:.2f}%")
    print(f"{'='*60}\n")

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16, 
        num_train_epochs=3,
        metric_for_best_model="f1",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=100, # monitor training loss every 100 training steps
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    # Record training time
    print("Starting training")
    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time
    print("\nTraining finished")
    
    # Get final evaluation metrics on validation set
    eval_results = trainer.evaluate()
    
    return model, eval_results, trainable_params, total_params, train_time

def compute_metrics_on_test_set(model, tokenized_test_dataset):
    """
    Compute F1 score and other metrics on test set.
    
    Args:
        model: Trained model
        tokenized_test_dataset: Tokenized test dataset
        
    Return:
        Dictionary containing F1 score, accuracy, precision, and recall
    """
    # Create trainer for prediction only
    trainer = Trainer(model=model)
    
    # Get predictions
    predictions = trainer.predict(tokenized_test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids
    
    # Compute metrics
    f1 = f1_score(labels, preds, average='weighted')
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average='weighted', zero_division=0)
    recall = recall_score(labels, preds, average='weighted', zero_division=0)
    
    return {
        'test_f1': f1,
        'test_accuracy': accuracy,
        'test_precision': precision,
        'test_recall': recall,
    }

def plot_results(results_df, output_dir):
    """
    Adaptive plotting: produces available plots based on data columns
    - Test F1 vs Frozen Layers (always)
    - Training Time vs Frozen Layers (if train_time_minutes available)
    - Test F1 vs Training Time (if both train_time_minutes and frozen_layers available)
    """
    results_df = results_df.dropna(subset=['frozen_layers', 'test_f1'])
    if results_df.empty:
        print("No valid results to plot")
        return

    results_df = results_df.sort_values('frozen_layers')
    x = results_df['frozen_layers']
    saved_plots = []

    # 1) Test F1 Score vs Frozen Layers (always available)
    plt.figure(figsize=(8, 5))
    plt.plot(x, results_df['test_f1'], 'o-', color='#2E86AB', linewidth=2)
    plt.xlabel('Frozen Layers (from bottom)')
    plt.ylabel('Test F1')
    plt.title('Test F1 Score vs Frozen Layers')
    plt.grid(alpha=0.3)
    for xi, yi in zip(x, results_df['test_f1']):
        plt.annotate(f'{yi:.4f}', (xi, yi), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
    f1_path = os.path.join(output_dir, 'f1_vs_frozen.png')
    plt.tight_layout()
    plt.savefig(f1_path, dpi=200)
    plt.close()
    saved_plots.append(f1_path)

    # 2) Training Time vs Frozen Layers (if available)
    if 'train_time_minutes' in results_df.columns:
        results_df_time = results_df.dropna(subset=['train_time_minutes'])
        if not results_df_time.empty:
            plt.figure(figsize=(8, 5))
            plt.plot(results_df_time['frozen_layers'], results_df_time['train_time_minutes'], 'o-', color='#F18F01', linewidth=2)
            plt.xlabel('Frozen Layers (from bottom)')
            plt.ylabel('Training Time (minutes)')
            plt.title('Training Time vs Frozen Layers')
            plt.grid(alpha=0.3)
            for xi, yi in zip(results_df_time['frozen_layers'], results_df_time['train_time_minutes']):
                plt.annotate(f'{yi:.2f}m', (xi, yi), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
            time_path = os.path.join(output_dir, 'training_time_vs_frozen.png')
            plt.tight_layout()
            plt.savefig(time_path, dpi=200)
            plt.close()
            saved_plots.append(time_path)

    # 3) Test F1 Score vs Training Time (if both available)
    if 'train_time_minutes' in results_df.columns:
        results_df_eff = results_df.dropna(subset=['train_time_minutes'])
        if not results_df_eff.empty:
            plt.figure(figsize=(8, 6))
            sc = plt.scatter(results_df_eff['train_time_minutes'], results_df_eff['test_f1'], c=results_df_eff['frozen_layers'], cmap='viridis', s=100, edgecolor='k')
            for _, row in results_df_eff.iterrows():
                plt.annotate(f"F={int(row['frozen_layers'])}", (row['train_time_minutes'], row['test_f1']), textcoords='offset points', xytext=(6, 4), fontsize=9)
            plt.xlabel('Training Time (minutes)')
            plt.ylabel('Test F1')
            plt.title('Test F1 vs Training Time')
            plt.grid(alpha=0.3)
            cbar = plt.colorbar(sc)
            cbar.set_label('Frozen Layers')
            efficiency_path = os.path.join(output_dir, 'f1_vs_training_time.png')
            plt.tight_layout()
            plt.savefig(efficiency_path, dpi=200)
            plt.close()
            saved_plots.append(efficiency_path)

    print(f"Saved plots: {', '.join(saved_plots)}")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description='Fine-tune roberta-base with different frozen-layer settings')
    parser.add_argument('--train', action='store_true', help='Run training experiments')
    parser.add_argument('--test', action='store_true', help='Run test-only evaluation for saved models')
    parser.add_argument('--results_dir', default='./result_models', help='Directory where model outputs are saved')
    parser.add_argument('--frozen', default=None, help='Comma-separated frozen layer counts to test (overrides defaults)')
    args = parser.parse_args()

    # Set tokenizer and top output directory
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    base_output_dir = args.results_dir

    # train mode
    if args.train or (not args.train and not args.test):
        results_summary = []

        # extract frozen layer choices for training
        if args.frozen:
            frozen_layer_counts = [int(x) for x in args.frozen.split(',')]
        else:
            frozen_layer_counts = [0, 3, 6, 9, 12]

        print("\n" + "="*60)
        print("Starting multi-layer fine-tuning experiments")
        print(f"Testing {len(frozen_layer_counts)} different configurations")
        print(f"Frozen layer counts: {frozen_layer_counts}")
        print("="*60)

        train_dataset = load_dataset_from_excel("../data/labeled_train_dataset.xlsx")
        valid_dataset = load_dataset_from_excel("../data/labeled_valid_dataset.xlsx")
        test_dataset = load_dataset_from_excel("../data/labeled_test_dataset.xlsx")
        tokenized_trainset = train_dataset.map(lambda x: tokenize_function(tokenizer, x), batched=True)
        tokenized_validset = valid_dataset.map(lambda x: tokenize_function(tokenizer, x), batched=True)
        tokenized_testset = train_dataset.map(lambda x: tokenize_function(tokenizer, x), batched=True)

        for num_frozen in frozen_layer_counts:
            output_dir = os.path.join(base_output_dir, f"frozen_layers_{num_frozen}")
            os.makedirs(output_dir, exist_ok=True)
            try:
                # Train model with specified frozen layers
                model, eval_results, trainable_params, total_params, train_time = train_model(
                    tokenized_trainset, tokenized_validset, num_frozen, output_dir)
                
                # Compute test set metrics
                test_metrics = compute_metrics_on_test_set(model, tokenized_testset)

                result_record = {
                    "frozen_layers": num_frozen,
                    "trainable_params": trainable_params,
                    "total_params": total_params,
                    "trainable_ratio": trainable_params / total_params,
                    "train_time_seconds": train_time,
                    "train_time_minutes": train_time / 60,
                }
                for key, value in eval_results.items():
                    result_record[f"val_{key}"] = value
                for key, value in test_metrics.items():
                    result_record[key] = value

                results_summary.append(result_record)
                print(f"\nResults for {num_frozen} frozen layers:")
                print(f"  Training time (minutes): {train_time/60:.2f}")
                print(f"  Test F1 Score: {test_metrics['test_f1']:.4f}")
                print(f"  Saved to: {output_dir}")

            except Exception as e:
                print(f"\nError training with {num_frozen} frozen layers: {e}")
                results_summary.append({"frozen_layers": num_frozen, "error": str(e)})

        results_df = pd.DataFrame(results_summary)
        results_summary_path = os.path.join(base_output_dir, f"summary.csv")
        results_df.to_csv(results_summary_path, index=False)
        print(f"\nFull results saved to: {results_summary_path}")
        print("Generating performance comparison plots...")
        plot_results(results_df, base_output_dir)

    # test mode: evaluate saved models under results_dir
    if args.test:
        print("\nRunning test-only evaluation for saved models in:", base_output_dir)
        model_dirs = [os.path.join(base_output_dir, d) for d in os.listdir(base_output_dir)
                      if os.path.isdir(os.path.join(base_output_dir, d)) and d.startswith('frozen_layers_')]
        model_dirs.sort()
        test_results = []
        test_dataset = load_dataset_from_excel("../data/labeled_test_dataset.xlsx")
        tokenized_testset = test_dataset.map(lambda x: tokenize_function(tokenizer, x), batched=True)
        for md in model_dirs:
            try:
                print(f"Loading model from {md}")
                model = AutoModelForSequenceClassification.from_pretrained(md)
                test_metrics = compute_metrics_on_test_set(model, tokenized_testset)
                # try to parse frozen count from folder name
                matched = md.split('frozen_layers_')[-1].split('_')[0]
                frozen_val = int(matched) if matched.isdigit() else None
                rec = {"model_dir": md, "frozen_layers": frozen_val}
                rec.update(test_metrics)
                test_results.append(rec)
                print(f"  Test F1: {test_metrics['test_f1']:.4f}")
            except Exception as e:
                print(f"  Error evaluating {md}: {e}")
        if test_results:
            test_df = pd.DataFrame(test_results)
            test_summary_path = os.path.join(base_output_dir, f"test_summary_.csv")
            test_df.to_csv(test_summary_path, index=False)
            print(f"Test summary saved to: {test_summary_path}")
            plot_results(test_df, base_output_dir)
    






