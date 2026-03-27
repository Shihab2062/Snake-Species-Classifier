# Image Classification with CNN and Vision Transformers

A comprehensive deep learning project for multi-class image classification using hybrid embeddings from CNNs and Vision Transformers (ViT). This notebook implements state-of-the-art techniques including data augmentation, ensemble methods, and advanced hyperparameter optimization.

## Project Overview

This project demonstrates a complete ML pipeline for image classification:

1. **Data Preparation & Analysis**
   - Dataset scanning and class distribution analysis
   - Corrupted image detection
   - Stratified train/val/test splits (70/15/15)
   - Image size analysis and visualization

2. **Model Architectures**
   - **CNN Backbone**: EfficientNetV2-S (pre-trained on ImageNet)
   - **Vision Transformer (ViT)**: ViT Base 16-Patch (pre-trained)
   - **Hybrid Features**: Concatenated CNN + ViT embeddings
   - **MLP Classifier**: Multi-layer perceptron on extracted features

3. **Training Pipeline**
   - Mixed precision training (AMP) for efficiency
   - Exponential Moving Average (EMA) for model smoothing
   - Cosine annealing learning rate scheduler
   - Gradient clipping and early stopping
   - Class-weighted loss for imbalanced datasets

4. **Data Augmentation**
   - RandAugment (rand-m7-mstd0.5)
   - Random erasing (re_prob=0.10)
   - MixUp and CutMix augmentation
   - Model-specific normalization

5. **Hyperparameter Optimization**
   - Optuna-based hyperparameter tuning
   - Baseline model comparisons
   - Custom model architecture search

6. **Evaluation & Visualization**
   - Accuracy, balanced accuracy, F1-score metrics
   - Confusion matrices and classification reports
   - Training history plots
   - t-SNE embeddings visualization
   - Feature attribution analysis (Captum)

## Requirements

- PyTorch with CUDA support
- torchvision
- timm (PyTorch Image Models)
- scikit-learn
- pandas & numpy
- OpenCV (cv2)
- matplotlib
- Optuna (hyperparameter optimization)
- Captum (feature attribution)
- Google Drive API (for Colab integration)

## Configuration

Edit the `CFG` dataclass for project parameters:

```python
CFG:
  dataset_path: "/content/drive/MyDrive/ml-project2/dataset"  # Dataset root
  batch_size: 32
  epochs_quick: 6                                             # Quick baseline training
  epochs_full: 14                                             # Full training
  patience: 5                                                 # Early stopping patience
  lr: 3e-4                                                    # Learning rate
  label_smoothing: 0.05                                       # Label smoothing
  img_size: 224                                               # Input image size
  img_size_big: 384                                           # Larger resolution variant
  mixup: 0.2                                                  # MixUp probability
  cutmix: 0.2                                                 # CutMix probability
```

## Dataset Structure

```
dataset/
├── class_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── class_2/
│   └── ...
└── class_n/
    └── ...
```

## Usage

1. **Mount Google Drive** (for Colab): Sets up dataset access
2. **Data Analysis**: Scans dataset, visualizes class distribution, detects issues
3. **Transform Creation**: Builds model-specific augmentation pipelines
4. **Data Loading**: Creates stratified train/val/test DataLoaders
5. **Model Training**: Trains CNN/ViT backbone models with EMA
6. **Embedding Extraction**: Extracts features from trained models
7. **Embedding Visualization**: t-SNE plots for feature space analysis
8. **MLP Classification**: Trains classifier on extracted embeddings
9. **Hyperparameter Tuning**: Optuna-based optimization for best performance
10. **Final Evaluation**: Test set evaluation with metrics and visualizations

## Key Features

✓ **Production-Ready Code**: Modular, well-structured implementation  
✓ **Multiple Backbones**: Easy to swap CNN/ViT models  
✓ **Robust Training**: Mixed precision, gradient clipping, EMA  
✓ **Comprehensive Evaluation**: Multiple metrics and visualizations  
✓ **Hyperparameter Search**: Automated tuning with Optuna  
✓ **Explainability**: Feature attribution analysis with Captum  
✓ **Scalability**: Efficient data loading and GPU utilization  

## Metrics

- **Accuracy**: Standard classification accuracy
- **Balanced Accuracy**: Handles class imbalance
- **F1-Score**: Macro-averaged for multi-class problems
- **Loss**: Cross-entropy with label smoothing

## Model Performance Tracking

Training metrics are logged per epoch including:
- Training loss & accuracy
- Validation loss & accuracy  
- Validation F1-score
- Learning rate schedule

## Environment

- **Device**: GPU (CUDA) or CPU
- **Framework**: PyTorch 2.x recommended
- **Python**: 3.8+
- **Platform**: Google Colab (with Drive integration) or local GPU

## Seed & Reproducibility

All randomness is controlled via `seed_everything(42)`:
- Random package
- NumPy random state
- PyTorch seed (CPU & CUDA)
- cuDNN benchmark mode

## Tips for Best Results

1. **Data Quality**: Ensure images are properly labeled and uncorrupted
2. **Batch Size**: Increase for better gradient estimates (GPU permitting)
3. **Learning Rate**: Start with 3e-4 and adjust based on validation loss
4. **Epochs**: Use `epochs_quick` for experimentation, `epochs_full` for final training
5. **Image Size**: Larger sizes (384x384) improve accuracy but require more memory
6. **Augmentation**: Adjust `mixup` and `cutmix` probabilities based on dataset diversity

## References

- [EfficientNetV2](https://github.com/google/automl/tree/master/efficientnetv2)
- [Vision Transformer](https://github.com/google-research/vision_transformer)
- [timm Library](https://github.com/huggingface/pytorch-image-models)
- [PyTorch Optuna Integration](https://optuna.readthedocs.io/)
- [Captum Attribution](https://captum.ai/)

## License

This project is provided as-is for educational and research purposes.
