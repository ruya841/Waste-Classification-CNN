# Support vector machine for waste classification

Learning from Data | Fall 2026 | Group report draft

A radial basis function (RBF) support vector machine classified organic and recyclable waste images with 87.78% accuracy, 0.8767 macro-F1 and 0.9443 ROC-AUC on 2,438 held-out images. The model combined color, edge and texture features. In the validation ablation, reducing the edge features with PCA preserved nearly the same macro-F1 and cut fit time from 39.30 to 12.14 seconds.

## Dataset audit and evaluation split

The run used version 1 of Sujay Kapadnis’s Kaggle CNN: Waste Classification [Image] Dataset [1]. It found 24,705 images in the class folders, including 13,880 organic and 10,825 recyclable. The audit used Pillow to verify image files and SHA-256 to identify byte-for-byte duplicates. It found zero unreadable files, removed 325 redundant copies and excluded two identical files assigned conflicting labels. The cleaned dataset contained 24,378 images [2].

The cleaned images were assigned to stratified training, validation and test sets in an 80/10/10 ratio using seed 42. Organic was label 0 and recyclable was label 1. The majority class accounted for 55.64% of the training set.

| **Split**  | **Organic** | **Recyclable** | **Total** |
|------------|-------------|----------------|-----------|
| Training   | 10,851      | 8,651          | 19,502    |
| Validation | 1,356       | 1,082          | 2,438     |
| Test       | 1,357       | 1,081          | 2,438     |
| Total      | 13,564      | 10,814         | 24,378    |

*Table 1. Class counts from the saved split manifest [2].*

## Image representation and SVM pipeline

Each image was resized to 128 × 128 pixels. Three feature blocks described complementary properties. HSV histograms summarized color in 24 values, histograms of oriented gradients (HOG) summarized edges in 1,764 values, and local binary pattern (LBP) histograms summarized texture in 160 values across a 4 × 4 grid.

A scikit-learn pipeline standardized each block, applied PCA to HOG, and scaled each block by its training variance and assigned weight. All fitted transformations were learned inside each training fold during tuning, then fitted again on the full training split for the final model. The RBF kernel allowed a nonlinear decision boundary. Inverse-frequency class weights gave the less common recyclable class more weight in the fit [2].

## Hyperparameter search and feature ablation

A grid search evaluated 36 settings using five-fold stratified cross-validation on 6,000 training images. It varied the HOG PCA size (50, 100 or 200), HOG weight (0.5 or 1.0), C (1 or 10) and gamma (scale, 0.1 or 0.03). Macro-F1 gave equal weight to both classes. The selected setting used 200 HOG components, a HOG weight of 0.5, C = 1 and gamma = scale. Its mean CV macro-F1 was 0.8645, with a fold standard deviation of 0.0064. The best 50-component run scored 0.8641, so the advantage of 200 components was small [2].

![Figure 1a. Cumulative explained variance for standardized HOG features.](pca_explained_variance.png)

![Figure 1b. Best cross-validation macro-F1 by HOG PCA size.](cv_score_vs_pca_components.png)

*Figures 1a and 1b. Cumulative HOG variance and best cross-validation macro-F1 by PCA size.*

The first 200 components explained roughly 81% of standardized HOG variance, as shown in Figure 1a. The 200-component setting was selected for its CV score. It reduced the full vector from 1,948 to 384 features, a reduction of 80.3%.

The ablation fit each configuration on the same stratified sample of 8,000 training images and evaluated it on validation. The configurations inherited the selected SVM settings. The scale setting for gamma adapts to the transformed features [2].

| **Feature setup**        | **Features** | **Macro-F1** | **ROC-AUC** | **Fit (s)** | **Score (s)** |
|--------------------------|--------------|--------------|-------------|-------------|---------------|
| Color only               | 24           | 0.8060       | 0.8887      | 3.32        | 1.42          |
| HOG only, with PCA       | 200          | 0.7981       | 0.8673      | 12.54       | 3.93          |
| LBP only                 | 160          | 0.7897       | 0.8741      | 7.93        | 2.96          |
| Color + HOG, with PCA    | 224          | 0.8542       | 0.9334      | 8.68        | 2.98          |
| All three, with HOG PCA  | 384          | 0.8717       | 0.9437      | 12.14       | 3.96          |
| All three, with full HOG | 1,948        | 0.8713       | 0.9435      | 39.30       | 17.27         |

*Table 2. Validation ablation. Score time covers decision scores for the validation split.*

Color was the strongest single block. Adding LBP to color and reduced HOG increased macro-F1 from 0.8542 to 0.8717. With all three blocks, the PCA version fit 3.24 times as fast and scored 4.36 times as fast as the full HOG version. The 0.0004 macro-F1 difference supports a computational benefit with similar predictive performance in this experiment.

## Held-out evaluation

The selected model was fitted on all 19,502 training images. An SVM decision score above zero indicated recyclable waste. Precision, recall and class-specific F1 refer to recyclable, while macro-F1 averages F1 across both classes. ROC-AUC used the continuous decision scores [2].

| **Metric**             | **Validation** | **Test** |
|------------------------|----------------|----------|
| Accuracy               | 88.76%         | 87.78%   |
| Precision (recyclable) | 0.8538         | 0.8462   |
| Recall (recyclable)    | 0.9011         | 0.8853   |
| F1 (recyclable)        | 0.8768         | 0.8653   |
| Macro-F1               | 0.8867         | 0.8767   |
| ROC-AUC                | 0.9534         | 0.9443   |

*Table 3. Final SVM metrics on the validation and test splits.*

![Figure 2a. Confusion matrix for the test split.](confusion_matrix_test.png)

![Figure 2b. ROC curve for the test split.](roc_curve_test.png)

*Figures 2a and 2b. Confusion matrix and ROC curve for the test split.*

The model correctly classified 1,183 of 1,357 organic images and 957 of 1,081 recyclable images. It predicted recyclable for 174 organic images, which could contaminate a recycling stream. It predicted organic for 124 recyclable images, which could divert recoverable material. Organic recall was 87.18%, and recyclable recall was 88.53%.

An always-organic baseline selected from the training labels scored 55.66% test accuracy and 0.3576 macro-F1 on the same test split. Constant scores give ROC-AUC of 0.5000. The SVM improved on this baseline by 32.12 percentage points in accuracy and by 0.5191 in macro-F1.

Test macro-F1 was 0.0100 below validation macro-F1. The two held-out scores are close on these splits. A training score or learning curve would give a fuller picture of overfitting and underfitting. The grid-search score came from a smaller training sample.

## Error patterns and practical limitations

![Figure 3. First 12 misclassified test examples in test-set order.](misclassified_examples.png)

*Figure 3. First 12 misclassified test examples in test-set order. This selection illustrates individual errors.*

The examples include carrots with packaging, brightly colored plastic straws and a spoon image with overlaid text. These cases suggest that packaging, backgrounds or text may influence predictions when the model relies on global color and local texture and edge statistics. One image labeled organic contains a foam-like object, which warrants a label review. Estimating the frequency of each error type would require reviewing a representative sample.

Feature extraction took 135.4 seconds across the dataset, grid search took 431.9 seconds, and the final pipeline fit took 61.8 seconds. Computing decision scores for the test split took 8.91 seconds after image features were extracted. The model retained 7,769 support vectors (39.8% of training images). This helps explain the cost of scoring and makes individual decisions harder to trace to a single feature. The ablation provides evidence about feature groups, while the nonlinear model combines them in its decision function.

The audit identified exact copies. Near-duplicates and visual differences between the dataset and real sorting environments remain potential sources of error. Actual recyclability also depends on material, contamination and local collection rules. Evaluation with independently collected images would test whether these results transfer to those settings.

## Integration with the group report

Use the saved image assignments for CNN and logistic regression. The manifest uses absolute Windows paths. Share a dataset-relative path or stable ID for each image. Compare all three models and the majority baseline on the same test set. Use the agreed validation metric for model selection, and record timing scope, hardware, the dataset license and member contributions.

## References

[1] Sujay Kapadnis, [CNN: Waste Classification \[Image\] Dataset](https://www.kaggle.com/datasets/sujaykapadnis/cnn-waste-classification-image-dataset), Kaggle, version 1.

[2] Group project artifacts. waste_svm_pipeline.py, console output.md, splits.csv, cv_results.csv, ablation.csv, metrics.json and the saved evaluation plots. The pipeline uses scikit-learn, scikit-image and Pillow.
