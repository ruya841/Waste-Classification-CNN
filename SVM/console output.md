```
PS E:\Projects\LearningFromData\Waste-Classification-CNN> python .\waste_svm_pipeline.py                                                       
======================================================================
STEP 1: download, list and audit the data
======================================================================
Downloading to C:\Users\zaher\.cache\kagglehub\datasets\sujaykapadnis\cnn-waste-classification-image-dataset\1.archive...
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 212M/212M [00:32<00:00, 6.76MB/s]
Extracting files...
Dataset folder: C:\Users\zaher\.cache\kagglehub\datasets\sujaykapadnis\cnn-waste-classification-image-dataset\versions\1
Images found: 24705
label
organic       13880
recyclable    10825
  audited 2000/24705 images...
  audited 4000/24705 images...
  audited 6000/24705 images...
  audited 8000/24705 images...
  audited 10000/24705 images...
  audited 12000/24705 images...
  audited 14000/24705 images...
  audited 16000/24705 images...
  audited 18000/24705 images...
  audited 20000/24705 images...
  audited 22000/24705 images...
  audited 24000/24705 images...

--- DATA AUDIT ---
Corrupted / unreadable files removed : 0
Duplicate copies removed             : 325
Conflicting-label groups (all removed): 1 (2 files)
Images kept                          : 24378
======================================================================
STEP 2: feature extraction
======================================================================
Feature vector = color 24 + HOG 1764 + LBP 160 = 1948 values per image

Extracting features from 24378 images (1948 values each)...
[Parallel(n_jobs=-1)]: Using backend LokyBackend with 8 concurrent workers.
[Parallel(n_jobs=-1)]: Done   2 tasks      | elapsed:    2.7s
[Parallel(n_jobs=-1)]: Done  56 tasks      | elapsed:    3.2s
[Parallel(n_jobs=-1)]: Done 616 tasks      | elapsed:    6.4s
[Parallel(n_jobs=-1)]: Done 1624 tasks      | elapsed:   11.6s
[Parallel(n_jobs=-1)]: Done 2920 tasks      | elapsed:   18.7s
[Parallel(n_jobs=-1)]: Done 4504 tasks      | elapsed:   27.2s
[Parallel(n_jobs=-1)]: Done 6376 tasks      | elapsed:   37.4s
[Parallel(n_jobs=-1)]: Done 8536 tasks      | elapsed:   48.9s
[Parallel(n_jobs=-1)]: Done 10984 tasks      | elapsed:  1.0min
[Parallel(n_jobs=-1)]: Done 13720 tasks      | elapsed:  1.3min
[Parallel(n_jobs=-1)]: Done 16744 tasks      | elapsed:  1.6min
[Parallel(n_jobs=-1)]: Done 20056 tasks      | elapsed:  1.9min
[Parallel(n_jobs=-1)]: Done 23656 tasks      | elapsed:  2.2min
[Parallel(n_jobs=-1)]: Done 24378 out of 24378 | elapsed:  2.3min finished
Feature extraction took 135.4s
======================================================================
STEP 3: train / validation / test split
======================================================================

Split sizes -> train: 19502, validation: 2438, test: 2438
======================================================================
STEP 4: how much can HOG be reduced?
======================================================================
======================================================================
STEP 5: hyperparameter tuning (cross-validation)
======================================================================

Grid search: 36 combinations x 5 folds on 6000 training images...
Fitting 5 folds for each of 36 candidates, totalling 180 fits
Grid search took 431.9s
Best CV macro-F1: 0.8645
Best parameters : {'blocks__hog__pca__n_components': 200, 'blocks__hog__weight__weight': 0.5, 'svm__C': 1, 'svm__gamma': 'scale'}
======================================================================
STEP 6: ablation study (validation set)
======================================================================

Ablation on 8000 training images, scored on validation:
  Color only                 features=24    F1=0.8060 AUC=0.8887 fit=3.3s
  HOG only (PCA)             features=200   F1=0.7981 AUC=0.8673 fit=12.5s
  LBP only                   features=160   F1=0.7897 AUC=0.8741 fit=7.9s
  Color + HOG (PCA)          features=224   F1=0.8542 AUC=0.9334 fit=8.7s
  All three, HOG with PCA    features=384   F1=0.8717 AUC=0.9437 fit=12.1s
  All three, NO PCA          features=1948  F1=0.8713 AUC=0.9435 fit=39.3s

                  setup  n_features  val_f1_macro  val_roc_auc  fit_time_s  predict_time_s
             Color only          24      0.805965     0.888666    3.324288        1.418777
         HOG only (PCA)         200      0.798137     0.867270   12.540893        3.929241
               LBP only         160      0.789736     0.874107    7.930530        2.956843
      Color + HOG (PCA)         224      0.854238     0.933407    8.682857        2.983729
All three, HOG with PCA         384      0.871681     0.943728   12.142540        3.964781
      All three, NO PCA        1948      0.871277     0.943547   39.301731       17.271213
======================================================================
STEP 7: train the final model
======================================================================
Training time: 61.8s
Support vectors: 7769 / 19502 (39.8% of the training set)
A high percentage means the classes overlap a lot in feature space.
======================================================================
STEP 8: evaluation
======================================================================

[VALIDATION] accuracy=0.8876  precision=0.8538  recall=0.9011  F1=0.8768  macro-F1=0.8867  AUC=0.9534  predict_time=8.95s

[TEST] accuracy=0.8778  precision=0.8462  recall=0.8853  F1=0.8653  macro-F1=0.8767  AUC=0.9443  predict_time=8.91s

Classification report (test):
              precision    recall  f1-score   support

     organic     0.9051    0.8718    0.8881      1357
  recyclable     0.8462    0.8853    0.8653      1081

    accuracy                         0.8778      2438
   macro avg     0.8756    0.8785    0.8767      2438
weighted avg     0.8790    0.8778    0.8780      2438

Confusion matrix (test) [rows = true, cols = predicted]:
[[1183  174]
 [ 124  957]]

```