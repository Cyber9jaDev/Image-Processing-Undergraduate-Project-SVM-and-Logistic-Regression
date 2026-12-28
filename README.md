# Scotch Bonnet pepper quality grading

Grades Scotch Bonnet peppers (*Capsicum chinense* Jacq.) as good or bad from photos, comparing three models: logistic regression, a support vector machine (SVM) and a convolutional neural network (CNN).

This was my final-year project in Agricultural and Environmental Engineering at the University of Ibadan (July 2024). The research was later published:

> B. O. Oyefeso, R. R. Dinrifo and O. Ayodeji, "Quality Assessment of Scotch Bonnet Pepper (Capsicum Chinense Jacq) Using Image Processing Techniques", *ABUAD Journal of Engineering Research and Development*, vol. 9, no. 3, pp. 49–61, 2026. [Article](https://journals.abuad.edu.ng/ajerd/article/view/2795), DOI: 10.53982/ajerd.2026.0903.06-j

| Good | Good | Bad | Bad |
| --- | --- | --- | --- |
| <img src="data/sample-images/good-1.jpg" width="180" alt="Good pepper, part green and part orange"> | <img src="data/sample-images/good-3.jpg" width="180" alt="Good green pepper"> | <img src="data/sample-images/bad-1.jpg" width="180" alt="Bad red pepper with dark rot"> | <img src="data/sample-images/bad-3.jpg" width="180" alt="Bad collapsed red pepper"> |

## Watch how it works

[<img src="docs/video-preview.jpg" width="720" alt="Still from the video: bad peppers caught out of 21, SVM 1, logistic regression 5, CNN 18">](https://cyber9ja.com.ng/pepper/how-it-works.mp4)

[Play the video](https://cyber9ja.com.ng/pepper/how-it-works.mp4) (83 seconds, with narration). It shows how each model grades a pepper and how many of the bad test peppers it caught. The [Limitations](#limitations) section explains how far to trust the CNN result.

## Results

Figures from the thesis, on 91 test photos (70 good, 21 bad):

| Model | Accuracy | Bad peppers caught | Good peppers passed | Notebook |
| --- | --- | --- | --- | --- |
| Always answering "good" | 77% | 0 of 21 | 70 of 70 | baseline |
| SVM | 78% | 1 of 21 | 70 of 70 | [01](notebooks/01-svm-logistic-regression.ipynb) |
| Logistic regression | 80% | 5 of 21 | 68 of 70 | [01](notebooks/01-svm-logistic-regression.ipynb) |
| **CNN** | **97%** | **18 of 21** | **70 of 70** | [03](notebooks/03-cnn.ipynb) |

Most of the photos show good peppers, so accuracy alone is misleading. The two classical models barely beat the baseline. The CNN is the only one that caught most of the bad peppers.

## How it works

1. **Photos.** 455 photos (352 good, 103 bad) taken with a phone in a lit wooden box. Some ripe peppers were left in a polythene bag for several days to spoil.
2. **Split.** 364 training and 91 test photos, keeping the same share of good and bad in each. The CNN uses 73 of the 364 for validation.
3. **SVM and logistic regression.** Trained on brightness, size, position, shape and texture (GLCM) features extracted with OpenCV and scikit-image.
4. **CNN.** Three convolution layers and two hidden dense layers with dropout, trained for 10 epochs on 256 × 256 images with augmentation.

## What's here

| Path | Contents |
| --- | --- |
| `notebooks/01-svm-logistic-regression.ipynb` | SVM and logistic regression, with the thesis results |
| `notebooks/02-svm-logistic-regression-rerun.ipynb` | A later run on a different random split |
| `notebooks/03-cnn.ipynb` | CNN, with the thesis results |
| `data/features/` | Extracted features behind notebook 02 (`Train.csv`, `Test.csv`) |
| `data/sample-images/` | Seven example photos, reduced in size |
| `main.py` | Script version of the SVM and logistic regression pipeline |
| `model.joblib`, `scaler.joblib` | Saved logistic regression model and feature scaler |

The full photo set is over 2 GB, so it isn't in this repository.

## Running it

```bash
pip install -r requirements.txt
```

- **Without the photos:** open notebook 02 and point `params.csv_files` at `data/features`. Skip the cells that mount Drive, build the dataset and extract features, and start from "Reading CSV Files". This gives 75% for logistic regression and 79% for the SVM.
- **With the photos:** `main.py` expects `Good/`, `Bad/` and `csv_files/` folders inside `../Dataset`. The notebooks were written for Google Colab with the photos in Google Drive.

## Limitations

- **The "hue" feature is brightness.** The code converts photos to greyscale where HSV was intended, so `average_hue` holds mean brightness, and `average_saturation` and `average_value` are always 0. The classical models never saw colour.
- **Good and bad peppers were photographed on different days.** Some bad peppers also sit on stained paper, so the CNN may have learned the background as well as the pepper.
- **The CNN result comes from one training run.** A later run on a larger photo set labelled every pepper good (80% accuracy), so the 97% needs to be confirmed with repeated runs.
- **The SVM and logistic regression scores change with the split.** `01` and `02` use random splits without a fixed seed.

Next steps would be fixing the colour features, weighting the bad class, cropping out the background, and reporting cross-validated results.
