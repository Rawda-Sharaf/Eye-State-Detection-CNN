# Eye State Detection (Open vs Closed) with a CNN

Classifies grayscale eye crops as open or closed with a convolutional neural network trained from scratch. Detecting closed eyes is a building block for driver-drowsiness alerts.

## Results

Scores on the dataset's separate test folder (600 images):

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Closed eyes | 1.00 | 0.86 | 0.92 | 240 |
| Open eyes | 0.91 | 1.00 | 0.95 | 360 |
| **Overall accuracy** | | | **0.94** | 600 |

- Every image the model calls "closed" really is closed (precision 1.00).
- It misses 14% of closed eyes, labelling them as open. For a drowsiness alert, those are the costly errors, so a lower decision threshold for "closed" would be worth testing.
- Validation accuracy reached 100% while test accuracy is 94%. The validation split comes from the training folder, so it is probably more similar to the training images than the test folder is.

## Approach

1. **Data:** 3,400 training images (1,760 open, 1,640 closed) and 600 test images, converted to grayscale and resized to 91 × 91.
2. **Model 1:** a deeper CNN (5 convolution blocks with batch normalisation, about 19.8 million parameters).
3. **Model 2 (evaluated):** a smaller CNN with three convolution and pooling blocks.
4. **Training:** Adam, binary cross-entropy, batch size 64, 20% validation split, early stopping and learning-rate reduction.

## Dataset

[Eyes Open or Closed](https://www.kaggle.com/datasets/akshitmadan/eyes-open-or-closed) on Kaggle. The notebook downloads it with `kagglehub`.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook eye_state_cnn.ipynb
```

A GPU runtime is recommended for the first model.

## Author

Rawda Khaled Mohamed · [GitHub](https://github.com/Rawda-Sharaf) · [LinkedIn](https://www.linkedin.com/in/rawda-khaled-sharaf)
