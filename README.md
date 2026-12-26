# Image Classification System

Recognises 10 types of clothing in a photo. It compares five models on small product images, then shows what it takes to make the idea work on real photos.

Built with TensorFlow, Scikit-learn, scikit-image, ONNX Runtime and Streamlit.

![Demo page showing a prediction for a photo of a dress](docs/screenshot.png)

## The problem

Online shops receive many clothing photos, and sorting them by hand is slow. A computer can do it, but two questions come first:

1. A neural network takes far longer to train than a classical model. Is the gain worth it?
2. Does a model with a high test score also work on photos taken by ordinary people?

This project measures both.

## Existing solutions

Checked in December 2026.

| Solution | What it offers | Limits |
|---|---|---|
| [Google Cloud Vision](https://cloud.google.com/vision/pricing) | Ready-made image labels through an API | 1,000 free labels a month, then $1.50 per 1,000; photos are sent to a server |
| [Teachable Machine](https://blog.google/technology/ai/teachable-machine) | Trains an image model in the browser without code | Little control over the model and its settings |
| Large networks | About [96% on Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist#benchmark), as reported by their authors | Need much more computing power |

**What this project does differently**

- Five models are compared on exactly the same images.
- The winner is then tested on real photos, where it fails. This page shows by how much, and how it was fixed.
- The mistakes and the weak spots are published, not hidden.
- The final model is small (9 MB) and runs on an ordinary computer. No photo is sent to an outside service.
- The demo does not need TensorFlow, because the trained models are stored in the ONNX format.

## Results

### Part 1: five models on the same product images

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) has 70,000 small grayscale product images. The winner was chosen on validation images. The test images were used only to report the results.

| Model | Validation accuracy | Test accuracy | Test mistakes (of 10,000) |
|---|---|---|---|
| Random Forest | 87.4% | 86.7% | 1,329 |
| Logistic Regression | 87.9% | 86.9% | 1,307 |
| K-Nearest Neighbours | 88.1% | 87.3% | 1,272 |
| SVM (RBF kernel) | 91.8% | 90.8% | 922 |
| **CNN (TensorFlow)** | **94.4%** | **93.7%** | **627** |

- **The CNN made 32% fewer mistakes than the SVM**, the best classical model.
- **HOG features helped:** with them, the SVM rose from 90.7% to 91.8% on validation images.
- **Tuning helped:** an early version of the CNN used more dropout and reached 92.8% on validation images. Less dropout and five more epochs raised it to 94.4%.
- **The cost:** the SVM trained in 43 seconds and the CNN in 26 minutes on a 2-core CPU.

### Part 2: real photos

The [Clothing Dataset](https://github.com/alexeygrigorev/clothing-dataset-small) has 3,781 colour photos of clothes lying on beds and floors or hanging on hangers. Both models were tested on the 318 test photos of types that they both know:

| Model | Learned from | Right on real photos |
|---|---|---|
| Small CNN from part 1 | 50,000 small gray product images | 129 of 318 (40.6%) |
| **Photo model (MobileNetV2)** | ImageNet, then 3,068 real photos | **288 of 318 (90.6%)** |

On all 372 test photos and all 10 types, the photo model was right on 337, which is **90.6%** (macro F1 0.885).

- **Why the small CNN failed:** it had only seen one light item on a black background. Real photos have colours, folds, shadows and patterned bed sheets. This is called domain shift.
- **What fixed it:** transfer learning. MobileNetV2 already knew edges, textures and shapes from about 1.3 million photos, so about 3,000 clothing photos were enough.
- **Fine-tuning helped:** teaching only a new final layer gave 83.9% on validation photos. Also adjusting the last part of the network raised it to 91.2%.
- **The model knows when it is unsure:** when it was at least 70% sure, it was right on 96% of the test photos. Below 70% it was right on 50%, so the demo shows a warning.

### What if a photo is not taken well?

`src/bad_photos.py` changes the validation photos and measures the accuracy again:

| Photo | One look | Two looks |
|---|---|---|
| As taken | 91.2% | 90.9% |
| Dark (half the light) | 89.7% | 89.1% |
| Too bright (50% more light) | 89.7% | 88.0% |
| Blurred | 89.4% | 86.8% |
| Item far away | 78.9% | 86.8% |
| Turned by 20 degrees | 87.7% | 87.4% |
| Turned by 90 degrees | 38.4% | 41.1% |

"Two looks" means that the model sees the whole photo and then its centre, and the two answers are averaged. The demo works this way. It costs a little in some rows, but it helps a lot when the item is far away.

### Where it fails

- **Part 1:** Shirt is the weakest class, with an F1 score of 0.81. At 28 × 28 pixels, collars and buttons almost disappear.
- **Part 2:** shirts are missed most often: 18 of 26 were recognised. The others were called long-sleeve top (3), T-shirt (2), dress (2), jacket or coat (1). "Dress" is the least reliable answer: of 21 photos called a dress, 13 were dresses.

| Part 1: CNN on product images | Part 2: photo model on real photos |
|---|---|
| ![Confusion matrix of the CNN](results/confusion_matrix.png) | ![Confusion matrix of the photo model](results/photo_confusion_matrix.png) |

## How it works

**Part 1, comparing the models**

1. **Load the data** (`src/data.py`): 50,000 images for training, 10,000 for validation and 10,000 for testing.
2. **Make features** (`src/features.py`): the classical models use 784 pixels plus 324 HOG values, which describe the directions of the edges.
3. **Define the models** (`src/models.py`): for the classical models, PCA reduces the 1,108 features to 150. The CNN has two blocks of convolution layers and learns its own features.
4. **Train and compare** (`src/train.py`): the scaler and PCA are fitted on training data only, so nothing leaks from the test.

**Part 2, real photos**

5. **Train the photo model** (`src/train_photos.py`): first only a new final layer, then also the last 47 of MobileNetV2's 154 layers, in smaller steps. Random flips, turns, zooms and light changes make the training photos more varied.
6. **Measure it** (`src/measure_photos.py`, `src/bad_photos.py`): the model is tested on photos that it has never seen, and on photos that are dark, blurred, turned or taken from far away.
7. **Classify a photo** (`src/predict.py`): the photo is turned upright, and the whole photo and its centre are resized to 224 × 224 pixels. ONNX Runtime then runs the model on both.
8. **Show the answer** (`app.py`): the page shows the three most likely types and says when the model is not sure. It can also show what the small CNN would say.

## Limits

- It knows only 10 types of clothing. A photo of a dog will still be called one of them.
- It learned from clothes on their own. When a person wears the clothes, it often calls a top a dress.
- Photos must be upright. Turned by 90 degrees, accuracy falls to 41%.
- The real test set has only 372 photos, so the margin of error is about 3 points.
- Some labels in the photo dataset are debatable. For example, one checked shirt with a collar is labelled as a long-sleeve top.
- Each model was trained with one fixed random seed. Repeating with several seeds would make the comparison stronger.

## Run it

**The demo.** You need Python 3.11 to 3.13. The trained models are included.

```
pip install -r requirements.txt
python -m streamlit run app.py
```

**Testing the photo model.** This also works without TensorFlow. The real photos (about 100 MB) are downloaded the first time.

```
pip install scikit-learn matplotlib
python -m src.measure_photos              # accuracy on the test photos, and the confusion matrix
python -m src.bad_photos                  # dark, blurred, turned and far-away photos
```

**Training on Google Colab.** Open `train_on_colab.ipynb` in Colab and follow the steps. This is the easiest way, because Colab already has TensorFlow and a GPU.

**Training on your own computer.** The images are downloaded automatically the first time.

```
pip install -r requirements-train.txt
python -m src.train --quick               # a short check that everything runs
python -m src.train                       # part 1: about 30 minutes on a 2-core CPU
python -m src.train --pca 50              # an experiment with a different number of PCA features
python -m src.train_photos                # part 2: about 20 minutes on a 2-core CPU
python -m pytest                          # run the tests
```

On some Windows computers, Smart App Control blocks TensorFlow because its files are not digitally signed. The demo still works there. Use Colab for the training instead of switching the protection off.

## Next steps

- Add training photos of people wearing the clothes.
- Find the item in the photo first, so that busy backgrounds matter less.
- Train with several random seeds.

## Credits

- Fashion-MNIST, © Zalando SE, MIT License. The images in `tests/fashion_mnist/` come from it.
- [Clothing Dataset (small)](https://github.com/alexeygrigorev/clothing-dataset-small) by Alexey Grigorev and volunteers, CC0. The photos in `sample/` come from its test photos. The model gets 10 of them right; the "hard example" is a shirt that it gets wrong.
- MobileNetV2 with ImageNet weights, from Keras Applications.
