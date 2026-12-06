# 😟 Stress Detection from Facial Expressions

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

Detecting **stress and anxiety from facial expressions** to support psychologists in spotting early signs. Stress is subtler than basic emotions like happiness or anger, so this project grew over **two university courses**:
- **Machine Learning:** a CNN on still images.
- **Computer Vision:** video-based deep learning on 2 datasets with 4 model approaches, plus a **real-time webcam demo**.

| | Stage 1 (ML course) | Stage 3 (CV course, final) |
|---|---|---|
| Data | FER-2013 face images | RAVDESS face videos |
| Model | CNN from scratch | VGG16 transfer learning, 10 frames per video |
| Accuracy | 78.9% | **95.5%** |

## The project journey

### Stage 1: ML course, CNN on FER-2013 images
- **Data:** FER-2013's 7 emotions regrouped into **Stress** (angry, disgust, fear) and **No stress** (happy, neutral). 16.5k train, 4.1k validation and 5.1k test images, 48×48 grayscale.
- **Model:** a CNN trained from scratch with data augmentation for 20 epochs.
- **Result:** **accuracy 78.9%, precision 0.774, F1 0.728, ROC-AUC 0.878.**

<p align="center">
  <img src="images/fer_confusion_matrix.png" width="38%"/>
  <img src="images/fer_roc_curve.png" width="42%"/>
</p>

**Error analysis:** many missed stress cases are faces with subtle or mixed expressions, and low resolution plus head pose make them harder.

<p align="center"><img src="images/fer_false_negatives.png" width="70%"/></p>

**Lessons that led to Stage 2:**
- Single 48×48 images miss how stress develops over time.
- A trial with video showed noisy labels between frames.
- So the next step used **video datasets** and **pretrained backbones**.

### Stage 2: CV course, experiments on two video datasets
| Experiment | Dataset | Approach | Outcome |
|---|---|---|---|
| ResNet18 + LSTM (PyTorch) | **DAiSEE** (Frustration used for stress) | Haar-cascade face crops, 10 frames, frozen ResNet18 features, LSTM | Weaker and less stable; not selected |
| VGG16 in MATLAB | **DAiSEE** | Face detection, 1 frame every 15, transfer learning | Exploratory (300-video subset); code not included |
| **MobileNetV2 + GRU** | **RAVDESS** | TimeDistributed MobileNetV2 with a GRU over the frame sequence | **93.5% test accuracy** |

<p align="center">
  <img src="images/mobilenet_confusion_matrix.png" width="40%"/>
  <img src="images/mobilenet_training_history.png" width="56%"/>
</p>

MobileNetV2 + GRU worked well, but it was heavier to train and more complex to deploy, so the team tested a simpler frame-based model next.

### Stage 3: CV course final, VGG16 on RAVDESS frames
- **Labels:** RAVDESS emotions mapped to **Stressed** (sad, angry, fearful) and **Not stressed** (calm, happy). Neutral, disgust and surprise are excluded.
- **Data:** 1,536 train and 384 test videos (stratified). Up to 10 frames per video, resized to 224×224 and normalized.
- **Model:** ImageNet **VGG16 (frozen)** with Flatten, Dense(128), Dropout(0.5) and a sigmoid output. Adam optimizer, early stopping.
- **Result:** **95.52% accuracy.** The team report also gives precision 0.966, recall 0.958 and AUC 0.98.
- It matches or beats MobileNetV2 + GRU while being **simpler and faster** to train and run.

### Real-time demo
- `realtime/vgg16_realtime_webcam.py` loads the trained VGG16 weights and classifies webcam frames as **Stress / No stress**.
- `realtime/colab_webcam_demo.ipynb` does the same in Google Colab, one captured photo at a time.

## Repository structure
```
notebooks/
  1_ml_fer2013_cnn.ipynb              Stage 1: CNN on FER-2013 (with outputs)
  2_cv_daisee_resnet18_lstm.ipynb     Stage 2: ResNet18 + LSTM on DAiSEE (code only)
  3_cv_ravdess_mobilenetv2_gru.ipynb  Stage 2: MobileNetV2 + GRU on RAVDESS (with outputs)
  4_cv_ravdess_vgg16_final.ipynb      Stage 3: final VGG16 model (with outputs)
realtime/
  vgg16_realtime_webcam.py            Live webcam prediction
  colab_webcam_demo.ipynb             Webcam demo in Colab
images/                               Charts used in this README
```

## Limitations (honest notes)
- **No real stress dataset:** we could not find a public dataset of faces (or body language) labelled for actual stress. So every model is trained on **emotion datasets with proxy labels**: emotions like anger, fear and sadness are relabelled as "stress" during preprocessing (and DAiSEE's Frustration label in Stage 2). The models therefore detect stress-related *expressions*, not clinically measured stress. A dataset with real stress labels (for example, from physiological signals or self-reports) is the main next step.
- **Possible identity leakage:** RAVDESS has 24 actors, and the split was random **by video**, not by actor. The same people appear in both train and test, so results on new faces will likely be lower. An actor-wise split is the right next test.
- **Test set used for early stopping:** in the final notebook the test set was also passed as validation data, so it influenced which epoch was kept. A separate validation split would give a cleaner estimate.
- **Frame-level accuracy:** each of the 10 frames is classified on its own. Video-level voting would be a better match for real use.
- **Acted emotions:** RAVDESS uses actors, so real stress is subtler than these performances.

## Datasets
- [FER-2013 (Kaggle)](https://www.kaggle.com/datasets/msambare/fer2013)
- [RAVDESS (Kaggle)](https://www.kaggle.com/datasets/orvile/ravdess-dataset)
- [DAiSEE](https://people.iith.ac.in/vineethnb/resources/daisee/index.html)

The datasets and trained weights (`stress10frames.weights.h5`, about 97 MB) are not included in this repo.

## Team
Umm Al-Qura University, Machine Learning and Computer Vision course projects: **Manar Turki Ahmed**, Retaj Alhazmi, Ghala Shahir, Ghadeer Sami and Rawan Mohammed.

## How to run
```bash
pip install -r requirements.txt
```
The notebooks were run on Kaggle and Colab with a GPU. Add the matching dataset to a Kaggle notebook, or update the data paths at the top of each notebook. For the real-time demo, place the trained weights next to the script and run:
```bash
python realtime/vgg16_realtime_webcam.py
```
