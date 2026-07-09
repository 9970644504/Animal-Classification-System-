# 🐾 Animal Classification System

An AI-powered web application that classifies animals from images using a Convolutional Neural Network (CNN) and Streamlit.

---

##  Features

* Upload an image and get instant animal prediction
* Displays top 3 predictions with confidence scores
* Clean and interactive web interface
* Built using Deep Learning (TensorFlow/Keras)

---

##  Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* PIL (Pillow)
* Streamlit

---

##  Project Structure

```
Animal Classification System/
│
├── app.py                  # Streamlit web app
├── train_model.py          # Model training script
├── animal_classifier.h5    # Trained model file
├── dataset/
│   ├── train/
│   │   ├── Cat/
│   │   ├── Dog/
│   │   └── ...
│   └── test/
│       ├── Cat/
│       ├── Dog/
│       └── ...
```

---
##  Full Project Download

The complete project (including dataset and model) is available here:



Steps to run:
1. Download and extract the zip file
2. Open project folder
3. Run:
   python -m streamlit run app.py

##  Installation

1. Clone or download the project
2. Open terminal in project folder
3. Download the dataset from Drive and paste it into your poject folder : https://drive.google.com/drive/folders/1JeFk5F05Y63AhBWO-DZcBFqBQtVQigLn

Install dependencies:

```
pip install tensorflow streamlit numpy pillow
```

---

##  Train the Model (If .h5 file not available)

Run:

```
python train_model.py
```

This will generate:

```
animal_classifier.h5
```

---

## ▶ Run the Web App

Start the Streamlit app:

```
python -m streamlit run app.py
```

Then open in browser:

```
http://localhost:8501
```

---

##  How to Use

1. Upload an image (jpg/png)
2. Wait for prediction
3. View:

   * Predicted animal
   * Confidence score
   * Top 3 results

---

##  Model Details

* Input size: 150x150
* Architecture: CNN (3 Conv layers + Dense)
* Activation: ReLU & Softmax
* Optimizer: Adam
* Loss: Categorical Crossentropy

---

##  Notes

* Ensure dataset is properly split into `train` and `test`
* Folder names represent class labels
* Image size should match training size (150x150)

---

##  Future Improvements

* Use Transfer Learning (MobileNet/ResNet)
* Deploy online (Streamlit Cloud)
* Improve UI/UX
* Add more animal classes

---

##  Author

* Chirag_Patil/9970644504

---

##  License

This project is for educational purposes.
