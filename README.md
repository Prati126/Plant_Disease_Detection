🌿 Plant Disease Detection Using Deep Learning

An AI-Powered Plant Leaf Disease Classification System Using MobileNetV2, TensorFlow and Streamlit

---

📌 Project Overview

Plant Disease Detection is a deep learning-based image classification project designed to identify plant diseases from leaf images automatically.

Agriculture plays a vital role in food production, and plant diseases can significantly affect crop quality and agricultural productivity. Early identification of plant diseases can help farmers and agricultural professionals take appropriate preventive measures.

This project uses a pre-trained MobileNetV2 Convolutional Neural Network (CNN) with transfer learning to classify plant leaf images into 15 different disease categories.

An interactive web application is developed using Streamlit, allowing users to upload leaf images and receive predicted disease classifications along with confidence scores and visual explanations through Grad-CAM.

The main goal is to demonstrate how Artificial Intelligence and Deep Learning can be applied to agricultural problems through an accessible and user-friendly application.

---

🎯 Project Objectives

- Develop an automated plant disease classification system using deep learning.
- Identify diseases from plant leaf images.
- Classify images into 15 different plant disease categories.
- Apply transfer learning using the MobileNetV2 architecture.
- Evaluate model performance using standard machine learning metrics.
- Provide prediction confidence and Top-3 prediction results.
- Implement Grad-CAM to visualize important regions influencing model predictions.
- Build an interactive web interface using Streamlit.

---

📂 Dataset Description

The project uses the PlantVillage Dataset, a publicly available dataset containing images of healthy and diseased plant leaves.

Dataset Information:

Description| Details
Dataset Name| PlantVillage
Total Images| 20,638
Number of Classes| 15
Image Type| RGB Leaf Images
Data Format| JPG / JPEG
Source| Kaggle

Dataset Link:
https://www.kaggle.com/datasets/emmarex/plantdisease

The dataset contains images from different plant categories, including Pepper, Potato and Tomato, covering both healthy leaves and several disease conditions.

---

🦠 Disease Classes

The model is trained to classify images into the following 15 categories:

1. Pepper Bell Bacterial Spot
2. Pepper Bell Healthy
3. Potato Early Blight
4. Potato Late Blight
5. Potato Healthy
6. Tomato Bacterial Spot
7. Tomato Early Blight
8. Tomato Late Blight
9. Tomato Leaf Mold
10. Tomato Septoria Leaf Spot
11. Tomato Spider Mites
12. Tomato Target Spot
13. Tomato Yellow Leaf Curl Virus
14. Tomato Mosaic Virus
15. Tomato Healthy

---

🧠 Model Architecture

MobileNetV2

MobileNetV2 is a lightweight convolutional neural network architecture designed for efficient image classification and computer vision applications.

This project uses MobileNetV2 with transfer learning to extract meaningful visual features from plant leaf images and perform disease classification.

Model Configuration:

Parameter| Value
Model Architecture| MobileNetV2
Framework| TensorFlow / Keras
Input Image Size| 160 × 160
Color Channels| RGB
Training Epochs| 5
Number of Classes| 15
Validation Accuracy| 88.61%

The trained model is saved in Keras format for reuse in the Streamlit application.

---

⚙️ Technologies and Tools

Programming Language

- Python

Deep Learning and Machine Learning

- TensorFlow
- Keras
- MobileNetV2
- Scikit-learn

Data Processing and Visualization

- NumPy
- Pandas
- Matplotlib
- Seaborn

Web Application

- Streamlit

Image Processing

- Pillow
- OpenCV (where used)

Development Environment

- Visual Studio Code
- Jupyter Notebook
- Python Virtual Environment

---

✨ Key Features

1. Image Upload

Users can upload plant leaf images through the Streamlit web interface.

2. Disease Prediction

The trained MobileNetV2 model processes the uploaded image and predicts the most likely plant disease category.

3. Confidence Score

The application displays the model's prediction confidence to help users understand the prediction output.

4. Top-3 Predictions

The application displays the three most likely disease categories with their respective prediction scores.

5. Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to highlight important image regions that influence the model's prediction.

6. Model Evaluation

The project includes evaluation tools to analyze model performance through:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

7. Misclassified Image Analysis

Incorrectly classified validation images are saved separately to support error analysis and future model improvements.

---

📊 Model Performance and Evaluation

The trained model was evaluated using a validation dataset containing 4,128 images across 15 classes.

Overall Performance

Evaluation Metric| Result
Validation Accuracy| 88.61%
Weighted Precision| 89.78%
Weighted Recall| 88.61%
Weighted F1-Score| 88.70%
Macro Precision| 90.11%
Macro Recall| 86.53%
Macro F1-Score| 87.66%

Evaluation Outputs

The evaluation script generates:

- "classification_report.txt" – Detailed classification metrics for each class.
- "confusion_matrix.png" – Visual representation of actual versus predicted classes.
- "misclassified_images/" – Collection of incorrectly classified validation images.

These results help identify the strengths and limitations of the trained model.

---

🖥️ Application Workflow

1. Launch the Streamlit application.
2. Upload a plant leaf image.
3. The image is resized and preprocessed.
4. The trained MobileNetV2 model performs prediction.
5. The application displays the predicted disease and confidence score.
6. Top-3 prediction results are displayed.
7. Grad-CAM visualization highlights important image regions.

---

📁 Project Structure

Plant_Disease_Detection/
│
├── app.py
├── train.py
├── evaluate.py
├── gradcam.py
├── requirements.txt
├── README.md
│
├── src/
│   └── Source code files
│
├── data/
│   └── PlantVillage/
│
├── models/
│   ├── plant_disease_model.keras
│   └── class_names.json
│
├── outputs/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── misclassified_images/
│
└── Notebooks/
    └── Training and analysis notebooks

---

🚀 Installation and Setup

Follow these steps to run the project locally.

Step 1: Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_LINK

Step 2: Navigate to the Project Directory

cd Plant_Disease_Detection

Step 3: Create a Virtual Environment

python -m venv venv

Step 4: Activate the Virtual Environment

For Windows:

venv\Scripts\activate

Step 5: Install Required Dependencies

pip install -r requirements.txt

Step 6: Run the Streamlit Application

streamlit run app.py

After execution, the application will open in the default web browser.

---

🔍 Model Training

To train the model again, ensure that the PlantVillage dataset is available in the expected project directory.

Run:

python train.py

The training script processes the dataset, trains the MobileNetV2-based model and saves the trained model for future predictions.

---

📈 Model Evaluation

To evaluate the trained model, run:

python evaluate.py

The evaluation script generates classification metrics, a confusion matrix and a collection of misclassified validation images inside the "outputs" directory.

---

🔬 Explainable AI with Grad-CAM

Grad-CAM is implemented to provide visual explanations for model predictions.

Instead of displaying only a predicted disease label, Grad-CAM produces a heatmap highlighting image regions that contribute to the model's prediction.

This provides a more interpretable view of the classification process.

---

🔮 Future Improvements

Possible future enhancements include:

- Increasing the size and diversity of the training dataset.
- Experimenting with additional CNN architectures such as EfficientNet and ResNet.
- Improving classification performance through hyperparameter tuning.
- Adding support for more plant species and disease categories.
- Developing a mobile-friendly application.
- Deploying the application on a cloud platform.
- Integrating additional agricultural information and disease prevention guidance.

---

⚠️ Limitations and Disclaimer

- Model predictions depend on image quality and dataset characteristics.
- Performance may vary for images captured in different lighting conditions and backgrounds.
- The system currently supports only the 15 trained classification categories.
- Predictions are intended for educational and research purposes and should not replace professional agricultural diagnosis.

---

👨‍💻 Author

Pratik Singha Roy

Computer Science and Engineering

Project Domain: Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision | Agriculture Technology

---

⭐ Acknowledgements

- PlantVillage Dataset contributors.
- TensorFlow and Keras development teams.
- Streamlit community.
- Open-source machine learning community.

---

Developed as a Deep Learning-based Plant Disease Detection Project.