<div align="center">
  <img src="assets/logo.jpg" alt="Image Classification" width="150" height="auto" />
  <h1>Image Classification</h1>
  <p><em>An advanced multi-agent chatbot system designed to assist users with insomnia-related queries</em></p>
</div>

## 📋 Table of Contents

- [🚀 Quick Start](#-quick-start)
- [🏗️ Project Structure](#-project-structure)

## 🚀 Quick Start

### Easily Setup with Docker

1. **Clone the repository**
   ```bash
   git clone https://github.com/tchieu008/ImageClassification-dog-cat.git
   cd ImageClassification-dog-cat
   ```

2. **Start required services with Docker**
   ```bash
   docker-compose up --build
   ```

3. **Open your browser**
   Navigate to [http://localhost:8000](http://localhost:8000) to start use!

### If your PC has Python 3.14 installed

1. **Clone the repository**
   ```bash
   git clone https://github.com/tchieu008/ImageClassification-dog-cat.git
   cd ImageClassification-dog-cat
   ```

2. **Create .venv (Add Python Interpreter)**

3. **Activate the virtual environment**
   ```bash
   .venv\Scripts\activate
   ```
   
4. **Install required libraries**
   ```bash
   pip install -r requirements.txt
   ```
5. **Option 1: Run inference**
   - Move your image into the data_inference folder
   ```bash
   python src/inference.py --image ./data_inference/your_file_name.jpg
   ```


5. **Option 2: Run UI**
   - Start the backend
   ```bash
   uvicorn backend.main:app --reload
   ```
   - Open another terminal and start the frontend
   ```bash
   streamlit run frontend/app.py
   ```


5. **Option 3: Train model**
   ```bash
   python src/train.py
   ```

## 🏗️ Project Structure

```
ImageClassification-dog-cat/
├── 📁 assets/                       # Images and static assets
├── 📁 backend/                      # FastAPI backend application
│   └── main.py
├── 📁 checkpoints/
│   └── ft_resnet18.py               # Weight of the fine-tuning ResNet18
├── 📁 data_inference/               # Where to stay needed predicted images
├── 📁 dataset/
├── 📁 frontend/                     # Streamlit frontend application
│   └── app.py
├── 📁 src/                          # Core AI model
│   ├── dataset.py                   # Transform and loader
│   ├── inference.py                 # Predict for an image
│   ├── model.py                     # Create and Load model
│   ├── plot_results.py              # Draw the plot for results
│   ├── split_dataset.py             # Split the dataset into train-val-test
│   ├── test.py                      # Evaluate the fine-tuning model on test set
│   ├── train.py                     # Train model
│   ├── utils.py                     # Define the function
├── 📁 temp/ 
├── 📄 docker-compose.yml
├── 📄 Dockerfile.backend
├── 📄 Dockerfile.frontend
├── 📄 requirements.txt
└── 📄 README.md                     # This file
```



