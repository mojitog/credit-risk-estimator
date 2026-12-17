# HELOC Risk Estimator

This project compares three machine learning models for classifying home equity line of credit (HELOC) applications as **Good** or **Bad** risk. You can try the selected random forest model in a browser or query it through a Flask API.

## Quick start

You'll need Python 3 and pip. The repository includes the [dataset](data/heloc_dataset.csv) and [trained model](model/model.pkl), so you can run the app without training it first.

### 1. Install dependencies

From the repository root, run the following command, preferably in a virtual environment.

```bash
python -m pip install -r reqirements.txt
```

### 2. Launch the Gradio interface

```bash
python app_gradio.py
```

Open the URL printed in your terminal, usually [http://localhost:7860](http://localhost:7860). Enter the application details and submit the form to see the prediction.

### 3. Run the Flask API (optional)

To use the API alongside Gradio, open a second terminal in the same environment.

```bash
python app_flask.py
```

Send a JSON array of 23 numeric feature values to `POST http://localhost:5000/predict`. Use the column order in the dataset, excluding `RiskPerformance`.

| Response field | Meaning |
| --- | --- |
| `predictions` | Predicted risk label, either `Good` or `Bad` |
| `probabilities` | Estimated probability of the `Good` class |

## Training and evaluation

Run the training script to compare models using **accuracy** and **ROC AUC**.

```bash
python HELOC.py
```

| Model | Role in the project |
| --- | --- |
| Decision tree | Baseline for classification and adversarial testing |
| Random forest | Selected model for the Gradio interface and Flask API |
| Feedforward neural network | Deep learning model for comparison |

### Adversarial robustness

The optional experiment in [HELOC.py](HELOC.py) compares decision tree performance on the original test data and on inputs modified by the Adversarial Robustness Toolbox's `DecisionTreeAttack`.

To include this experiment, uncomment `trees_under_adversial_attack(dataset)` in the training script before running it.

## Deployment

The [hosted demo](https://huggingface.co/spaces/MojitoKap/Risk_Estimator) runs on Hugging Face Spaces. The project also explored packaging the Flask API and Gradio interface together with Docker.

## Model benchmarks

The **random forest** led on all five metrics, with **72.47% accuracy** and a **ROC AUC of 0.7934**.

| Model | Accuracy | Precision | Recall | F1 score | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Random forest** | **72.47%** | **73.93%** | **65.50%** | **69.46%** | **0.7934** |
| Feedforward neural network | 66.63% | 65.22% | 64.70% | 64.96% | 0.7058 |
| Decision tree | 62.52% | 61.79% | 56.60% | 59.08% | 0.6232 |

All three models used the same stratified 80/20 split from [HELOC.py](HELOC.py), with 8,367 training cases and 2,092 test cases (seed 23). The random forest used 200 trees. The neural network trained for 100 epochs on CPU with the PyTorch seed set to 23 for this benchmark.

Precision, recall, and F1 treat `Good` as the positive class. ROC AUC uses each model's estimated probability of `Good`. Results reflect a single test split.
