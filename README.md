# Medicine Chart Prediction

An AI-powered medicine charting system that helps nurses accurately record physician-prescribed medications and dosages — reducing human error in clinical settings through NLP and machine learning.

---

## Overview

Medical errors remain a leading cause of patient harm worldwide, with over 138 million patients affected annually (WHO). A significant source of these errors occurs during medicine charting — the manual process by which nurses record prescriptions during ward rounds.

This project automates medicine charting using natural language processing and machine learning. Nurses can either **type** or **speak** the physician's instruction (e.g., *"Dolo 650mg BD 10 days"*), and the system extracts the medicine name, dosage pattern, duration, and total quantity required — producing a structured medicine chart automatically.

---

## Features

- **Voice & text input** — accepts spoken or typed prescriptions
- **Fuzzy medicine matching** — uses sentence embeddings to match medicine names even with spelling variations or abbreviations
- **Dosage pattern recognition** — identifies patterns like `BD`, `TID`, `1-1-1`, `morning/evening`, `half`, `twice`, `weekly`, etc. via spaCy rule-based matching
- **Duration extraction** — maps phrases like "10 days", "2 weeks" to numeric values via semantic similarity
- **Total quantity calculation** — computes pills/units needed for the full course
- **Multi-medicine support** — process comma-separated entries in a single input

---

## Project Structure

```
Medicine and dosage prediction/
├── data/
│   ├── med.csv              # Medicine name database (~58,000 entries)
│   └── days.csv             # Duration phrase → numeric value mappings (~494 entries)
├── models/
│   ├── Vectormodel.sav      # Sentence transformer model (SentenceTransformers)
│   ├── decision_model.sav   # Decision tree classifier for dosage quantity prediction
│   ├── med_embeddings1.pkl  # Precomputed embeddings for all medicine names
│   └── day_embeddings.pkl   # Precomputed embeddings for duration phrases
├── docs/
│   └── report.pdf
└── src/
    ├── final_project.ipynb      # Main pipeline (text + voice input)
    ├── Live_project.ipynb       # Text-input version
    ├── audio_output.ipynb       # Standalone voice recognition prototype
    ├── dosagecount_predict.ipynb # Dosage quantity prediction model training
    └── tensor_coversion.ipynb   # Precomputes and saves sentence embeddings
```

---

## How It Works

### 1. Medicine Name Extraction
Each input sentence is encoded into a vector using a pre-trained **SentenceTransformer** model. Cosine similarity is computed against precomputed embeddings of ~58,000 medicine names in `med.csv`. The closest match is returned as the identified medicine.

### 2. Dosage Pattern Recognition
A **spaCy rule-based Matcher** checks the input for known dosage patterns:
- Numeric patterns: `1-1-1`, `0-1-0`, `2-2-2`, `1/2-1-1`, etc.
- Abbreviations: `BD` (twice daily), `TID` (three times daily), `stat`, `SOS`
- English words: `morning`, `afternoon`, `evening`, `night`, `twice`, `thrice`, `weekly`, `half`
- Frequency phrases: `per day`, `per week`, `per two week`

The presence/absence of each pattern is encoded as a binary feature vector, which is fed into a **Decision Tree classifier** to predict the dosage quantity per administration.

### 3. Duration Extraction
After removing the medicine name tokens from the input, the remaining text is encoded and compared against embeddings of duration phrases (e.g., "5 days", "1 week") to find the closest match and retrieve its numeric value.

### 4. Total Quantity
```
Total Quantity = Dose Quantity × Duration (days)
```
Result is rounded up using `math.ceil`.

### 5. Output
Results are presented as a pandas DataFrame:

| Medicine | Dosage | DoseQty | Days | TotalQty |
|---|---|---|---|---|
| DOLO 650MG | bd | 2 | 10 | 20 |

---

## Installation

### Prerequisites

- Python 3.10+
- Anaconda (recommended)

### Setup

```bash
git clone https://github.com/Krishnanjana3/Medicine_and_Dosage_Prediction.git
cd "Medicine_and_dosage_prediction"

pip install spacy sentence-transformers nltk scikit-learn pandas numpy pyttsx3 SpeechRecognition
python -m spacy download en_core_web_sm
```

For voice input, also install:
```bash
# Linux
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio

# macOS
brew install portaudio
pip install pyaudio
```

### Prepare Embeddings

If `models/med_embeddings1.pkl` and `models/day_embeddings.pkl` are not present, generate them:

```bash
jupyter notebook src/tensor_coversion.ipynb
```

Update the file paths in the notebook to match your local directory before running.

---

## Usage

### Text Input

Run `src/Live_project.ipynb` and enter prescriptions at the prompt:

```
enter medicine and dosage separated with comma: dolo 650mg bd 5 days, augmentin 625mg tid 7 days
```

### Voice + Text Input

Run `src/final_project.ipynb`:

```
enter 0 for text, 1 for voice and 2 to exit: 1
[speak your prescription]
```

### Example Inputs

```
dolo 650 bd 2 days
augmentin 625mg 1-1-1 5 days
paracetamol 500mg morning evening 7 days
metformin 500mg twice daily 30 days
```

---

## Data (Due to privancy concerns data cannot be shared)

| File | Description | Size |
|---|---|---|
| `data/med.csv` | Medicine names (column: `MedicineName`) | ~58,000 rows |
| `data/days.csv` | Duration phrases with numeric values (columns: `name`, `value`) | ~494 rows |

---

## Model Details

| Component | Approach |
|---|---|
| Medicine matching | Cosine similarity over SentenceTransformer embeddings |
| Dosage classification | Decision Tree Classifier (scikit-learn) |
| Duration extraction | Cosine similarity over SentenceTransformer embeddings |
| NLP patterns | spaCy rule-based Matcher |
| Voice recognition | Google Speech Recognition via `speech_recognition` |
| Text-to-speech | `pyttsx3` |

---

## Known Limitations

- Medicine matching accuracy depends on how closely the spoken/typed name resembles entries in `med.csv`
- Voice recognition requires an internet connection (Google Speech API)
- Dosage classifier may not handle novel patterns not seen during training
- File paths in notebooks are currently hardcoded for a Windows environment — update them to match your system

---

## Future Work

- Web or desktop UI for clinical deployment
- Offline voice recognition (e.g., Whisper)
- Support for Malayalam and other regional language inputs
- Export medicine chart to PDF or Excel
- Integration with hospital information systems (HIS)

---

## License

This project was developed as an academic final project. Contact for usage permissions.