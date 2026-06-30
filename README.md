# RadioML Modulation Classifier

Streamlit app that classifies IQ radio signals into **24 RadioML 2018 modulation schemes** using a pre-trained CNN.

**Live demo (GitHub Pages):** https://vihaannarkhede29.github.io/radioml-modulation-classifier/

## Features

- Upload `.npy` IQ samples with shape `(1024, 2)`
- One-click demo with bundled synthetic QPSK signal
- IQ waveform and constellation visualization
- Prediction confidence and full probability distribution

## Run locally

```bash
git clone https://github.com/vihaannarkhede29/radioml-modulation-classifier.git
cd radioml-modulation-classifier
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

## Project structure

```
├── app.py                 # Streamlit inference app
├── demo_sample.npy        # Bundled demo IQ signal
├── rf_model_36pct.keras   # Trained model weights
├── requirements.txt
└── docs/                  # GitHub Pages static demo site
```

## Modulation classes

32PSK, 16APSK, 32QAM, FM, GMSK, 32APSK, OQPSK, 8ASK, BPSK, 8PSK, AM-SSB-SC, 4ASK, 16PSK, 64APSK, 128QAM, 128APSK, AM-DSB-SC, AM-SSB-WC, 64QAM, QPSK, 256QAM, AM-DSB-WC, OOK, 16QAM
