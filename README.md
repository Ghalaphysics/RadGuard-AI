# RadGuard AI

### Scientific Computing, Radiation Physics & Machine Learning

## Live Application

[Launch RadGuard AI](https://radguard-ai.streamlit.app)

## Project Overview

RadGuard AI is an interactive educational scientific computing platform that integrates radiation physics, mathematical modeling, statistical analysis, gamma-ray spectroscopy, and machine learning using Python.

The project demonstrates how computational methods can be applied to physical phenomena and simulated radiation data.

## Project Modules

### 1. Radioactive Decay Simulator

- Exponential radioactive decay modeling.
- Half-life and decay constant.
- Remaining radioactive activity calculation.
- Interactive decay curves.

$$A(t)=A_0(1/2)^{t/T_{1/2}}$$

$$\lambda=\frac{\ln(2)}{T_{1/2}}$$

### 2. Radiation Statistics

- Poisson distribution simulation.
- Mean, variance, and standard deviation.
- Statistical analysis of simulated radiation counts.
- Interactive frequency distributions.

$$P(k)=\frac{\lambda^k e^{-\lambda}}{k!}$$

### 3. Gamma-Ray Spectroscopy

- Gaussian energy spectrum simulation.
- Adjustable peak energy and standard deviation.
- Full Width at Half Maximum (FWHM).
- Energy resolution calculation.

$$FWHM=2\sqrt{2\ln(2)}\sigma$$

$$R=\frac{FWHM}{E_0}\times100\%$$

### 4. Machine Learning

- Random Forest classification.
- 3,000 synthetic radiation count samples.
- 80% training and 20% testing split.
- Low, Medium, and High count classification.
- Model accuracy evaluation.
- Confusion matrix.
- Interactive prediction probabilities.

## Technology Stack

- Python
- NumPy
- Plotly
- Scikit-learn
- Streamlit
- Google Colab
- GitHub

## Validation Tests

| Module | Test | Result |
|---|---|---|
| Radioactive Decay | 1000 Bq, half-life 8 days, elapsed time 16 days | 250 Bq |
| Radiation Statistics | Expected counts = 25 | Mean = 25.01 |
| Spectroscopy | Energy = 662 keV, sigma = 79 keV | FWHM = 186.03 keV |
| Machine Learning | 20 counts | Low |
| Machine Learning | 50 counts | Medium |
| Machine Learning | 100 counts | High |

## Scientific References

1. Glenn F. Knoll, Radiation Detection and Measurement, 4th Edition, Wiley, 2010.
2. Scikit-learn Documentation: https://scikit-learn.org/
3. NumPy Documentation: https://numpy.org/doc/
4. Streamlit Documentation: https://docs.streamlit.io/

## Future Development

- Integration of experimental radiation datasets.
- Advanced gamma-ray spectrum analysis.
- Comparison of machine learning algorithms.
- Validation against experimental measurements.

## Disclaimer

This project is intended for educational and scientific demonstration purposes. It uses synthetic data and simplified physical models. It is not a validated radiation monitoring, medical, or radiation safety assessment system.

## Developer

**Ghala | Physics Graduate**

Interests: Radiation Physics, Scientific Computing, Data Analysis, and Artificial Intelligence.
