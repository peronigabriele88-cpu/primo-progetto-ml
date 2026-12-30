# Machine Learning Projects

Learning projects where I apply the concepts from the DeepLearning.AI Machine Learning Specialization, writing the code myself in Python.

## Notebooks

- **prezzo_casa_regressione_lineare.ipynb** — Predicts a house price from its surface area with linear regression (scikit-learn), with a scatter plot and the model's regression line.
- **superamento_esame_regressione_logistica.ipynb** — Predicts whether a student passes an exam from study hours with logistic regression (scikit-learn), including prediction probabilities.
- **discesa_gradiente_da_zero.ipynb** — Implements the cost function and gradient descent from scratch on the house-price data, finding the same line as scikit-learn.
- **sigmoide_da_zero.ipynb** — Implements the sigmoid function, the logistic cost function and gradient descent from scratch on the exam data, finding the decision boundary.
- **feature_scaling** — Shows why feature scaling matters: gradient descent struggles without it and converges with hand-written z-score normalization, compared with scikit-learn's StandardScaler.
- **polynomial_regression.ipynb** — Shows why a straight line fails when prices grow as a curve: adding the x² feature lets gradient descent fit a parabola with near-zero cost, compared with scikit-learn's PolynomialFeatures.
- **regressione_piu_caratteristiche.ipynb** — Predicts house price from surface, rooms and age: surface alone leaves a cost around 22, all three features with hand-written z-score scaling bring it to near zero, compared with scikit-learn.
- **regolarizzazione.ipynb** — Regularization from scratch: regularized cost and gradient functions for linear and logistic regression written with explicit loops, verified against the lab examples, then gradient descent training showing how lambda shrinks the weights.
- **reti_neurali.ipynb** — Neurons and layers in TensorFlow (DeepLearning.AI Course 2, Lab 1): a linear neuron as linear regression and a sigmoid neuron as logistic regression, weights set by hand and compared against the formulas.
- **coffee_roasting_tensorflow.ipynb** — Coffee roasting neural network in TensorFlow (DeepLearning.AI Course 2, Lab 2): a hidden layer of 3 sigmoid neurons and a sigmoid output learn the good-roast region from 200 examples, reaching 100% training accuracy, with a plot of the learned decision region.
## Tools
Python, NumPy, Matplotlib, scikit-learn, TensorFlow, Google Colab.
