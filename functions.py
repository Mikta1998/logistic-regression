import numpy as np


LEARNING_RATE = 0.01



def sigmoid(z):
    return 1 / (1 + np.exp(-z))



def forward_pass(weight, x_values, bias):
    z = weight * x_values + bias
    return sigmoid(z)



def binary_cross_entropy(y_true, y_pred):
    individual_loss = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    bce = np.sum(individual_loss) / len(y_true)

    return bce



def calculate_weight_gradient(x_values, y_true, y_pred):
    gradient_sum = np.sum(-1 * x_values * (y_true - y_pred))
    gradient_mean = gradient_sum / len(y_true)

    return gradient_mean



def calculate_bias_gradient(y_true,y_pred):
    gradient_sum = np.sum((-1*(y_true - y_pred)))
    gradient_mean = gradient_sum / len(y_true)

    return gradient_mean



def update_weight(x_values, y_true, y_pred, weight, learning_rate=LEARNING_RATE):
    weight_gradient = calculate_weight_gradient(x_values, y_true, y_pred)
    weight = weight - learning_rate * weight_gradient

    return weight



def update_bias(y_true, y_pred, bias, learning_rate=LEARNING_RATE):
    bias_gradient = calculate_bias_gradient(y_true, y_pred)
    bias = bias - learning_rate * bias_gradient

    return bias