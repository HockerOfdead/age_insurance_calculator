#Creating my own neural network

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split


df = pd.read_csv("age_insurance.csv")
print(df)
df.age = df.age/130
learning_rate=0.01

#sigmoid (used for logistic regression) y_predicted = 1/(1+np.exp(-y))
#y = w1*age+w2*brought_insurance
#for logistic regression we use log_loss = -np.mean(y_real*np.log(y_predicted)+(1-y_real)*np.log(1-y_predicted))
#every new weigth w1 = w1-learning_rate*derivative(log loss with respect to w1)
#same for new bias as we did with bias b = b-learning_rate*derivative(log loss with respect to b)

y_pred = np.zeros(len(df))
w1=w2=1
b=0
epsilon = 1e-15

def sigmoid(y):
    y_pred = 1/(1+np.exp(-y))
    return y_pred

def log_loss_func(y_real, y_pred):
    yy_pred = np.clip(y_pred, epsilon, 1 - epsilon)  # can't f#ck with log(0) and log(1)
    log_loss = -np.mean(y_real*np.log(y_pred)+(1-y_real)*np.log(1-y_pred))
    return log_loss

def new_y(w1,w2,b,x1,x2):
    y = w1*x1+w2*x2+b
    return y

def anc(w1,w2,b):
    global y_pred
    for i in range(len(df.age)):
        y = new_y(w1,w2,b,df.age[i],df.affordability[i])
        y_pred[i] = sigmoid(y)
    log_loss = log_loss_func(df.have_insurance, y_pred)
    return log_loss

#anc(1,1,0)
#log_loss_func(df.have_insurance, y_pred)

def new_toys(w1,w2,b):
    global y_pred
    w1 = w1-learning_rate*np.mean((y_pred - df.have_insurance) * df.age)
    w2 = w2-learning_rate*np.mean((y_pred - df.have_insurance) * df.affordability)
    b = b-learning_rate*np.mean(y_pred - df.have_insurance)
    log_loss = anc(w1,w2,b)
    return w1,w2,b

for i in range(25000):
    log_loss = anc(w1,w2,b)
    w1,w2,b = new_toys(w1,w2,b)
    if i % 10 == 0:
        print(f"Epoch {i}, Loss = {log_loss:.4f}")
    if log_loss < 1e-6:
        break

print(np.round(y_pred))
print(df.have_insurance)
