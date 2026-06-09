from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt 
import numpy as np 

# constants 
random_state = 42 

# make dataset 
dataset_x = np.linspace(-2*np.pi, 2*np.pi, 1000)
dataset_y = np.sin(dataset_x)
#plt.plot(dataset_x, dataset_y, color="blue")
#plt.title("Original dataset")
plt.show() 

# split 
X_train, X_test, y_train, y_test = train_test_split(dataset_x, dataset_y, random_state=random_state)
X_train = X_train.reshape((-1, 1))
X_test = X_test.reshape((-1, 1))

# train 
model = MLPRegressor(hidden_layer_sizes=(50, 50, 50, ), max_iter=2000)
model.fit(X_train, y_train) 
predictions = [model.predict([i]) for i in X_train]
score = model.score(X_train, y_train)
print(f"Train set score: {score}")
plt.scatter(X_train, y_train, color="green", s=10)
plt.scatter(X_train, predictions, color="blue", linestyle="dashed", s=10)
plt.title("Training set performance")
plt.show()

# test
predictions = [model.predict([i]) for i in X_test]
plt.scatter(X_test, y_test, color="green", s=10)
plt.scatter(X_test, predictions, color="blue", linestyle="dashed", s=10)
score = model.score(X_test, y_test)
print(f"Test set score: {score}")
plt.title("Test set performance")
plt.show()