import numpy as np 
import scipy.stats as stats 
import matplotlib.pyplot as plt 
from mpl_toolkits.mplot3d import Axes3D

def find_mean(a):
    _sum = 0 
    n = len(a)
    for i in a:
        _sum += i 
    return _sum / n 

def find_variance(a): 
    n = len(a)
    mean = find_mean(a)
    _sum = 0 
    for i in a: 
        _diff = i - mean 
        _diff_sq = _diff ** 2 
        _sum += _diff_sq 
    return _sum / n

def find_sample_variance(a): 
    n = len(a)
    mean = find_mean(a)
    _sum = 0 
    for i in a: 
        _diff = i - mean 
        _diff_sq = _diff ** 2 
        _sum += _diff_sq 
    return _sum / (n-1)            # Bessel's correction 


def one_dimensional_data():
    data = np.random.normal(loc=5, scale=2, size=1000)
    plt.hist(data, density=True, bins=30)
    mean = find_mean(data)
    var = find_variance(data)
    std = np.sqrt(var)
    x = np.linspace(mean - 4*std, mean + 4*std, 1000)
    y = stats.norm.pdf(x, mean, std)
    plt.plot(x, y)
    plt.show()

def estimate_normal(data): 
    mean = find_mean(data)
    var = find_variance(data)
    std = np.sqrt(var)
    x = np.linspace(mean-4*std, mean+4*std, 1000)
    y = stats.norm.pdf(x, mean, std)
    plt.plot(x,y)

def two_classes_example():
    mean_1 = 5 
    std_1 = 2
    mean_2 = 10
    std_2 = 3

    data_class1 = np.random.normal(loc=mean_1, scale=std_1, size=1000)
    data_class2 = np.random.normal(loc=mean_2, scale=std_2, size=1000)
    
    plt.hist(data_class1, density=True, bins=30, color="blue", alpha=0.4)
    plt.hist(data_class2, density=True, bins=30, color="orange", alpha=0.4)
    
    estimate_normal(data_class1)
    estimate_normal(data_class2)

    new_data_1 = np.random.normal(loc=mean_1,scale=std_1, size=1)   # generate new data to predict 

    p1 = stats.norm.pdf(new_data_1, mean_1, std_1)
    p2 = stats.norm.pdf(new_data_1, mean_2, std_2)

    print(f"Probability of {new_data_1} belonging to class 1: {p1}")
    print(f"Probability of {new_data_1} belonging to class 2: {p2}")

    plt.show()

def estimate_normal2d(data): 
    mean = np.mean(data, axis=0)      # get mean along rows - mean of all 2d feature entries 
    var = np.var(data, axis=0)        # get variance along rows 
    std = np.sqrt(var)

    return mean, std

def two_dimensional_features(): 
    fig = plt.figure() 
    ax = fig.add_subplot(projection='3d')
    mean_1 = [5, 100]                # independent features 
    std_1 = [4, 10]

    data_class1 = np.column_stack((
        np.random.normal(loc=mean_1[0], scale=std_1[0], size=100),                # x and y modelled as normal distribution 
        np.random.normal(loc=mean_1[1], scale=std_1[1], size=100)
    ))

    x = data_class1[:, 0]
    y = data_class1[:, 1]
    smooth_x = np.linspace(min(x)-1, max(x)+1, 100)
    smooth_y = np.linspace(min(y)-1, max(y)+1, 100)
    X, Y = np.meshgrid(smooth_x,smooth_y, indexing='ij')
    mean, std = estimate_normal2d(data_class1)
    Z1 = stats.norm.pdf(X, mean[0], std[0]) 
    Z2 = stats.norm.pdf(Y, mean[1], std[1])
    Z3 = Z1 * Z2
    surf = ax.plot_surface(X,Y,Z3, cmap="viridis")
    plt.show()

def multi_class_two_dimensional_features(): 
    fig = plt.figure() 
    ax = fig.add_subplot(projection='3d')
    

    
two_dimensional_features()