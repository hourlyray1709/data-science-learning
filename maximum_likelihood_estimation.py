import numpy as np 
import scipy.stats as stats 
import matplotlib.pyplot as plt 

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
    

two_classes_example()