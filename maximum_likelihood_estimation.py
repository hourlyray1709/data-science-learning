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

one_dimensional_data()