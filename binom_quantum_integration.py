from os import curdir
from re import I

import numpy as np 
import matplotlib.pyplot as plt
from quantum_integration import grover_circuit


#=================================================================
#BINOMIAL EMULATOR
#=================================================================

#This file simulates the quantum computational algorithm without simulating a quantum circut, done by sampling h from a binomial distribution 

num_qubits = 5

def left_riemann(y, x):
    dt = x[1] - x[0]
    return np.sum(y, axis=-1) * dt



def construct_L(h, theta, m, N):
    """
    Construct the likelihood function 
    """
    return (np.sin((2 * m + 1) * theta)) ** (2 * h) * (np.cos((2 * m + 1) * theta)) ** (2 * (N - h))

def MLAE(f_array, trial_count, N_shots, sequence="LIS"):
    """
    Generate maximum likelihood amplitude estimated integral of f_array. Note that the value of the integral is classically computed (implicitly) using np.mean(). The subsequent code generates synthetic data to emulate the random shot outcomes of the noiseless case of the quantum algorithm, which follows a binomial distribution.  

    sequence = "LIS" -> Linear Incremental Sequence, m_k = k , "EIS" -> Exponential Incremental Sequence, m_k = 2 ** k
    """
    
    a_true = np.mean(f_array) 
    theta_true = np.arcsin(np.sqrt(a_true))

    k_trials = np.arange(0, trial_count, 1)
    if sequence == "EIS":
        mk_list = 2 ** k_trials
    else:
        mk_list = k_trials

    theta_vals = np.linspace(0, np.pi/2, 10000) 

    L_list = []
    
    for idx, k in enumerate(k_trials):
        h = np.random.binomial(N_shots, np.sin((2 * mk_list[idx] + 1) * theta_true) ** 2)
        L = construct_L(h = h, theta=theta_vals, m = mk_list[idx], N = N_shots)
        L_list.append(L) 

    L_list = np.array(L_list)
    total_likelihood = np.prod(L_list, axis = 0)
    theta_best = theta_vals[np.argmax(total_likelihood)] 
    integral_value = (np.sin(theta_best))**2

    return integral_value



def compute_integral(integrand_array, t_vals,k_trials=3,N_shots=6, sequence  ="LIS"):
    """
    Scale the integrand array and t_array so they both fit inside [0, 1] s.t. QAE can actually work
    """
    G_plus = np.max(integrand_array)
    G_minus = np.min(integrand_array)

    dz = (t_vals[-1] - t_vals[0])/len(t_vals)
    if G_plus == G_minus:
        return dz * G_minus 

    h_array = (integrand_array - G_minus)/(G_plus - G_minus)
    dt = (t_vals[-1] - t_vals[0]) + ((t_vals[1] - t_vals[0]))

    result = dt * ((G_plus - G_minus) * MLAE(h_array,trial_count=k_trials,N_shots=N_shots,sequence=sequence) + G_minus)

    return result


def test_emulator_circuit_equivalence(integrand_array):
    a = np.mean(integrand_array)
    theta = np.arcsin(np.sqrt(a))
    probs_T = []
    probs_Q = []
    for m in range(8):
        P_theory = np.sin((2*m + 1)*theta)**2
        probs = grover_circuit(integrand_array, m)
        P_quantum = np.sum(probs[1::2])
        
        probs_Q.append(P_quantum)
        probs_T.append(P_theory)

        print("Grover Iteration = ", m, "Probability Relative Error = ",abs(P_theory - P_quantum)/P_theory) 
    
    plt.scatter( range(8), np.array(probs_Q) - np.array(probs_T)) 
    plt.show()
    print(f"Mean Probability Relative Error = {np.mean((abs(np.array(probs_Q )- np.array(probs_T))))}")





def test_integrand(x):
    return np.sin(x)**2 

test_integration_x_vals = np.linspace(0, np.pi, int(2 ** (num_qubits - 1)), endpoint = False)
test_integration_integrand = test_integrand(test_integration_x_vals)

#print(np.pi/2)
#print(compute_integral(test_integrand(test_integration_x_vals), test_integration_x_vals))
#test_emulator_circuit_equivalence(test_integration_integrand)
#print(compute_integral(integrand_array=test_integration_integrand, t_vals=test_integration_x_vals))

def statistical_test(integrand_array, t_vals,num_experiments, k_trials = 3, N_shots = 6, sequence = "LIS", hist_err_max = .5): 
    expected_result = np.trapz(integrand_array, t_vals)
    results = []
    for i in range(num_experiments):
        print(100 * "\n"+f"Experiment {i} out of {num_experiments}")
        results.append(compute_integral(integrand_array, t_vals, k_trials, N_shots, sequence))
    
    errors = np.abs( (np.array(results) - expected_result)/expected_result ) 
    print(f"Mean Error = {np.mean(errors)}, Standard Deviation = {np.std(errors)}")
    plt.hist(errors, bins = 25, range = (0, hist_err_max) )
    plt.title(f"Relative Error of Binomial MLAE Sampler with {k_trials} trials")
    plt.xlim(0, hist_err_max)
    plt.xlabel("Relative Error")
    plt.ylabel("Frequency") 
    plt.savefig(curdir+f"/figures/emulator_integral_test_k_trials={k_trials}")
    plt.cla()
    plt.close()
    return np.mean(errors), np.std(errors) 

def statistical_test_loop(trial_nums = [3,  8, 16, 32, 64]):
    experiment_dict = {}
    for num in trial_nums:
        avg, stdev = statistical_test(test_integration_integrand, test_integration_x_vals, num_experiments=4096, k_trials=num, N_shots = 6)
        experiment_dict[f"{num}"] = {"mean":avg, "stdev":stdev} 

    for thing in experiment_dict: 
        print(f"{thing}: {experiment_dict[thing]}")
    return experiment_dict

#statistical_test_loop(trial_nums=[3, 8, 16, 32, 64])
