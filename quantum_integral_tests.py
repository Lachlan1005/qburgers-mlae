import quantum_integration
import numpy as np 
import matplotlib.pyplot as plt
import inspect
import time
import os  

cur_dir = os.getcwd()
figures_path = cur_dir+f"/figures"

def test(integrand_func, t_vals,k_trials=6,N_shots=3, anal_soln = None ):
    integrand_array = integrand_func(t_vals)
    if anal_soln is None:
        true_value = np.trapz(integrand_array, t_vals)
    else:
        true_value = anal_soln
    quantum_vals = quantum_integration.compute_integral(integrand_array, t_vals,k_trials=k_trials,N_shots=N_shots)

    rel_err = np.abs((quantum_vals - true_value)/true_value)
    print(f"Result = {quantum_vals} (True Value = {true_value}, %error = {rel_err * 100:.3g} %)")
    return quantum_vals, true_value, rel_err 



def test_func(x):
    return ( np.sin(x))**2

def testing_loop(num_tries,k_trials=6,N_shots=3, anal_soln = None):
    rel_errs = []
    for num in range(num_tries):
        start = 0 
        end = np.pi

        start_time = time.time() 
        quantum_vals, true_value, rel_err  = test(test_func, np.linspace(start, end, 2** quantum_integration.num_qubits),k_trials=k_trials,N_shots=N_shots, anal_soln= anal_soln)
        end_time = time.time()
        rel_errs.append(rel_err)
        print(30 * "\n" + f"Integrator Accuracy Test\ntrial {num} out of {num_tries} (Time taken = {int((end_time - start_time) * 1000)} ms)\nResult = {quantum_vals} (True Value = {true_value}, %error = {rel_err * 100:.3g} %)\nIntegrator Details: num_qubits = {quantum_integration.num_qubits}, k_trials = {k_trials}, N_shots = {N_shots}")


    fig, ax = plt.subplots(figsize = (6, 4))
    ax.hist(rel_errs, bins = np.linspace(0, 1, 61))
    mean_err = np.mean(rel_errs)
    median_err = np.median(rel_errs)
    stdev_err = np.std(rel_errs)

    source = inspect.getsource(test_func)
    expr = source.split("return", 1)[1].strip()


    ax.set_title(f"Relative Error of Quantum Integrator, {k_trials} trials")

   # ax.set_title(f"Relative Error of Quantum Integrator with integrand {expr}, {start:.3g} < x < {end:.3g}\nMean error = {mean_err:.3g}, stdev of error = {stdev_err:.3g}\nIntegrator: num_qubits = {quantum_integration.num_qubits}, k_trials = {k_trials}, N_shots = {N_shots}\n")

    ax.set_xlabel("Relative Error")
    ax.set_xlim(0, 1)
    ax.set_ylabel("Frequency")
    print(f"Trials = {num_tries} | Mean error = {mean_err * 100:.3g}%, Median error = {median_err * 100:.3g}%, Stdev = {stdev_err * 100:.3g} %\nIntegrator Details: num_qubits = {quantum_integration.num_qubits}, k_trials = {k_trials}, N_shots = {N_shots}")
    plt.savefig(figures_path+f"/integrator_{k_trials}_trials.png")
    plt.close()
    return mean_err, stdev_err
    

def test_k_trials(num_tries, k_list = [4, 6, 8, 10], N_shots = 3, anal_soln = None):
    result_dict = {}
    for k_val in k_list:
        mean_err, stdev_err = testing_loop(num_tries, k_val, N_shots, anal_soln=anal_soln)
        result_dict[f"{k_val} trials"] = {f"Mean error":mean_err, f"Standard deviation":stdev_err}
    for line in result_dict:
        print(f"{line} | {result_dict[line]}") 


#testing_loop(512, k_trials=6, N_shots=1000)
test_k_trials(512, [3, 6, 8 , 10], 6, np.pi/2)
