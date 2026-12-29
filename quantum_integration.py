import numpy as np 
import pennylane as qp 
import matplotlib.pyplot as plt
import os 
import inspect






#=================================================================
#QUANTUM QUADRATURE MLAE CIRCUIT
#=================================================================


cur_dir = os.getcwd()
fig_dir = cur_dir+"/figures"

num_qubits = 5 #4 index qubits + 1 ancilla qubit 
wires_list = np.arange(0, num_qubits , 1)

dev = qp.device("lightning.qubit", wires=wires_list)


#Make the basic operators
def state_prep():
    """
    apply (P I)|0>_n|0> = |x>|0>
    where n = num_qubits - 1 and where |x> = equally weighted sum of all possible states (ie. Hadamard)
    Note that P applies to |x> and does nothing to the |0> at the end
    """
    for wire in wires_list[:-1]: #do nothing to the last qubit since it is outside (since the state is |x>|0>, the last one is always outside)
        qp.Hadamard(wires = wire)


def rotation(integrand_array:np.ndarray, x_start = 0, x_end = 1):
    """
    apply R|x>|0>
    """
    x_array = np.linspace(x_start, x_end, 2**(num_qubits - 1), endpoint = False)
    for index, x in enumerate(x_array): #loop over all the x values and assign every qubit using RY rotation
        f = integrand_array[index]
        theta = 2 * np.arcsin(np.sqrt(f))
        control_value = [int(bit) for bit in format(index, f"0{num_qubits - 1}b")] #make the index into binary (corresponding to state)
        qp.ctrl(op = qp.RY, control = list(range(num_qubits - 1)), control_values = control_value)(theta, wires = num_qubits - 1) #Do RY rotation over angle theta, do it only to the one specific qubit with |control_value>



def S0():
    """
    For any quantum state, flip the sign of the all zero state and leave nothing else changed

    |00...0> -> -|00...0>, all else unchanged
    """

    #controled Pauli Z flips |11...1> -> -|11...1> and leaves everything else unchanged, Pauli X turns every 0 into 1 
    #We use Pauli X to turn the all 0 state into all 1, which Pauli Z naturally flips. Then we apply Pauli X again to convert back

    for wire in wires_list:
        qp.PauliX(wires = wire)
    qp.ctrl(op = qp.PauliZ, control=wires_list[:-1])(wires = wires_list[-1]) #control: everything before last wire, target: last wire, apply Pauli Z to last wire if everything before last wire is 1 (ie. |1111...>) => this will apply to |11..10> (which results in no change since PZ|0> = |0>) and |11...11> (which results in sign flip PZ|1> = -|1>)
    for wire in wires_list:
        qp.PauliX(wires = wire)



#Main Operators


def A(integrand):
    """
    Implement the preparation operator A = R(P I) 
    """
    state_prep()
    rotation(integrand)


def grover(integrand):
    """
    Implement the Grover operator Q = A S0 A* PZ  
    """
    qp.PauliZ(wires = wires_list[-1])
    qp.adjoint(A)(integrand)
    S0()
    A(integrand)




#Actual circuit

@qp.qnode(dev)
def grover_circuit(integrand, num_grovers = 2):
    """
    Apply the modified Grover operator num_grovers times and return the probability of measuring the good state 
    """
    A(integrand)
    for num in range(num_grovers):
        grover(integrand)
    return  qp.probs(wires=[wires_list[-1]])
    


def contruct_L(h, theta, m, N):
    return (np.sin((2*m+1)*theta))**(2*h) * (np.cos((2*m+1)*theta))**(2*(N-h))


def likelihood_loop(integrand, k_trials, N_shots, theta_min = 0, theta_max = np.pi/2, plot = False):
    """
    Compute the integral of the integrand over an interval of [0, 1] using Amplitude Estimation without Phase Estimation
    """
    trial_numbers_list = range(k_trials)

    max_grover_iters = k_trials #linear sequence
    mk_list = range(max_grover_iters)
    L_list = None

    theta_vals = np.linspace(theta_min, theta_max,10000)

    for k in trial_numbers_list:
        #print(f"trial {k}")
        h_num_goods = 0 
        for N in range(N_shots):
            cur_m = mk_list[k]
            probs  = grover_circuit(integrand, cur_m)
            good_prob = np.sum(probs[1::2]) #sum up all the odd-indexed ones

            decision_num = np.random.random()
            if decision_num < good_prob:
                h_num_goods += 1
        L = contruct_L(h_num_goods, theta_vals, cur_m, N_shots)
        if L_list is None:
            L_list = L
        else:
            L_list *= L
        
    if plot:
        plt.plot(theta_vals, L_list)
        plt.savefig(fig_dir+"/QAE.png")
        plt.close()

    best_theta = theta_vals[np.argmax(L_list)]
    integral_value = np.sin(best_theta)**2

  #  print(f"QAE: Most probable theta = { theta_vals[np.argmax(L_list)]}, which results in an integral result of {integral_value}")
    return integral_value


#likelihood_loop(test_integrand, 5, 5, 0,  np.pi/2)


#actual function to be used in MoL
def compute_integral0(integrand_array, t_vals,k_trials=8,N_shots=3):
    """
    Scale the integrand array and t_array so they both fit inside [0, 1] s.t. QAE can actually work

    f(x) -> f_+(x) - f_-(x) and normalise both such that they are from 0 to 1 and integrate

    This is very bad old version, for new version, look directly underneath this function
    """
    h = t_vals[-1] - t_vals[0]
    positive = np.maximum(integrand_array, 0)
    negative = np.maximum(-integrand_array, 0)
    pos_scale = np.max(positive)
    neg_scale = np.max(negative)
    result = 0.0
    
    if pos_scale > 0:
        result += pos_scale * h * likelihood_loop(positive / pos_scale,k_trials=k_trials,N_shots=N_shots)

    if neg_scale > 0:
        result -= neg_scale * h * likelihood_loop(negative / neg_scale,k_trials=k_trials,N_shots=N_shots)

    return result



def compute_integral(integrand_array, t_vals,k_trials=3,N_shots=6):
    """
    Scale the integrand array and t_array so they both fit inside [0, 1] s.t. QAE can actually work
    """
   # h = t_vals[-1] - t_vals[0]
    h = (t_vals[-1] - t_vals[0]) + (t_vals[1] - t_vals[0])
    maxima = np.max(integrand_array)
    minima = np.min(integrand_array)

    if maxima == minima:
        return h * minima
    
    result = h * ( (maxima - minima) * likelihood_loop((integrand_array - minima)/(maxima - minima),k_trials=k_trials,N_shots=N_shots) + minima)

    return result


def compute_integral_with_errs(integrand_array, t_vals,k_trials=3,N_shots=5):
    """
    Scale the integrand array and t_array so they both fit inside [0, 1] s.t. QAE can actually work

    This version outputs G_+ and G_- for computing the fraction of integral supplied by quantum estimate 
    """
    h = (t_vals[-1] - t_vals[0]) + (t_vals[1] - t_vals[0])
    maxima = np.max(integrand_array)
    minima = np.min(integrand_array)

    if maxima == minima:
        return maxima, minima, h * minima
    
    result = h * ( (maxima - minima) * likelihood_loop((integrand_array - minima)/(maxima - minima),k_trials=k_trials,N_shots=N_shots) + minima)

    return maxima, minima, result

def test_integrand(x):
    return  (np.sin(x))**2 


#q_result = compute_integral(test_integrand(np.linspace(0, 1, 16)), np.linspace(0,1, 16))
#print(f"quantum result = {q_result}")
#print(f"classical result = {np.trapz(test_integrand(np.linspace(0, 1, 16)), np.linspace(0,1, 16))}")



def draw_circuit():
    """
    Draw the circuit and output the diagram. 
    """
    x_grid = np.linspace(0, 1, 2**(num_qubits - 1), endpoint=False)
    integrand_vals = test_integrand(x_grid)
    
    fig, ax = qp.draw_mpl(grover_circuit)(integrand_vals, num_grovers=1)
    plt.savefig("qae_circuit.png", dpi=300, bbox_inches="tight")
    plt.show()


#draw_circuit()

