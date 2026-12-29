
import numpy as np 
import pennylane as qp 
import matplotlib.pyplot as plt
import os 
import inspect



#Estimate the number of native gates applied per application of the Grover operator 


cur_dir = os.getcwd()
fig_dir = cur_dir+"/figures"

num_qubits = 5 #4 index + 1 ancilla qubit 
wires_list = np.arange(0, num_qubits , 1)

dev = qp.device("lightning.qubit", wires=wires_list)


K_trials = 3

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

def test_integrand(x):
    return (np.sin(x))**2

x_grid = np.linspace(0, 1, 2**(num_qubits - 1), endpoint=False)
integrand_vals = test_integrand(x_grid)


@qp.qnode(dev)
def grover_circuit(integrand, num_grovers = 2):
    """
    Apply the modified Grover operator num_grovers times and return the probability of measuring the good state 
    """
    A(integrand)
    for num in range(num_grovers):
        grover(integrand)
    return  qp.probs(wires=[wires_list[-1]])
    

native_gates = {"CNOT", "RX", "RY", "RZ"}
decomposed_Q = qp.transforms.decompose(grover_circuit, gate_set =  native_gates)
specs_deepest = qp.specs(decomposed_Q)(integrand_vals, num_grovers = K_trials-1)
resources_deepest = specs_deepest["resources"]
print(f"Num triaks (K) = {K_trials}\nDeepest circuit A Q^(K-1):")
print("Total gates:", resources_deepest.num_gates)
print("CNOT gates:", resources_deepest.gate_types.get("CNOT", 0))
print("Circuit depth:", resources_deepest.depth)


print("Native gate counts:")
print(resources_deepest.gate_types)
