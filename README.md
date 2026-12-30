# A Quantum Computational Approach to Burgers' Equation Without Phase Estimation 

This repository contains the code used in the research of *"A Quantum Computational Approach to Burgers’ Equation Without Phase Estimation"* by Lachlan Kan, Fue-Sang Lien and Eugene Yee. 

### Abstract
We investigate the application of Maximum Likelihood Amplitude Estimation (MLAE) to the solution of the one-dimensional viscous Burgers’ equation. Specifically, we incorporate the algorithm proposed by Suzuki et al. to approximate time integrals arising from the method-of-lines (MoL) treatment of Burgers’ equation. We find that over 512 repeat experiments, the mean L2 error between the quantum MLAE and the classically obtained is three orders of magnitude less than the mean L2 error as compared to the analytical solution. It has also been found that the quantum share of each integral in MoL is approximately 1/100 throughout the simulation, and that error introduced by MLAE scales quadratically with the timestep  per step. These results show that the present numerical scheme tolerates large statistical quantum shot noise without significantly degrading the solution, and demonstrate the feasibility of incorporating the MLAE integration algorithm into a MoL framework used to treat partial differential equations. The quantum integration algorithm is implemented using PennyLane, a quantum circuit simulator running on a classical computer. 

## Theoretical Background
A function $f(z)$ can be discretised ito $f(z_j)$ and  encoded into $\theta\in[0, \pi/2]$ with $n$ qubits as follows 

$$
\sin^2\theta = \frac{1}{2^{n-1}}\sum_{j = 0}^{2^{n-1}-1}f(z_j) \approx \int_0^1f(z)dz
$$

Which admits exactly $2^{n-1}$ discrete integration points. This information is encoded into the state preparation operator $\hat{A}$ as 

$$
\hat{A}\ket{0}^{\otimes n} = \frac{1}{\sqrt{2^{n-1}}}\sum_{j = 0}^{2^{n-1}-1}\ket{j}(\sqrt{1 - f(z_j)}\ket{0} - \sqrt{f(z_j)}\ket{1})
$$

Introducing the operator $\hat{S}_\chi$ which  puts a negative sign on the good state and does nothing to the bad
state and the operator $\hat{S}_0$ which puts a negative sign on the all-zero state and does nothing to
the other states, we define the modified Grover operator $\hat{Q}$ as  

$$
\hat{Q} \equiv -\hat{A}\hat{S}_0\hat{A}^{-1}\hat{S}_\chi
$$

Applying the Grover operator $m_k$ times has the effect of rotation $\theta\mapsto (2m_k+1)\theta$. By determining the $\theta$ where the likelihood of observing the good state is maximised (denote as $\theta_{\text{best}}$), we obtain an estimate of the integral 

$$
\int_0^1f(z)dz\approx \sin^2\theta_{\text{best}}
$$

The estimates of these integrals are used in the method of lines treatment of Burgers' equation. Consider the 1D nondimensionalised viscous Burgers' equation with Reynold's number $\text{Re}$. We define the Nondimensionalsied viscosity $\nu\equiv 1/\text{Re}$ and write 

$$
\frac{\partial u }{\partial t} + u\frac{\partial u}{\partial x} = \nu\frac{\partial^2u}{\partial x^2}
$$

Discretising $u(x_n, t) = u_n(t)$ and approximating $A_n(t)\approx u_n(t)$ using a Taylor series of arbitrary order  gives the following integral equation 

$$
u_n(t+\Delta t)\approx u_n(t) + \int_{t}^{t+\Delta t}-A_n(\tau)\frac{A_{n}(\tau) - A_{n-1}(\tau)}{\Delta x} + \nu\frac{A_{n+1}(\tau) + A_{n-1}(\tau) - 2A_n(\tau)}{\Delta x^2} d\tau
$$

This procedure yields a system where each integral can be solved with the MLAE integration algorithm. For the fully rigorous treatment please see the paper. For this study we choose the order of the approximating function $A$ to be one and use Neumann boundary conditions. 



## Method of Lines
The file `method_of_lines.py` is the main research file. It  contains the approximation procedure, integration loop, initial conditions, convergece study, repeated MoL experiments,  as well as the study regarding the fraction of the integral supplied by the quantum estimate. 

## Quantum Integration
The file `quantum_integration.py` includes the circuit-based MLAE implementation, which contains the construction of each operator, the normalisation function, the repeated individual integration experiments and a function to sketch the quantum circuit.
##### Integration Accuracy Test 
The file  `quantum_integral_tests.py` carries out circuit-based MLAE integration  over a given range of trial values and benchmarks the results against a given analytical solution. 

## Binomial Emulator 
The file `binom_quantum_integration.py` includes the binomial-emulator based MLAE implementation and also contains a verification that the underlying probability distribution is the same as its circuit-based counterpart. 

## Auxilliary Files  
These files are less important: 
- `circuit_emulator_hypothesis_test.py` conducts a two-sample  Kolmogorov-Smirnov test to ensure that the emulator and circuit MLAE implementations sample from the same underlying probability distributions.
- `circuit_resources_estimation.py` estimates the quantities of application for each native gate required for each application of the Grover operator. 
- `histogram_plotter.py` helps plot histograms.
- `figures` is the destination folder for figure generation of all the scripts.  
