import numpy as np 
import matplotlib.pyplot as plt
import os 
import imageio.v2 as io
import math
import quantum_integration
import binom_quantum_integration 
import time as time_package


cur_dir = os.getcwd()
frames_dir = cur_dir+"/frames"


output_path = cur_dir+"/output.mp4"
figures_path = cur_dir + "/figures"







#==========================================================================
# CLASSICAL RIEMANN SUM 
#==========================================================================

def left_riemann(y:np.ndarray, x:np.ndarray):
    """
    Implement a left Riemann sum of y(x) over the proviveded arrays of values of x and y = y(x)
    """
    dt = x[1] - x[0]
    return np.sum(y, axis=-1) * dt


#==========================================================================
# MAIN COMPUTATION ENGINE
#==========================================================================





def get_A(t_array:np.ndarray,t_i:float ,u_val:np.ndarray, u_left_val:np.ndarray, u_right_val:np.ndarray, dL:float, nu = 1e-3, truncation_order = 1):
    """
    Given a temporal array t_array of all the time values of the current sub-subdivision, return the approximate 
    slope function A_m(t | t_i) for the 1D viscous Burger's equation centered at time t = t_i

    Variable truncation order will be implemented later

    Return in the shape 
    u = [[u_0(t_array)], 
        [u_1(t_array)], 
        ...,  
        [u_m(t_array)], 
        ...]
    
    -> u = u[m_index, time_array] 

    for u > 0 (which we will always use), this is esssentially upwinded
    """

    return u_val[:, None] - ((u_val[:, None]**2 - u_left_val[:, None] * u_val[:, None]) / ( dL)- nu / dL**2 * (u_right_val[:, None]+ u_left_val[:, None]- 2 * u_val[:, None])) * (t_array[None, :] - t_i)#explicitly introduce time dimension so output is in the form A = [[A_m(t_list)], [A_{next m}(t_list)], ...]
#    return u_val[:, None] - (u_val[:, None]/dL * (u_val[:, None] - u_left_val[:, None]) - nu/dL**2 * (u_right_val[:, None] + u_left_val[:, None] - 2 * u_val[:, None])) * (t_array [None, :] - t_i) #explicitly introduce time dimension so output is in the form A = [[A_m(t_list)], [A_{next m}(t_list)], ...]

def evaluate_integral(integrand, t_vals:np.ndarray, dL, quantum = None):
    """
    Evaluates the integrand using classical Left Endpoint Riemann Sum (LRS)  (if quantum = None) or the quantum algorithm developed 
    in this project (quantum = "circuit" or "emulator") over a range of t values specified by t_vals
    """
    if quantum is not None and quantum == "circuit":
        result = []
        for thing in integrand:
            result.append( quantum_integration.compute_integral(thing, t_vals))
        return np.array(result) 
    elif quantum is not None and quantum == "emulator":
        result = []
        for thing in integrand:
            result.append( binom_quantum_integration.compute_integral(thing, t_vals))
        return np.array(result)
    else:
        return left_riemann(integrand, t_vals)



def evaluate_integral_with_errs(integrand, t_vals:np.ndarray, dL, quantum = "circuit"):
    """
    Evaluates the integrand using LRS (if quantum = None) or the quantum algorithm developed 
    in this project (quantum = "circuit" or "emulator") over a range of t values specified by t_vals

    This function has a more verbose output (including G_+ and G_-) to calculate the fraction of the integral supplied by the quantum algorithm
    """
    maximas = []
    minimas = []
    results = []
    for thing in integrand:
        maxima, minima, result = quantum_integration.compute_integral_with_errs(thing, t_vals)
        maximas.append(maxima)
        minimas.append(minima)
        results.append(result)
    
    return np.array(maximas), np.array(minimas), np.array(results)





def convert_seconds(seconds):
    """
    Convert seconds into a string of HMS
    """
    if not math.isfinite(seconds):
        seconds = 0

    seconds = max(0, seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    return f"{int(hours)} hr, {int(minutes)} min, {int(secs)} sec"




def plot_QC_contrib_errs(i, t, x_vals, integral_result, dt, maximas, minimas, histogram = False):
    """
    Plot the quantum contribution to each integral 
    """

    G_plus = np.asarray(maximas)
    G_minus = np.asarray(minimas)
    I = np.asarray(integral_result)

    delta_G = G_plus - G_minus

    mask = (np.isfinite(G_plus) & np.isfinite(G_minus) & np.isfinite(I) &(delta_G > 1e-14) &(np.abs(I) > 1e-14)) #get rid of invalid values 

    H = np.full_like(I, np.nan, dtype=float)
    errs = np.full_like(I, np.nan, dtype=float)

    H[mask] = (I[mask] / dt - G_minus[mask]) / delta_G[mask] #calculate only for valid entries 

    valid = mask & np.isfinite(H) & (H >= 0) & (H <= 1) # Mask points where |I|is below 1e-3 * max(|I|)

    errs[valid] = (delta_G[valid] * H[valid] * dt / np.abs(I[valid]))

    print(f"Valid points: {np.sum(valid)} / {len(I)}")
    print(f"NaN points: {np.sum(~np.isfinite(errs))}")

    
    summary_statistic = np.sum(delta_G[valid] * H[valid] * dt )/np.sum( np.abs(I[valid]))

    good_x_vals = x_vals[valid]
    good_errs = errs[valid] 
    significant = (good_errs > 1e-3 * np.max(np.abs(I)))  #plot only significant values 

    if histogram:
        plt.hist(errs[valid]) 
        plt.xlabel(r"$\Delta t(G^+-G^-)\overline{H}/|I_m|$")
        plt.xlabel("Frequency")
        plt.title(f"Quantum Estimated Fraction of Time-Step Integral, t = {t:.3g}")
        plt.savefig(figures_path + f"/QC_contrib_err_i={i}_histogram.png")
    
    else:
        plt.plot(good_x_vals[significant], good_errs[significant], 'o')
        plt.xlabel("x")
        plt.ylabel(r"$\Delta t(G^+-G^-)\overline{H}/|I_m|$")
        plt.title(f"Spatial Distribution of Quantum Estimated \nFraction of Time-Step Integral, t = {t:.3g}")
        plt.savefig(figures_path + f"/QC_contrib_err_i={i}_scatter.png")
    
    print(f"Summary Statistic = {summary_statistic}")
    plt.close()












def burger_loop_subsubdivide(tmax:float, cfl_num:float, L:float, num_cells:int, u0_func:callable, Re:float,  num_subsubdivisions:int = 16, num_time_integral:int = 16, shock_detect = False, step_anal_verify:dict = {"uL" : 1, "uR" : 0}, name:str = "", quantum:str|None = None, plot_QC_errs_contrib:bool = False ):
    """
    Carry out the MoL Burgers' equation loop to obtain an approximate solution. 

    tmax = maximum simulation time 
    cfl_num = CFL factor 
    L = Half-length of the domain 
    num_cells = Number of spatial cells 
    u0_func = Python function that takes in a spatial array and returns the values of the velocity field on those points
    Re = Reynold's number (1/nondimensionalised_viscoscity) 


    Quadrature options: 
    quantum = None -> Use classical Riemann Sum 
    quantum = "circuit" -> Use PennyLane MALE 
    quantum == "emulator" -> Use Binomial Emulator MLAE 


    Other Parameters:
    num_subsubdivisions split the subinterval into multiple subdivisions before integrating. Setting this parameter to 2 recovers the case withOUT further subsubdivision 

    if step_anal_verify = dict containing uR and uL (right and left values of the step), verify the solution against the analytical step function benchmark 
    else, proceed without doing so 

    plot_QC_errs_contrib decides if the program plots the quantum error contributions
    shock_detect = True -> detect extreme slopes and flag as shock  
    
    """
    x = np.linspace(-L, L, num_cells) 
    dL = x[1] - x[0]
    u = u0_func(x) 

    nu = 1/Re
    #plt.close()

    gradient_u = (u[1:-1] - u[:-2])/dL 
    t_s = -1/np.min(gradient_u)

    t = 0 
    i = 0

    total_start = time_package.time()
    start_time, end_time = 0 , 0
    theory_SC, numerical_SC =1,  1

    l2_error = 0
    l2_errs = []
    times = []
    plt.close() 

    uL = u[0]
    uR = u[-1]

    with io.get_writer( output_path,format="FFMPEG",mode="I",fps=20,codec="libx264") as writer:
        plot_nth_frame = 1
        rho = 1 #arbitrary
        while t <= tmax:
            u_prev = u.copy()
            dt =np.minimum(cfl_num* dL/np.max(u) , cfl_num* dL**2 /( 2 * nu) )
            dt = min(dt, tmax - t)
            t_interval = np.linspace(t, t + dt, num_subsubdivisions)

            
            for j, time in enumerate(t_interval[:-1]):      
                theory_SC = (uL + uR)/2 * t #Use the analytical formula for theoreical shock center
                if nu <= 1e-3:
                    print(30 * "\n" + f"Experiment {name}\nt = {t} out of {tmax} with  dt = {dt}\nruntime per dt = {int((end_time - start_time) * 1000)} ms (Estimated time remaining: { convert_seconds((end_time - start_time) * (tmax - t)/dt)})")
                    if step_anal_verify:
                        print(f"\nShock center location:\nAnalytical = {theory_SC}, Numerical = {numerical_SC} (Relative error = {np.max(np.abs((numerical_SC - theory_SC)/theory_SC)) * 100:.2g} %)\nL2 Error = {l2_error}")

                else:
                    print(30 * "\n" + f"Experiment {name}\nt = {t} out of {tmax} with  dt = {dt}\nruntime per dt = {int((end_time - start_time) * 1000)} ms (Estimated time remaining:  { convert_seconds((end_time - start_time) * (tmax - t)/dt)})")
                    if step_anal_verify:
                        print(f"\nShock center location:\nAnalytical = {theory_SC}, Numerical = {numerical_SC} (Relative error = {np.max(np.abs((numerical_SC - theory_SC)/theory_SC)) * 100:.2g} %)\nL2 Error = {l2_error}")

                print(f"\nOther information:\nEnergy = {(1/2 * np.sum(u**2) * rho * dL):.2g}")

                start_time = time_package.time() 

                old_u = u.copy() 

                dt_sub = (t_interval[j + 1] - time) / num_time_integral

                t_array = time + np.arange(num_time_integral) * dt_sub
                A = get_A(t_array, time, u[1:-1], u[:-2], u[2:], dL, nu) #get approximate function; note that the slicing decreases the size byy 2. This has form A = [[A_m(t_list)], [A_{m+1}(t_list)], ...], but omits the first and last entries (ie. boundaries)
                A = np.vstack([np.full(num_time_integral, u[1]),A,np.full(num_time_integral, u[-2])]) #insert the two boundary values such that the length of u is preserved in A

            #    integrand = (nu / dL**2 * (A[2:] + A[:-2] - 2*A[1:-1])- (A[1:-1]**2 - A[:-2]**2) / (2*dL))
                integrand = nu/dL**2 * (A[2:] + A[:-2] - 2 * A[1:-1]) - A[1:-1]/dL * (A[1:-1] - A[:-2]) #again slicing decreases the shape by 2
                integrand = np.vstack([np.full(num_time_integral, integrand[1]),integrand,np.full(num_time_integral, integrand[-2])]) #insert two boundary values such that the length of u is preserved in integrand

                integral_result = evaluate_integral(integrand, t_array, dL, quantum) #evaluate integral collapses the A_m(t_list) into its integral (ie. one number) -> same shape as u again 

                u += integral_result

                if i % plot_nth_frame == 0:
                    frame_path = frames_dir+f"/frame_{int(i % plot_nth_frame)}.png"
                    mask = (u < uL * 1.001) #Restrict plotting interval (DO NOT apply mask to error calculation, mask is  only for plotting clarity) 
                    u_plot = u[mask] 
                    x_plot = x[mask]
                    plt.plot(x_plot[int(len(x_plot) * 0.4): -int(len(x_plot) * 0.4)], u_plot[int(len(x_plot) * 0.4): -int(len(x_plot) * 0.4)], label = f"numerical solution", color = "b")
                    plt.title(f"1D Viscous Burger's Equation, t = {t:.3g} (Re = {Re}, N = {num_cells})")
                    plt.xlabel("x")
                    plt.ylabel("u")

                    if step_anal_verify is not None:
                        uR = step_anal_verify["uR"]
                        uL = step_anal_verify["uL"]

                        s_anal = (uL + uR)/2 

                        u_anal = s_anal - (uL  - uR)/2 * np.tanh((uL - uR) * (x_plot - s_anal *t)/(4 * nu))
                        u_anal_full = s_anal - (uL  - uR)/2 * np.tanh((uL - uR) * (x - s_anal *t)/(4 * nu))

                        l2_error = np.sqrt(dL * np.sum((u_anal_full - u)**2))
                        plt.plot(x_plot[int(len(x_plot) * 0.4): -int(len(x_plot) * 0.4)], u_anal[int(len(x_plot) * 0.4): -int(len(x_plot) * 0.4)], ":", color = "lime", label = f"analytical solution)")
                        plt.legend(loc='upper right')

                        theory_SC = s_anal * t_array[j-1]

                        crossings = np.where((u[:-1] - s_anal) * (u[1:] - s_anal) <= 0)[0] #interpolate between grid points to find the numerical shock center (in case it is in between grid points)
                        if len(crossings):
                            k = crossings[np.argmin(np.abs(x[crossings] - theory_SC))]
                            numerical_SC = x[k] + ((s_anal - u[k]) / (u[k + 1] - u[k])) * (x[k + 1] - x[k]) #interpolate the numerical shock center
                        else:
                            numerical_SC = x[np.argmin(np.abs(u - s_anal))]



                    l2_errs.append(l2_error)
                    times.append(t)
                    plt.savefig(frame_path)
                    plt.close()



                    if plot_QC_errs_contrib and (i == 1 or np.abs(t - (tmax - dt)) <= dt) :
                        integral_result = integral_result
                        old_u = old_u 
                        maximas, minimas, results = evaluate_integral_with_errs(integrand, t_array, dL)

                        plot_QC_contrib_errs(i = i, t = t, x_vals = x, integral_result=results, maximas = maximas, minimas=minimas, dt = dt)



                    image = io.imread(frame_path)
                    writer.append_data(image)


            if dt < 1e-5:
                print(f"Minimum timestep breached.")
                break
            elif np.max(np.abs((u[1:-1] - u[2:])/dL)) > 50 and shock_detect:
                print("We have encountered a shock!")
                break

            end_time = time_package.time()
            
            i += 1

            if t < tmax and t + dt > tmax:
                t = tmax 
            else:
                t += dt







    first_diffs = (np.array(l2_errs[2:]) -np.array( l2_errs[:-2]))
    plt.plot(times[1:-2], first_diffs[:-1])
    plt.title("Growth Rate of L2 Errors over time")
    plt.xlabel("t")
    plt.ylabel("First differences of L2 Error")
    total_end = time_package.time()
    print(f"Total runtime = {convert_seconds(total_end - total_start)}")
    #    plt.show()
    return u, l2_errs[-1], np.abs(numerical_SC - 0.25 )/0.25, total_end - total_start










#==========================================================================
# INITIAL CONDITIONS
#==========================================================================







def u0_lump(x, x0 = -6, a = 1/5):
    return a * 1/((x - x0)**2 + 1)


def u0_lump_tiny(x, x0 = -6, a = 1/10):
    return a * 1/(1/10 * (x - x0)**2 + 1)

def u0_step(x, u_L = 1, u_R = 0):
    mold = np.zeros_like(x)
    mold[:len(mold)//3] = u_L
    mold[len(mold)//3:] = u_R
    return mold

def u0_smooth_step(x:np.ndarray, uL=1/10, uR=0.0, Re=100):
    """
    This is the initial condition used for the paper. This initial condition is nice beacuse it has a closed form solution. 
    
    Remember to update the info in step_anal_verify with these information as well
    """
    nu = 1/Re
    s_anal = (uL + uR) / 2
    return s_anal - (uL - uR)/2 * np.tanh((uL - uR) * x / (4 * nu))






#burger_loop_subsubdivide(tmax = 90, cfl_num = 1/50, L = 10, num_cells=1028, u0_func=u0_lump,  Re = 100, num_subsubdivisions=2, num_time_integral=32)


#classical
#burger_loop_subsubdivide(tmax = 50, cfl_num = 1/100, L = 20, num_cells=1028, u0_func=u0_smooth_step, Re = 100, num_subsubdivisions=2, num_time_integral=16,  step_anal_verify = {"uL" : 1/10, "uR" : 0})

#quantum
burger_loop_subsubdivide(tmax = 5, cfl_num = 1/2, L = 10, num_cells=256, u0_func=u0_smooth_step, Re = 100, num_subsubdivisions=2, num_time_integral=16,  step_anal_verify = {"uL" : 1/10, "uR" : 0}, quantum=None) #3 trials, 6 shots

#quantum error contributions
#burger_loop_subsubdivide(tmax = 5, cfl_num = 1/2, L = 10, num_cells=256, u0_func=u0_smooth_step, Re = 100, num_subsubdivisions=2, num_time_integral=16,  step_anal_verify = {"uL" : 1/10, "uR" : 0}, name = f"Quantum Test", quantum=False, plot_QC_errs_contrib=True)












#==========================================================================
# REPEAT TRIALS
#==========================================================================







def repeat_trials_for_quantum(experimetn_count = 20, quantum_integrator = "emulator"):
    """
    Repeat experiment for the statistical study. 

    The number of repeat experiments is specified in experimetn_count, and the integrator can be specified by quantum_integrator to be either "circuit" or "emulator"
    """

    classical_u, clas_l2_err, clas_SC_err, clas_runtime =  burger_loop_subsubdivide(tmax = 5, cfl_num = 1/2, L = 10, num_cells=256, u0_func=u0_smooth_step, Re = 100, num_subsubdivisions=2, num_time_integral=16,  step_anal_verify = {"uL" : 1/10, "uR" : 0}, name = f"Classical Implementation", quantum=None)

    x = np.linspace(-10, 10, 256)
    dx = x[1] - x[0]

    cur_count = 0 
    l2_errs_ls = [] 
    SC_errs_ls = []
    runtimes_ls = []

    L2_err_compared_to_classical = []
    while cur_count < experimetn_count:
        u, l2_err, SC_err, runtime = burger_loop_subsubdivide(tmax = 5, cfl_num = 1/2, L = 10, num_cells=256, u0_func=u0_smooth_step, Re = 100, num_subsubdivisions=2, num_time_integral=16,  step_anal_verify = {"uL" : 1/10, "uR" : 0}, name = f"Test {cur_count+1}", quantum=quantum_integrator)

        l2_errs_ls.append(l2_err)
        SC_errs_ls.append(SC_err)
        runtimes_ls.append(runtime)
        
        l2_err_to_class = np.sqrt(dx * np.sum((classical_u - u)**2))
        
        L2_err_compared_to_classical.append(l2_err_to_class)

        cur_count += 1 
    
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].hist(l2_errs_ls, bins=15, edgecolor = "black")
 #   ax[0].set_xlim(0, 0.01)
    ax[0].set_xlabel(r"$L^2$ Error (Trials = 3)")
    ax[0].set_ylabel("Frequency")
    ax[0].set_title("Distribution of $L^2$ Errors")

    ax[1].hist(SC_errs_ls, bins=15, edgecolor = "black")
  #  ax[1].set_xlim(0, .1)
    ax[1].set_xlabel("Shock Centre Relative Error (Trials = 3)")
    ax[1].set_ylabel("Frequency")
    ax[1].set_title("Distribution of Shock Centre Errors")

    plt.tight_layout()
    plt.savefig(figures_path+f"/repeat_trials_{quantum_integrator}.png") 
    plt.cla()
    plt.close()

    plt.hist(L2_err_compared_to_classical, bins = 15, edgecolor = "black")
    plt.xlabel(r"$L^2$ Error")
    plt.ylabel("Frequency")
    plt.title(r"Quantum vs Classical Solution $L^2$ Errors")

    plt.savefig(figures_path + "/quantum_classical_difference.png")
    plt.close()


    mean_l2_err, stdev_l2_err = np.mean(l2_errs_ls), np.std(l2_errs_ls)
    mean_SC_err, stdev_SC_err = np.mean(SC_errs_ls), np.std(SC_errs_ls)
    mean_qc = np.mean(L2_err_compared_to_classical)
    std_qc = np.std(L2_err_compared_to_classical)

    print(f"Mean L2 Error = {mean_l2_err}, Stdev L2 Error = {stdev_l2_err}\nMean shock center error = {mean_SC_err}, stdev shock center error = {stdev_SC_err}\nMean quantum-classical L2 difference = {mean_qc}, Standard deviation = {std_qc}")

    print(f"\nL2 Errors compared to analytical = {l2_errs_ls}")
    print(f"Shock center errors compared to analytical = {SC_errs_ls} ")
    print(f"L2 Errors compared to classical = {L2_err_compared_to_classical}")
    
    return l2_errs_ls, SC_errs_ls

#repeat_trials_for_quantum(512)















#==========================================================================
# CONVERGENCE STUDY
#==========================================================================








def convergence_study(sizes:list[int] = [ 64, 128, 256, 512, 1028], cfl_num:float = 1/4):
    """
    Implement the convergence study. The range of sizes to test is specified in the sizes argument, and must be a list of integers. 
    """
    l2_errs = []
    SC_errs = []
    for cell_num in sizes:
        classical_u, clas_l2_err, clas_SC_err, clas_runtime =  burger_loop_subsubdivide(tmax = 5, cfl_num = cfl_num, L = 10, num_cells=cell_num, u0_func=u0_smooth_step, Re = 100, num_subsubdivisions=2, num_time_integral=16,  step_anal_verify = {"uL" : 1/10, "uR" : 0}, name = f"Classical Implementation, N = {cell_num}", quantum=False)
        l2_errs.append(clas_l2_err)
        SC_errs.append(clas_SC_err)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].scatter(sizes, l2_errs)
#   ax[0].set_xlim(0, 0.01)
    ax[0].set_ylabel(r"$L^2$ Error ")
    ax[0].set_xlabel("Number of Cells per Side")
    ax[0].set_title(f"Convergence Study of $L^2$ Errors (C = {cfl_num}, Re = {100})")
    ax[0].set_xticks(sizes)

    ax[1].scatter(sizes, SC_errs)
  #  ax[1].set_xlim(0, .1)
    ax[1].set_xlabel("Shock Centre Relative Error")
    ax[1].set_ylabel("Number of Cells per Side")
    ax[1].set_title(f"Convergence Study of Shock Centre Errors (C =  {cfl_num}, Re = 100)")
    ax[1].set_xticks(sizes)

    plt.tight_layout()
    plt.savefig(figures_path+"/convergence_study.png") 
    plt.cla()
    plt.close()

    print(10*"\n"+f"==================== Convergence Study Report ====================")
    print(f"Grid Points = {sizes} with CFL-factor {cfl_num}")
    print(f"Summary of Results are displayed below. Figures saved to {figures_path+"/convergence_study.png"}")
    print(f"L2 Errors = {l2_errs}\nShock Centre Errors = {SC_errs}")

    ln_L2 = np.log(np.array(l2_errs))
    ln_N = np.log(np.array(sizes))
    slope, intercept = np.polyfit(ln_N, ln_L2, 1)

    ln_L2_pred = slope * ln_N + intercept
    ss_res = np.sum((ln_L2 - ln_L2_pred) ** 2)
    ss_tot = np.sum((ln_L2 - np.mean(ln_L2)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print(f"L2 Decay Rate = {-slope} (+ve means decay). This is estimated using a linear regression (ln(L2) = rate * ln(N) + C ) with R2 = {r2}")

#convergence_study(sizes = [ 64, 128, 256, 512, 1024], cfl_num = 1/2)



#use L = 10 for all since quantum integration is slow and smaller L results in smaller dt which means more steps and unfeasably long runtime 


#num_subsubdivisions=2 makes burger_loop_subsubdivide() revert to mathematical behaviour of burger_loop()
