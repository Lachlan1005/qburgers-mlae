from matplotlib import figure
import numpy as np 
import matplotlib.pyplot as plt 
import os 


cur_dir = os.getcwd()
figures_path = cur_dir+"/Figures/quantum_classical_diff_emulator.png"


#Extra file to generate histograms 


comparison = "Classical"

#Load experimental data 
arr =  [2.4398213660122114e-06, 3.6578325159848666e-06, 2.710904084749894e-06, 2.2801075693820727e-06, 4.503434689827542e-06, 2.788610052251828e-06, 1.9393150894111936e-06, 2.2400210239091165e-06, 3.3123403185521854e-06, 2.3983262934559044e-06, 3.928784647159013e-06, 3.88409594289776e-06, 3.308149692055688e-06, 2.304909825432097e-06, 4.275087056810954e-06, 4.011275340639611e-06, 3.164791482876245e-06, 4.6393752014744775e-06, 2.377598921151575e-06, 2.4980083179373136e-06]


#Make the histogram
plt.hist(arr, bins = 15, edgecolor = "black")  
plt.title("Histogram of L2 Errors Compared to Classical")
plt.xlabel("L2 Error")
plt.ylabel("Frequency")


print("mean = ", np.mean(arr), "stdev = ", np.std(arr))
plt.savefig(figures_path)
plt.show()
