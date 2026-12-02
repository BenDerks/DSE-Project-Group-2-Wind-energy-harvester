import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd 
from pathlib import Path

wind_class = 3
reference_height = 40 

rotor_diameter = 21.9
hub_height = 40 
number_of_blades = 3

air_density = 1.225
Cp = 0.4

cut_in_speed = 3
cut_out_speed = 25

target_mean_power = 30000 #W

#wind_speed_range
wind_speed = np.linspace(0,40,4001)

#excel
file_path = Path(__file__).parent / "HAWT_Wind_Class_3.xlsx"
wind_data = pd.read_excel(file_path)
print(wind_data.shape)
print(wind_data.tail())

#removing the unidentified coordinates
wind_data = wind_data.dropna(subset=["point_id"])
print(wind_data.shape)

weibull_scale = wind_data["h40_weibull_A_m_s"].to_numpy()
weibull_shape = wind_data["h40_weibull_k"].to_numpy()
print(weibull_scale)
print(weibull_shape)

#checking whether some parameters are missing or not
"""valid = (
    np.isfinite(weibull_scale)
    & np.isfinite(weibull_shape)
    & (weibull_scale > 0)
    & (weibull_shape > 0)
)"""

#print("Valid locations:", np.sum(valid))
#print("Invalid location:", np.sum(~valid))

#Weibull distribution
cdf = 1 - np.exp(
    -(wind_speed[:,None] / weibull_scale)**weibull_shape
)

#locations with same weight
mean_cdf = np.mean(cdf,axis=1)

probability = np.diff(mean_cdf)
print("Total probability:", np.sum(probability))


wind_speed_mid = (wind_speed[:-1] + wind_speed[1:]) / 2
print(f"The wind spead midpoints are {wind_speed_mid}")


plt.bar(wind_speed_mid,probability*100,width=0.5)
plt.xlabel("Wind speed [m/s]")
plt.ylabel("Probability per interval [%]")
plt.title("Wind Class 3 - Wind distribution at 40m")
plt.grid(alpha=0.3)
plt.show()

swept_area = np.pi * rotor_diameter**2/4
power = 0.5*air_density*swept_area*Cp*wind_speed_mid**3
print("Swept area:", swept_area)


rated_wind_speed = 9.5
rated_power = 0.5*air_density*swept_area*Cp*rated_wind_speed**3
print("Rated power [kW]:", rated_power / 1000)

power = np.minimum(power,rated_power)

power[wind_speed_mid < cut_in_speed] = 0
power[wind_speed_mid >= cut_out_speed] = 0

plt.figure()
plt.plot(wind_speed_mid,power/1000)
plt.xlabel("Wind speed [m/s]")
plt.ylabel("Mechanical power [kW]")
plt.title("HAWT Power Curve - Wind Class 3")
plt.xlim(0,30)
plt.grid()
plt.show()

weighted_power = power*probability
mean_power = np.sum(weighted_power)
print("Mean mechanical power [kW]:", mean_power/1000)
plt.figure()
plt.hist(
    power /1000,
    bins = np.arange(0,85,5),
    weights = probability *100,
    edgecolor = "black"
)

plt.xlabel("Mechanical powe [kW]")
plt.ylabel("Probability per interval [%]")
plt.title("HAWT Power Distribution - Wind Class 3")
plt.grid(alpha=0.3)
plt.show()


below_cut_in = np.sum(probability[wind_speed_mid < cut_in_speed])
above_cut_out = np.sum(probability[wind_speed_mid >= cut_out_speed])
operating_probability = 1 - below_cut_in - above_cut_out

print(f"Below 3 m/s: {below_cut_in * 100:.2f}%")
print(f"Above 25 m/s: {above_cut_out * 100:.2f}%")
print(f"Operating between 3 and 25 m/s: {operating_probability * 100:.2f}%")


