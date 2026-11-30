#!/usr/bin/env python
# coding: utf-8

# =============================================================================
# Chiller + Chilled-Water Tank Thermal Storage Optimization with CasADi (MILP)
# =============================================================================
#
# This notebook formulates and solves a 48-hour chiller + chilled-water thermal
# storage dispatch problem at 15-minute intervals using Mixed Integer Linear
# Programming (MILP) in CasADi with the HiGHS solver and a 60-second time
# limit.
#
# -----------------------------------------------------------------------------
# 1. System Description
# -----------------------------------------------------------------------------
#
# 1. Chiller (rated 10 kW thermal, enforced as a combined limit
#    "P1 + P2 <= 10 kW")
#    - Supply chilled water temperature is constant at 6 C.
#    - COP depends linearly on the outside air temperature: COP = 4 at 20 C,
#      COP = 3 at 35 C.
#    - Chiller electric power = (P1 + P2) / COP(t).
#
# 2. Chilled water tank storage
#    - Uniform water temperature, capacity 2.5 kWh/C (25 kWh of "cold" storage
#      between SOC = 0 at 20 C and SOC = 1 at 10 C; SOC may exceed [0, 1]).
#    - Initial uniform tank temperature: 23 C.
#    - Tank "cold"-energy loss to the equipment room: 1 kW per 20 C of
#      (T_room - T_tank) difference, i.e. the tank warms at
#      0.05 kW/C x (T_room - T_tank). If the tank is warmer than the room, the
#      tank gains "cold" energy (cools down).
#    - The tank water temperature is constrained to never drop below 6 C.
#
# 3. Load: an air-to-water heat exchanger with the air side held constant at
#    24 C. No extra constraint is added for the heat exchanger because we
#    assume that the heat exchanger limit is already applied to the
#    "instantaneous load" thermal power time series data before they enter this
#    optimization problem. P1 + P3 may only be equal to or less than the
#    instantaneous load. The difference between P1 + P3 and the instantaneous
#    load is called the unmet load. Unmet load is penalized.
#
# 4. "Cold" thermal power paths (source gets warmer, destination gets colder):
#    - Path 1: chiller -> load
#    - Path 2: chiller -> tank
#    - Path 3: tank -> load
#
# 5. System modes: 0 = do nothing; 1 = chiller serves load; 2 = chiller charges
#    tank; 3 = chiller serves load + charges tank; 4 = tank discharges to load;
#    5 = chiller + tank both serve load. Tank charging (Path 2) and discharging
#    (Path 3) never occur simultaneously.
#
# 6. Unmet-load penalty: fixed $0.3333 per kWh thermal
#    (= 1/3 COP x $0.50/kWh electricity x 2).
#
# -----------------------------------------------------------------------------
# 2. Profiles (24-hour repeating)
# -----------------------------------------------------------------------------
#
# - Outside air temperature: sine wave, peak 35 C at 3 pm, low 20 C at 3 am.
# - Equipment room air temperature: sine wave, peak 30 C at 4 pm, low 18 C at
#   4 am (values below 6 C are clamped to exactly 6 C before entering the
#   optimization).
# - Thermal load: sine wave peaking at 12 kW at 4 pm with a -4 kW low point at
#   4 am; all values below 0 kW are set to exactly 0 kW.
# - Electricity price: changes hourly, repeats daily: +0.20-0.40/kWh
#   (12 am-8 am), -0.10-0.00/kWh (8 am-4 pm), +0.30-0.50/kWh (4 pm-12 am).
#
# -----------------------------------------------------------------------------
# 3. Modeling notes / documented assumptions
# -----------------------------------------------------------------------------
#
# - The 10 kW chiller rating is enforced as a combined limit
#   P1(t) + P2(t) <= 10 kW (per clarification).
# - A path counts as active (non-zero) only when it delivers at least 0.01 kW;
#   the binaries tie the reported system mode exactly to the active path
#   combination.
# - Tank temperature is bounded to [6 C, 31 C] (the room air never exceeds
#   30 C, so 31 C is a safe physical upper bound used for the big-M).
# - Path 3 is forced to exactly 0 kW whenever the tank is warmer than 24 C
#   (big-M binary b_hot).

# In[1]:


import time

import casadi as ca
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

print(f'CasADi version: {ca.__version__}')
print('Solver: HiGHS through the CasADi conic interface')


# ## 1. Time Horizon
# - **Time step**: 15 minutes (Delta t = 0.25 h)
# - **Optimization horizon**: 48 hours (N = 192 intervals of 15 minutes, N+1 tank temperature states)
# 

# In[2]:


def resample_any_df(df, minutes_original, minutes_resample):
    'Resamples a DataFrame with a DateTimeIndex to a new frequency (in minutes).'
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError('DataFrame index must be a DateTimeIndex.')

    end_time = df.index[-1] + pd.Timedelta(minutes=minutes_original)
    df_with_end = df.copy()
    df_with_end.loc[end_time] = df.iloc[-1]

    resample_code = f'{minutes_resample}min'
    if minutes_resample <= minutes_original:
        df_resampled = df_with_end.resample(resample_code).ffill()
    else:
        df_resampled = df_with_end.resample(resample_code).mean()

    df_resampled = df_resampled.iloc[:-1]
    return df_resampled


timestep_minutes = 15                  # 15-minute optimization intervals
horizon_hours = 48                     # 48-hour optimization horizon
dt = timestep_minutes / 60.0           # 0.25 hours per interval
n_steps = int(horizon_hours * 60 / timestep_minutes)  # 192 intervals

time_index_hourly = pd.date_range(start='2025-01-01 00:00', periods=horizon_hours, freq='60min')
time_index = pd.date_range(start='2025-01-01 00:00', periods=n_steps, freq=f'{timestep_minutes}min')
state_time_index = pd.date_range(start='2025-01-01 00:00', periods=n_steps + 1, freq=f'{timestep_minutes}min')

print(f'Number of 15-minute intervals over {horizon_hours} hours: {n_steps}')


# ## 2. Input Profiles (48-hour horizon, 24-hour repeating)
# All profiles are built at the 15-minute resolution. Sine waves use hours-since-midnight phase so that they repeat every day.
# 

# In[3]:


# --- Variable electricity price ($/kWh), hourly values repeated daily across the 48-hour horizon ---
# 12 am - 8 am : +$0.20 to +$0.40 / kWh
# 8 am - 4 pm  : -$0.10 to  $0.00 / kWh
# 4 pm - 12 am : +$0.30 to +$0.50 / kWh
daily_hourly_prices = [
    0.25, 0.22, 0.20, 0.24, 0.28, 0.32, 0.38, 0.35,
    -0.02, -0.05, -0.08, -0.10, -0.09, -0.07, -0.04, -0.01,
    0.32, 0.38, 0.45, 0.50, 0.48, 0.42, 0.36, 0.30,
]
hourly_prices_48h = np.array(daily_hourly_prices * 2, dtype=float)

df_hourly_prices = pd.DataFrame({'price': hourly_prices_48h}, index=time_index_hourly)
electricity_price = (
    resample_any_df(df_hourly_prices, minutes_original=60, minutes_resample=timestep_minutes)['price'].to_numpy()
)

# --- Time axis in hours since midnight (start of each 15-minute interval) ---
t_hours = np.arange(n_steps) * dt

# --- Outside air temperature (C): sine wave, peak 35 C at 3 pm (t = 15 h), low 20 C at 3 am (t = 3 h) ---
outside_air_temp = 27.5 + 7.5 * np.sin(2.0 * np.pi * (t_hours - 9.0) / 24.0)

# --- Equipment room air temperature (C): sine wave, peak 30 C at 4 pm (t = 16 h), low 18 C at 4 am (t = 4 h) ---
# Any values below 6 C are clamped to exactly 6 C before entering the optimization problem.
equipment_room_temp = 24.0 + 6.0 * np.sin(2.0 * np.pi * (t_hours - 10.0) / 24.0)
equipment_room_temp = np.maximum(equipment_room_temp, 6.0)

# --- Thermal load (kW): sine wave, peak 12 kW at 4 pm, low -4 kW at 4 am; negatives set to exactly 0 kW ---
thermal_load = 4.0 + 8.0 * np.sin(2.0 * np.pi * (t_hours - 10.0) / 24.0)
thermal_load = np.maximum(thermal_load, 0.0)

# --- Chiller COP vs outside air temperature: COP = 4 at 20 C, COP = 3 at 35 C, linear in between ---
chiller_cop = 4.0 - (outside_air_temp - 20.0) / 15.0

print(f'Electricity price range ($/kWh) : {electricity_price.min():.2f} to {electricity_price.max():.2f}')
print(f'Outside air temp range (C)      : {outside_air_temp.min():.2f} to {outside_air_temp.max():.2f}')
print(f'Equipment room temp range (C)   : {equipment_room_temp.min():.2f} to {equipment_room_temp.max():.2f}')
print(f'Thermal load range (kW)         : {thermal_load.min():.2f} to {thermal_load.max():.2f}')
print(f'Chiller COP range               : {chiller_cop.min():.3f} to {chiller_cop.max():.3f}')


# =============================================================================
# 3. MILP Formulation in CasADi
# =============================================================================
#
# -----------------------------------------------------------------------------
# Decision variables (per 15-minute interval t; N = 192 intervals, dt = 0.25 h)
# -----------------------------------------------------------------------------
#
# - P1(t) in [0, 10]   kW : Path 1 "cold" thermal power (chiller -> load)
# - P2(t) in [0, 10]   kW : Path 2 "cold" thermal power (chiller -> tank)
# - P3(t) in [0, 22.5] kW : Path 3 "cold" thermal power (tank -> load)
# - b1(t), b2(t), b3(t), b_hot(t) in {0, 1} : binary path-activity / hot-tank
#   indicators
# - u(t) >= 0          kW : unmet thermal load
# - T(t) in [6, 31]    C  : tank water temperature at interval boundaries
#   (T(0) = 23 C, N+1 states)
#
# -----------------------------------------------------------------------------
# Constraints
# -----------------------------------------------------------------------------
#
# 1. Combined chiller limit: P1(t) + P2(t) <= 10 kW (Path 1 and Path 2 may both
#    be non-zero, but share the 10 kW rating).
#
# 2. Path activity linking: P_i(t) <= Cap_i * b_i(t) and
#    b_i(t) <= P_i(t) / 0.01 (a path is "active" if it delivers at least
#    0.01 kW).
#
# 3. No simultaneous tank charge/discharge: b2(t) + b3(t) <= 1 (Path 2 and
#    Path 3 cannot both be non-zero; Path 1 can combine with either).
#
# 4. Path 2 flow limit: P2(t) <= (T(t) - 6) * 2.5 kW/C.
#
# 5. Path 3 flow limit and hot-tank logic:
#      P3(t) <= (24 - T(t)) * 1.25 + 22.5 * b_hot(t)
#      P3(t) <= 22.5 * (1 - b_hot(t))
#      T(t)   <= 24 + 7 * b_hot(t)
#    (so T > 24 C forces b_hot = 1 and P3 = 0).
#
# 6. Tank energy balance (uniform temperature, 2.5 kWh/C, 0.05 kW/C room loss):
#      T(t+1) = T(t) + (dt / 2.5) * (-P2(t) + P3(t)
#                                    + 0.05 * (T_room(t) - T(t)))
#
# 7. Tank temperature limits: T(t) >= 6 C (explicit constraint, also a variable
#    bound), T(0) = 23 C.
#
# 8. Load balance / unmet load: u(t) = L(t) - P1(t) - P3(t), u(t) >= 0.
#
# -----------------------------------------------------------------------------
# Objective
# -----------------------------------------------------------------------------
#
#   min over t = 0 .. N-1 of
#       dt * [ price(t) * ((P1(t) + P2(t)) / COP(t)) + (0.50 * 2 / 3) * u(t) ]
#
# The reported system mode is recovered as mode = b1 + 2 * b2 + 4 * b3, which
# maps the binary combination exactly onto modes 0-5 (mode 3 = P1 + P2,
# mode 4 = P3 alone, mode 5 = P1 + P3).

# In[4]:


# ------------------------- System parameters -------------------------
chiller_capacity_kw = 10.0          # kW thermal, combined limit on Path 1 + Path 2
chiller_supply_temp_c = 6.0         # C, constant chiller chilled water supply temperature
hx_air_temp_c = 24.0                # C, air-side temperature of the load heat exchanger
tank_kwh_per_c = 2.5                # kWh/C, tank thermal capacity per C of temperature difference
tank_loss_kw_per_c = 1.0 / 20.0     # kW of tank "cold" energy lost per C of (room - tank) difference
tank_temp_init_c = 23.0             # C, uniform initial tank water temperature
tank_temp_min_c = 6.0               # C, tank water temperature lower limit
tank_temp_max_c = 31.0              # C, safe physical upper bound (room air never exceeds 30 C)
tank_hot_threshold_c = 24.0         # C, above this tank temperature Path 3 must be zero
path2_kw_per_c = 2.5                # kW/C, Path 2 flow-limit coefficient
path3_kw_per_c = 1.25               # kW/C, Path 3 flow-limit coefficient
min_active_power_kw = 0.01          # kW, minimum thermal power for a path to count as active (non-zero)
unmet_penalty_per_kwh = 0.50 / 3.0 * 2  # $/kWh thermal, fixed penalty for unmet load (about 0.3333)

# Global upper bound for Path 3 (coldest allowed tank temperature 6 C -> (24 - 6) * 1.25 = 22.5 kW)
p3_upper_kw = (hx_air_temp_c - tank_temp_min_c) * path3_kw_per_c
# Big-M for the hot-tank logic (tank temperature stays far below tank_temp_max_c)
big_m_tank_c = tank_temp_max_c - tank_hot_threshold_c

print(f'Path 3 global upper bound: {p3_upper_kw:.2f} kW')
print(f'Hot-tank big-M: {big_m_tank_c:.2f} C')

# ------------------------- CasADi model and variables -------------------------
# Variables are stacked as [P1, P2, P3, b1, b2, b3, b_hot, unmet, T_tank]
# so that the HiGHS conic interface receives one MILP decision vector.
P1 = ca.MX.sym('P1', n_steps)
P2 = ca.MX.sym('P2', n_steps)
P3 = ca.MX.sym('P3', n_steps)

# Binary path-activity indicators (mode = b1 + 2*b2 + 4*b3)
b1 = ca.MX.sym('b1', n_steps)
b2 = ca.MX.sym('b2', n_steps)
b3 = ca.MX.sym('b3', n_steps)
b_hot = ca.MX.sym('b_hot', n_steps)  # 1 when tank temp > 24 C

# Unmet thermal load
unmet = ca.MX.sym('unmet', n_steps)

# Tank water temperature (C) at interval boundaries: state 0 = initial, state t = start of interval t
T_tank = ca.MX.sym('T_tank', n_steps + 1)

variable_groups = [P1, P2, P3, b1, b2, b3, b_hot, unmet, T_tank]
x = ca.vertcat(*variable_groups)
variable_slices = {}
offset = 0
for name, variable in zip(
    ['P1', 'P2', 'P3', 'b1', 'b2', 'b3', 'b_hot', 'unmet', 'T_tank'],
    variable_groups,
):
    variable_slices[name] = slice(offset, offset + variable.numel())
    offset += variable.numel()

lbx = np.concatenate([
    np.zeros(7 * n_steps),
    np.zeros(n_steps),
    np.full(n_steps + 1, tank_temp_min_c),
])
ubx = np.concatenate([
    np.full(n_steps, chiller_capacity_kw),
    np.full(n_steps, chiller_capacity_kw),
    np.full(n_steps, p3_upper_kw),
    np.ones(4 * n_steps),
    np.full(n_steps, float(thermal_load.max())),
    np.full(n_steps + 1, tank_temp_max_c),
])
discrete = np.concatenate([
    np.zeros(3 * n_steps, dtype=bool),
    np.ones(4 * n_steps, dtype=bool),
    np.zeros(n_steps + n_steps + 1, dtype=bool),
]).tolist()

print('CasADi model created with all decision variables.')


# In[5]:


# CasADi/HiGHS uses the standard form lbg <= g(x) <= ubg. Each constraint
# retains the expression and name used in the original Linopy model.
g = []
constraint_names = []
constraint_lower_bounds = []
constraint_upper_bounds = []


def add_constraint(expr, name, lower=-ca.inf, upper=ca.inf):
    """Adds a scalar or vector constraint with its lower and upper bounds."""
    g.append(expr)
    constraint_names.append(name)
    constraint_lower_bounds.append(np.full(expr.numel(), lower, dtype=float))
    constraint_upper_bounds.append(np.full(expr.numel(), upper, dtype=float))


# --- Combined chiller limit: Path 1 + Path 2 share the 10 kW chiller rating ---
add_constraint(P1 + P2, 'chiller_combined_limit', upper=chiller_capacity_kw)

# --- Path activity linking: a path can only be non-zero when its binary is 1 ---
add_constraint(P1 - chiller_capacity_kw * b1, 'p1_activity', upper=0.0)
add_constraint(P2 - chiller_capacity_kw * b2, 'p2_activity', upper=0.0)
add_constraint(P3 - p3_upper_kw * b3, 'p3_activity', upper=0.0)

# --- Tank cannot charge (Path 2) and discharge (Path 3) at the same time ---
add_constraint(b2 + b3, 'no_simultaneous_charge_discharge', upper=1.0)

# --- Reverse activity linking: a binary can only be 1 when its path delivers at least min_active_power_kw ---
# (keeps the reported system mode consistent with the active-path combination)
add_constraint(b1 - P1 / min_active_power_kw, 'p1_reverse_activity', upper=0.0)
add_constraint(b2 - P2 / min_active_power_kw, 'p2_reverse_activity', upper=0.0)
add_constraint(b3 - P3 / min_active_power_kw, 'p3_reverse_activity', upper=0.0)

# --- Load balance: unmet thermal power is whatever Path 1 + Path 3 cannot serve ---
add_constraint(unmet + P1 + P3 - thermal_load, 'load_balance_unmet', lower=0.0, upper=0.0)

# --- Path 3 hard zero when the tank is hot (b_hot = 1): P3 <= 22.5 * (1 - b_hot) ---
add_constraint(P3 + p3_upper_kw * b_hot, 'p3_zero_when_tank_hot', upper=p3_upper_kw)

# --- Per-interval tank temperature constraints and tank energy balance ---
for t in range(n_steps):
    T_now = T_tank[t]
    T_next = T_tank[t + 1]
    p2_t = P2[t]
    p3_t = P3[t]
    b_hot_t = b_hot[t]

    # Path 2 flow limit: P2 <= (tank temp - chiller supply temp) * 2.5 kW/C
    add_constraint(
        p2_t - path2_kw_per_c * (T_now - chiller_supply_temp_c),
        f'p2_flow_limit_{t}',
        upper=0.0,
    )

    # Path 3 flow limit: P3 <= (hx air temp - tank temp) * 1.25 kW/C (relaxed when b_hot = 1)
    add_constraint(
        p3_t - path3_kw_per_c * (hx_air_temp_c - T_now) - p3_upper_kw * b_hot_t,
        f'p3_flow_limit_{t}',
        upper=0.0,
    )

    # Hot-tank detection: tank temp > 24 C forces b_hot = 1
    add_constraint(
        T_now - big_m_tank_c * b_hot_t,
        f'tank_hot_threshold_{t}',
        upper=tank_hot_threshold_c,
    )

    # Tank energy balance (uniform tank temperature):
    # T(t+1) = T(t) + dt / 2.5 * ( -P2 + P3 + 0.05 * (room temp - T) )
    room_t = float(equipment_room_temp[t])
    add_constraint(
        T_next - T_now - (dt / tank_kwh_per_c) * (-p2_t + p3_t + tank_loss_kw_per_c * (room_t - T_now)),
        f'tank_energy_balance_{t}',
        lower=0.0,
        upper=0.0,
    )

# --- Initial tank temperature: 23 C ---
add_constraint(T_tank[0], 'tank_initial_temp', lower=tank_temp_init_c, upper=tank_temp_init_c)

# --- Explicit tank temperature limits (also enforced as variable bounds) ---
add_constraint(T_tank, 'tank_temp_min_limit', lower=tank_temp_min_c)
add_constraint(T_tank, 'tank_temp_max_limit', upper=tank_temp_max_c)

g = ca.vertcat(*g)
lbg = np.concatenate(constraint_lower_bounds)
ubg = np.concatenate(constraint_upper_bounds)

print('All constraints added to the CasADi model.')


# In[6]:


# --- Objective: minimize chiller electricity cost plus unmet-load penalty ---
# Chiller electric power = (P1 + P2) / COP(t)
electricity_cost_expr = ca.dot((P1 + P2) / chiller_cop, electricity_price)
penalty_cost_expr = unmet_penalty_per_kwh * ca.sum1(unmet)
objective = (electricity_cost_expr + penalty_cost_expr) * dt


# In[7]:


# --- Solve MILP with HiGHS and a 60-second time limit ---
# This CasADi conic interface accepts sparsity patterns rather than symbolic
# expressions. For this MILP, g(x) = A*x and the objective = c'*x, so extract
# A and c explicitly. They are converted to numeric DM matrices; passing MX
# expressions here would build a symbolic solver call instead of running HiGHS.
# The discrete flags instruct HiGHS to solve it as a MILP. If the limit is
# reached, result['x'] is the best incumbent returned by HiGHS.
constraint_matrix = ca.Function('constraint_matrix', [x], [ca.jacobian(g, x)])(0)
constraint_offset = np.array(ca.Function('constraint_offset', [x], [g])(0)).flatten()
objective_coefficients = ca.Function('objective_coefficients', [x], [ca.gradient(objective, x)])(0)

solver = ca.conic(
    'thermal_storage_milp',
    'highs',
    {'a': constraint_matrix.sparsity()},
    {
        'discrete': discrete,
        'error_on_fail': False,  # return the incumbent on a time-limit stop
        'highs': {'time_limit': 60.0, 'output_flag': True},
    },
)

t_start = time.perf_counter()
result = solver(
    x0=0,
    lbx=lbx,
    ubx=ubx,
    lba=lbg - constraint_offset,
    uba=ubg - constraint_offset,
    a=constraint_matrix,
    g=objective_coefficients,
)
solve_time_sec = time.perf_counter() - t_start

solver_stats = solver.stats()
solve_status = solver_stats.get('return_status', 'Unknown')
completed_under_limit = (
    solve_time_sec < 60
    and solver_stats.get('success', False)
    and 'time' not in solve_status.lower()
)

print(f'Optimization status : {solve_status}')
print(f'Solve wall time     : {solve_time_sec:.2f} seconds')
print(f'Objective value     : ${float(result["cost"]):.4f}')
print(f'Completed under 60-second limit: {"Yes" if completed_under_limit else "No"}')


# ## 4. Optimization Results
# The minimum total cost (electricity + penalty) is reported below, with the electricity cost and the penalty cost listed separately.
# 

# In[8]:


# Extract optimized trajectories (the best incumbent after a time-limit stop)
x_opt = np.array(result['x']).flatten()
P1_opt = x_opt[variable_slices['P1']]
P2_opt = x_opt[variable_slices['P2']]
P3_opt = x_opt[variable_slices['P3']]
b1_opt = np.round(x_opt[variable_slices['b1']]).astype(int)
b2_opt = np.round(x_opt[variable_slices['b2']]).astype(int)
b3_opt = np.round(x_opt[variable_slices['b3']]).astype(int)
unmet_opt = x_opt[variable_slices['unmet']]
T_opt = x_opt[variable_slices['T_tank']]

# System mode: 0 (nothing), 1 (P1), 2 (P2), 3 (P1+P2), 4 (P3), 5 (P1+P3)
mode_opt = (b1_opt + 2 * b2_opt + 4 * b3_opt).astype(int)

# Tank state of charge: SOC = 1 at 10 C, SOC = 0 at 20 C (linear, may exceed [0, 1])
soc_opt = (20.0 - T_opt) / 10.0

# Electrical powers
chiller_elec_kw = (P1_opt + P2_opt) / chiller_cop

# Cost breakdown
chiller_elec_cost = float(np.sum(electricity_price * chiller_elec_kw * dt))
electricity_cost = chiller_elec_cost
penalty_cost = float(np.sum(unmet_penalty_per_kwh * unmet_opt * dt))
total_cost = float(result['cost'])

print('=' * 72)
print(f'Optimization Status                       : {solve_status}')
print(f'Solve Time                                : {solve_time_sec:.2f} s (limit 60 s)')
print('-' * 72)
print(f'MINIMUM TOTAL COST (electricity + penalty): ${total_cost:.4f}')
print(f'  Electricity Cost (chiller)              : ${electricity_cost:.4f}')
print(f'    - Chiller electricity cost            : ${chiller_elec_cost:.4f}')
print(f'  Unmet-Load Penalty Cost                 : ${penalty_cost:.4f}')
print(f'  (Objective vs breakdown difference      : ${abs(total_cost - electricity_cost - penalty_cost):.6f})')
print('-' * 72)
print(f'Total Chiller Electricity Consumption     : {np.sum(chiller_elec_kw * dt):.3f} kWh')
print(f'Total Unmet Thermal Energy                : {np.sum(unmet_opt * dt):.3f} kWh')
print(f'Thermal Load Energy                       : {np.sum(thermal_load * dt):.3f} kWh')
print(f'Thermal Energy Served (P1 + P3)           : {np.sum((P1_opt + P3_opt) * dt):.3f} kWh')
print('-' * 72)
print(f'Initial / Final Tank Temperature          : {T_opt[0]:.3f} C -> {T_opt[-1]:.3f} C')
print(f'Tank Temperature Range                    : {T_opt.min():.3f} C to {T_opt.max():.3f} C')
print(f'Tank SOC Range (SOC=1 at 10C, 0 at 20C)   : {soc_opt.min():.3f} to {soc_opt.max():.3f}')
print(f'Simultaneous Tank Charge/Discharge Steps  : {int(np.sum((P2_opt > 1e-6) & (P3_opt > 1e-6)))}')
print('-' * 72)
print('System Mode Distribution (15-minute steps):')
for mode_id, count in zip(*np.unique(mode_opt, return_counts=True)):
    print(f'  Mode {mode_id}: {count} steps ({count * dt:.2f} h)')
print('=' * 72)


# In[9]:


# ---- Solution validation: re-check all model constraints on the optimized trajectory ----
T_int = T_opt[:-1]  # tank temperature at the start of each interval
active1 = P1_opt > 1e-6
active2 = P2_opt > 1e-6
active3 = P3_opt > 1e-6
unmet_ref = np.maximum(thermal_load - P1_opt - P3_opt, 0.0)
T_reconstructed = T_int + dt * (-P2_opt + P3_opt + 0.05 * (equipment_room_temp - T_int)) / 2.5
p3_cap = np.where(T_int > 24.0, 0.0, (24.0 - T_int) * 1.25)

checks = [
    ('Combined chiller limit P1 + P2 <= 10 kW', np.all(P1_opt + P2_opt <= 10.0 + 1e-6)),
    ('Path bounds 0 <= P1, P2 <= 10 kW', np.all((P1_opt >= -1e-6) & (P1_opt <= 10.0 + 1e-6) & (P2_opt >= -1e-6) & (P2_opt <= 10.0 + 1e-6))),
    ('Path 2 flow limit P2 <= (T - 6) * 2.5', np.all(P2_opt <= (T_int - 6.0) * 2.5 + 1e-6)),
    ('Path 3 flow limit and hot-tank zero', np.all(P3_opt <= p3_cap + 1e-6)),
    ('No simultaneous tank charge/discharge', not np.any((P2_opt > 1e-6) & (P3_opt > 1e-6))),
    ('Tank temperature never below 6 C', np.all(T_opt >= 6.0 - 1e-6)),
    ('Tank energy balance reproduces T(t+1)', np.allclose(T_opt[1:], T_reconstructed, atol=1e-5)),
    ('Mode matches active-path combination', np.all(mode_opt == active1.astype(int) + 2 * active2.astype(int) + 4 * active3.astype(int))),
    ('Unmet load = max(0, load - P1 - P3)', np.allclose(unmet_opt, unmet_ref, atol=1e-5)),
    ('Modes are valid integers 0-5', bool(np.all(np.isin(mode_opt, [0, 1, 2, 3, 4, 5])))),
]

print('Solution validation:')
all_ok = True
for check_name, check_ok in checks:
    all_ok = all_ok and bool(check_ok)
    print(f'  [{"PASS" if check_ok else "FAIL"}] {check_name}')
print(f'ALL CHECKS PASSED: {all_ok}')

# ## 5. Matplotlib Plots
# Plots with **time** on the x-axis: (1) the variable electricity price, (2) the chilled water tank temperature, and (3) the system mode (0 to 5). A second diagnostic figure shows the thermal power paths, the load service / unmet load, and the electric power consumption with the tank state of charge.
# 

# In[10]:


mode_names = {
    0: '0: do nothing',
    1: '1: chiller->load',
    2: '2: chiller->tank',
    3: '3: chiller->load+tank',
    4: '4: tank->load',
    5: '5: chiller+tank->load',
}

fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

# 1. Variable electricity price
axes[0].plot(time_index, electricity_price, drawstyle='steps-post', color='tab:blue', linewidth=1.8)
axes[0].axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
axes[0].set_ylabel('Price ($/kWh)', fontsize=11)
axes[0].set_title('Variable Electricity Price (48 h, 15-minute intervals)', fontsize=13)
axes[0].grid(True, linestyle=':', alpha=0.7)

# 2. Chilled water tank temperature (with equipment room air temperature for reference)
axes[1].plot(state_time_index, T_opt, drawstyle='steps-post', color='tab:purple', linewidth=2.0, label='Tank water temperature')
axes[1].plot(time_index, equipment_room_temp, drawstyle='steps-post', color='tab:red', linewidth=1.2, linestyle='--', label='Equipment room air temp')
axes[1].axhline(tank_hot_threshold_c, color='gray', linestyle=':', linewidth=1.0, label='24 C hot threshold')
axes[1].axhline(chiller_supply_temp_c, color='tab:cyan', linestyle=':', linewidth=1.0, label='6 C chiller supply temp')
axes[1].set_ylabel('Temperature (C)', fontsize=11)
axes[1].set_ylim(4, 33)
axes[1].set_title('Chilled Water Tank Temperature (uniform)', fontsize=13)
axes[1].grid(True, linestyle=':', alpha=0.7)
axes[1].legend(loc='upper right', fontsize=9)

# 3. System mode (0-5)
axes[2].step(time_index, mode_opt, where='post', color='tab:green', linewidth=2.0)
axes[2].set_yticks(list(mode_names.keys()))
axes[2].set_yticklabels([mode_names[k] for k in mode_names], fontsize=8)
axes[2].set_ylabel('System Mode', fontsize=11)
axes[2].set_xlabel('Time', fontsize=11)
axes[2].set_title('System Mode (0-5)', fontsize=13)
axes[2].grid(True, linestyle=':', alpha=0.7)

axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
axes[2].xaxis.set_major_locator(mdates.HourLocator(interval=4))
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()


# In[11]:


# Bonus diagnostic figure: thermal paths, load service, and electric powers
fig2, axes2 = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

# 1. Thermal power paths
axes2[0].plot(time_index, P1_opt, drawstyle='steps-post', color='tab:blue', linewidth=1.8, label='Path 1: chiller -> load')
axes2[0].plot(time_index, P2_opt, drawstyle='steps-post', color='tab:orange', linewidth=1.8, label='Path 2: chiller -> tank')
axes2[0].plot(time_index, P3_opt, drawstyle='steps-post', color='tab:green', linewidth=1.8, label='Path 3: tank -> load')
axes2[0].set_ylabel('Cold Thermal Power (kW)', fontsize=11)
axes2[0].set_title('Optimized Thermal Power Paths', fontsize=13)
axes2[0].grid(True, linestyle=':', alpha=0.7)
axes2[0].legend(loc='upper right', fontsize=9)

# 2. Load service and unmet load
axes2[1].plot(time_index, thermal_load, drawstyle='steps-post', color='black', linewidth=1.8, label='Thermal load')
axes2[1].plot(time_index, P1_opt + P3_opt, drawstyle='steps-post', color='tab:purple', linewidth=1.4, linestyle='--', label='Served (P1 + P3)')
axes2[1].fill_between(time_index, 0, unmet_opt, step='post', color='tab:red', alpha=0.4, label='Unmet load')
axes2[1].set_ylabel('Thermal Power (kW)', fontsize=11)
axes2[1].set_title('Load Service and Unmet Load', fontsize=13)
axes2[1].grid(True, linestyle=':', alpha=0.7)
axes2[1].legend(loc='upper right', fontsize=9)

# 3. Electric power consumption and tank SOC
axes2[2].plot(time_index, chiller_elec_kw, drawstyle='steps-post', color='tab:red', linewidth=1.8, label='Chiller electric power')
ax_soc = axes2[2].twinx()
ax_soc.plot(state_time_index, soc_opt, drawstyle='steps-post', color='tab:purple', linewidth=1.4, linestyle='--', label='Tank SOC (twin axis)')
ax_soc.set_ylabel('Tank SOC (-)', fontsize=11)
ax_soc.set_ylim(-1.5, 2.0)
axes2[2].set_ylabel('Electric Power (kW)', fontsize=11)
axes2[2].set_xlabel('Time', fontsize=11)
axes2[2].set_title('Electric Power Consumption and Tank State of Charge', fontsize=13)
axes2[2].grid(True, linestyle=':', alpha=0.7)
axes2[2].legend(loc='upper left', fontsize=9)
ax_soc.legend(loc='upper right', fontsize=9)

axes2[2].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
axes2[2].xaxis.set_major_locator(mdates.HourLocator(interval=4))
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()

# =============================================================================
# Final notes
# =============================================================================
#
# Part of the outputs of this optimization script are the optimized actions to
# take for the chiller + water tank storage system. These optimized actions are
# represented by a time-series dataset of system modes (from 0 to 5) in 15-minute
# intervals. However, for the actual chiller + water tank storage system, during
# hybrid modes (Mode 3 and Mode 5) where thermal power flows on 2 paths
# simultaneously, the ratio of thermal power on the 2 paths for the actual
# chiller + water tank storage system will likely be different from what this
# MILP optimization predicts. This is because this MILP optimization allows any
# ratio of thermal power on the 2 paths. Thus, the optimized time-series system
# modes from this optimization script should not be used directly. Instead, the
# actual chiller + water tank storage system should use the optimized water tank
# temperature from this script to command the actual water tank to reach this
# temperature. To do so, the actual chiller + water tank storage system will be
# allowed to go to the necessary system modes that are not in exact 15-minute
# intervals.


