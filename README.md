# Thermal Storage Optimization Templates

Templates of mixed-integer linear programming (MILP) optimization scripts for thermal energy storage (TES), written in Python with [Linopy](https://linopy.readthedocs.io/), [Pyomo](https://pyomo.readthedocs.io/), or [CasADi](https://web.casadi.org/) and the [HiGHS](https://highs.dev/) solver.

## Purpose

Developing a MILP formulation for an electrical battery is relatively straightforward: its maximum charging and discharging powers can generally be represented by fixed, well-defined limits. A reduced-order model of a thermal energy storage system can be considerably harder to formulate. In a chilled-water storage tank, for example, the water temperature changes as the tank charges and discharges. Those temperature changes also change the tank's available charging and discharging powers. When both water temperature and flow rate vary, the underlying thermal behavior introduces nonlinear relationships. Careful modeling assumptions, linear approximations, binary variables, and additional logical constraints are therefore needed to keep the model within an MILP framework.

These formulations are still developed manually on many projects, which is time-consuming and error-prone. The resulting complexity creates a high barrier to implementing MILP-based control and model predictive control (MPC) for thermal storage.

This repository collects reusable Python templates that make those formulations easier to understand, implement, test, and adapt. The examples optimize electricity-price arbitrage for common thermal energy storage configurations: they shift cooling production and stored cooling across time in response to variable electricity prices while accounting for equipment limits, storage dynamics, and cooling demand. They are reduced-order optimization examples—not detailed equipment simulations or production-ready controllers.

## Prerequisites

You need Python, the standalone HiGHS optimization solver, and the Python packages used by the templates.

1. **Install HiGHS.** Follow the [HiGHS installation instructions](https://ergo-code.github.io/HiGHS/dev/interfaces/cpp/) and make sure the solver is installed and available on your system.
2. **Install the HiGHS Python interface:**

   ```bash
   pip install highspy
   ```

3. **Install Linopy** (required only for the Linopy implementation):

   ```bash
   uv pip install linopy
   ```

   This command requires [uv](https://docs.astral.sh/uv/). If you do not use `uv`, install Linopy using your usual Python package-management workflow.
4. **Install Pyomo and CasADi with pip** (required for the Pyomo and CasADi implementations, respectively):

   ```bash
   pip install pyomo
   pip install casadi
   ```

   Install only the framework required by the script you intend to run, or install all three frameworks to compare the equivalent implementations.
5. **Install the other common Python packages as needed.** The scripts use NumPy, pandas, and Matplotlib; the Linopy script also imports Xarray:

   ```bash
   pip install numpy pandas xarray matplotlib
   ```

Each script checks or reports its framework and HiGHS solver setup when it starts. Check that output before troubleshooting the optimization itself.

## Chiller and chilled-water tank price arbitrage

Three scripts implement the **same chiller + chilled-water tank MILP optimization problem** using different Python optimization frameworks. They use the same input profiles, system parameters, decision variables, constraints, objective, HiGHS time limit, and output checks:

| Optimization framework | Script |
| --- | --- |
| Linopy | [`chiller_and_tank_thermal_storage_price_arbitrage_linopy.py`](chiller_and_tank_thermal_storage_price_arbitrage_linopy.py) |
| Pyomo | [`chiller_and_tank_thermal_storage_price_arbitrage_pyomo.py`](chiller_and_tank_thermal_storage_price_arbitrage_pyomo.py) |
| CasADi | [`chiller_and_tank_thermal_storage_price_arbitrage_casadi.py`](chiller_and_tank_thermal_storage_price_arbitrage_casadi.py) |

From the repository root, run the implementation you want with one of:

```bash
python chiller_and_tank_thermal_storage_price_arbitrage_linopy.py
python chiller_and_tank_thermal_storage_price_arbitrage_pyomo.py
python chiller_and_tank_thermal_storage_price_arbitrage_casadi.py
```

Each script builds synthetic input profiles, formulates and solves the MILP, prints results and validation checks, and opens Matplotlib figures. No external data files are required.

### Scenario and input profiles

The model represents a **10 kW-thermal chiller**, a **fully mixed chilled-water tank**, and a cooling load connected through an air-to-water heat exchanger. It schedules the system over **48 hours at 15-minute intervals**, producing 192 dispatch intervals and 193 tank-temperature states (including the initial state). The main inputs are:

| Input | Description |
| --- | --- |
| Electricity price | An hourly price profile repeated for two days and forward-filled to 15-minute intervals. Overnight prices are $0.20–$0.40/kWh, daytime prices are −$0.10–$0.00/kWh, and evening prices are $0.30–$0.50/kWh. |
| Outside-air temperature | A sinusoid between 20 °C and 35 °C, peaking at 3 p.m. It determines chiller efficiency. |
| Chiller coefficient of performance (COP) | Linear with outside-air temperature: COP 4 at 20 °C and COP 3 at 35 °C. Chiller electric power is its delivered cooling power divided by this time-varying COP. |
| Equipment-room temperature | A sinusoid between 18 °C and 30 °C, peaking at 4 p.m. It drives heat exchange between the tank and its surroundings. |
| Thermal load | A sinusoidal cooling load peaking at 12 kW at 4 p.m.; negative values in the underlying sine wave are clipped to zero. |

The chiller supplies water at a constant 6 °C. The tank initially has a uniform temperature of 23 °C, a thermal capacitance of 2.5 kWh/°C, and an allowed temperature range of 6–31 °C. Its heat exchange with the room is proportional to the room-to-water temperature difference. Nominal state of charge (SOC) is calculated as `(20 − tank temperature) / 10`, so SOC is 0 at 20 °C and 1 at 10 °C. This reported SOC is a diagnostic and can fall outside `[0, 1]`; it is not a hard SOC constraint.

### Decision variables and operating modes

At each interval `t`, three nonnegative continuous variables represent cooling power on the possible paths:

- `P1(t)`: chiller → load;
- `P2(t)`: chiller → tank (charging);
- `P3(t)`: tank → load (discharging).

Other decision variables are unmet thermal load, tank temperature at each interval boundary, binary activity indicators `b1`, `b2`, and `b3` for the three paths, and a binary `b_hot` that enforces the hot-tank discharge prohibition. Each path's binary is linked to its power in both directions: power must be zero when the path is inactive, and an active path must deliver at least **0.01 kW**. This makes the reported modes consistent with the power solution.

The operating mode is reconstructed as `mode = b1 + 2*b2 + 4*b3`:

| Mode | Active paths | Operation |
| --- | --- | --- |
| 0 | None | Do nothing. |
| 1 | `P1` | Chiller serves the load. |
| 2 | `P2` | Chiller charges the tank. |
| 3 | `P1`, `P2` | Chiller serves the load and charges the tank. |
| 4 | `P3` | Tank serves the load. |
| 5 | `P1`, `P3` | Chiller and tank both serve the load. |

### MILP constraints

The template keeps the temperature-dependent physics linear through the following reduced-order limits and balances. Here `T(t)` is the uniform tank temperature at the start of interval `t`, `L(t)` is thermal load, `u(t)` is unmet load, and `Δt = 0.25 h`.

1. **Shared chiller capacity:** `P1(t) + P2(t) <= 10 kW`. Both paths may operate together, but they share the same chiller rating.
2. **Temperature-dependent charging limit:** `P2(t) <= 2.5 × [T(t) − 6] kW`. Charging becomes less powerful as the tank approaches the 6 °C chiller supply temperature and reaches zero at that temperature.
3. **Temperature-dependent discharging limit:** below 24 °C, `P3(t) <= 1.25 × [24 − T(t)] kW`, with a global bound of 22.5 kW (reached at 6 °C). These are linearized reduced-order limits; they are not arbitrary fixed battery power limits.
4. **Hot-tank logic:** the binary `b_hot(t)` and a big-M constraint force `P3(t) = 0` when `T(t) > 24 °C`. A tank warmer than the heat exchanger's 24 °C air-side temperature cannot provide discharge cooling. The heat exchanger capacity is otherwise assumed to have already been reflected in the input load time series.
5. **No simultaneous charging and discharging:** `b2(t) + b3(t) <= 1`. Direct chiller-to-load service (`P1`) can still coincide with either charging or discharging.
6. **Tank energy balance:**

   ```text
   T(t+1) = T(t) + (Δt / 2.5) ×
            [−P2(t) + P3(t) + 0.05 × (T_room(t) − T(t))]
   ```

   Charging lowers the tank temperature, while discharging raises it. The last term represents heat transfer with the equipment room: a room warmer than the tank warms the tank, while a room cooler than the tank cools it. Tank temperature bounds and the fixed initial temperature of 23 °C are applied separately.
7. **Load balance:** `u(t) + P1(t) + P3(t) = L(t)`. The optimizer may leave cooling load unmet, but it pays a penalty for doing so. The upper bound on unmet load is the maximum load in the input profile.

All temperature-dependent limits use tank temperature as an optimization variable, but their coefficients are constants. This is central to the template: the dispatch schedule and tank state change together without introducing a product of two decision variables into these equations.

### Objective and solution

The objective minimizes total chiller electricity cost plus unmet-load penalty over all 192 intervals:

```text
minimize  Σt Δt × [price(t) × (P1(t) + P2(t)) / COP(t)
                   + $0.3333/kWh × u(t)]
```

The penalty is `$0.3333...` per kWh of unmet thermal energy, calculated as `$0.50/kWh × 2 / 3 COP`. Negative electricity prices are allowed by the example input profile, so the objective can reward electricity consumption during those periods. Cooling can also be shifted out of expensive-price periods by charging the tank in advance.

All three scripts solve the model with **HiGHS using a 60-second time limit**. After solving, each script prints solver status, wall time, total objective value, electricity and penalty costs, total electricity consumption, served and unmet thermal energy, initial and final tank temperatures, tank temperature and SOC ranges, and the number of intervals spent in each mode. It also checks whether the solution reports successful completion within the time limit.

### Validation and plots

The post-processing section independently reconstructs quantities from the optimized trajectory and checks the chiller limit, path bounds, temperature-dependent flow limits, hot-tank discharge prohibition, charging/discharging exclusivity, tank temperature minimum, energy balance, load balance, and mode numbering. A printed `PASS`/`FAIL` result is provided for every check, followed by an overall result.

Two Matplotlib figures are displayed:

1. Electricity price, tank and equipment-room temperatures, and operating mode over time.
2. The three optimized thermal power paths, served and unmet load, chiller electrical consumption, and tank SOC.

These plots are displayed interactively; the scripts do not automatically save them to disk or write result files. The current example is a **fixed 48-hour price-arbitrage optimization**, not a rolling MPC simulation. To use it as an MPC template, supply updated measurements and forecasts and re-solve it at each control update in the surrounding application.

### Interpreting the dispatch for a real system

The optimized modes describe the model's discrete operating combinations, but they should **not be sent directly to physical equipment as a fixed 15-minute control schedule**. In hybrid modes 3 and 5, the model allows any split of thermal power between two simultaneous paths, whereas an actual system may produce a different split. Each script therefore recommends using the optimized tank-temperature trajectory as the target for the real system and allowing its local controls to select the necessary modes and transition times.

More Python script templates for other thermal energy storage configurations will be added soon!

