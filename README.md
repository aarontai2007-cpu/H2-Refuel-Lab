# H2 Refuel Lab

An interactive transient-thermodynamics lab built around a real system: refueling (and defueling) the hydrogen tanks of a **2nd-generation Toyota Mirai** at an **SAE J2601 H70-T40** station. AME 310 Advanced Interactive Project, Aaron Tai, USC.

**Live app:** https://h2-refuel-lab-erh2q6yuqsqkkmkj6nefwg.streamlit.app/

## What it does

- **Animated control room.** A P&ID-style scene of the whole station replays every solved run. It shows the storage bank, the precooler with its fan, the control valve stem moving, flow particles in the pipes and hose, the inlet jet inside the cutaway tank, the gas temperature gradient and hot spot, heat leaving the wall, the relief valve, leaks, the vent stack and the car's data link. Under it sit gauges, a fuel gauge and live equations with this instant's numbers.
- **Real-gas physics.** Transient mass and energy balances for the gas, plus a two-layer tank wall (polymer liner and carbon shell). Ideal-gas and real-gas (CoolProp, NIST reference equation) hydrogen properties. Compressible choked or subsonic valve flow.
- **Click the diagram to change it.** Every part of the station drawing is clickable: change the precooler temperature, valve trim, injector, relief valve, controller, vehicle or gas model, or break a part to inject a fault. The sidebar stays in sync.
- **Built-in guidance.** A first-visit guide, a "What this shows / Try this" line on every tab, help text on every setting, and a Help tab with a glossary.
- **Hardware choices.** Three control-valve trims (linear, equal-percentage, quick-opening), five tank injectors (axial, narrow jet, tilted, multi-hole, diffuser) with jet-Reynolds-number mixing and thermal stratification, and an optional pressure relief valve.
- **Controllers.** Manual valve, fixed J2601-style pressure ramp, and an adaptive model-predictive temperature controller with a fallback ramp when the car's data link drops.
- **Eight faults with predict-then-compare.** Precooler failure, supply pressure drop, valve failed open, emergency stop, temperature-sensor drift, leak at the tank fitting, clogged inlet filter, and lost vehicle communication.
- **Ten missions** scored on engineering criteria: time, hottest gas, energy, leak losses.
- **Analysis tabs.**
  - Equations: every model equation evaluated live.
  - Time plots and P–v, T–s and P–T diagrams.
  - Operating map with configurable limits.
  - Strategy lab with a 64-fill design sweep and Pareto front.
  - Real-gas vs. ideal-gas comparison.
  - Tank identification by recursive least squares.
  - Conservation residuals (about 1e-15) with a heat-flow Sankey diagram.
  - Validation and references.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Tests: `python -m pytest -q test_h2lab.py`

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit interface |
| `h2lab/model.py` | Governing equations, valve, injector, faults, controllers, solver |
| `h2lab/eos.py` | Ideal-gas and real-gas (CoolProp) hydrogen properties |
| `h2lab/vehicles.py` | Mirai tank and station data, J2601 limits |
| `h2lab/control_room.py` | Animated, clickable control room (HTML/SVG/JS) |
| `h2lab/component/index.html` | Small bridge that sends diagram clicks back to the app |
| `h2lab/plots.py` | Plotly figures |
| `h2lab/missions.py` | Mission definitions and scoring |
| `h2lab/sysid.py` | Recursive-least-squares tank identification |
| `h2lab/optimize.py` | Design sweep and Pareto front |
| `h2lab/validation.py` | Validation cases |
| `test_h2lab.py` | Regression tests |
