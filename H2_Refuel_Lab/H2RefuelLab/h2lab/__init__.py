"""H2 Refuel Lab: transient hydrogen refueling of a fuel-cell vehicle tank (AME 310).

Physics (no UI code):
    eos        - ideal-gas and real-gas (CoolProp, NIST-grade) hydrogen properties
    vehicles   - real vehicle and station presets (Toyota Mirai, Hyundai Nexo, custom tanks, SAE J2601 limits)
    model      - gas + wall energy balances, valve flow, chiller capacity, flow limit, controllers, faults, solver
    validation - conservation residuals and analytical checks
Engineering tools:
    sysid      - online tank-volume identification (recursive least squares)
    optimize   - ramp-rate x precooling sweeps and trade-offs
    missions   - mission definitions and scoring
UI support:
    plots      - Plotly figures
    control_room - animated HTML/SVG control-room component
"""
