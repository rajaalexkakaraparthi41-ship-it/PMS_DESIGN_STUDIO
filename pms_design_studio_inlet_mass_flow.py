import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="PMS Design Studio", page_icon="🛰️", layout="wide")

# -------------------- Thermodynamic and flow helpers --------------------
RU = 8314.462618  # J/(kmol K); molecular mass entered in g/mol gives J/(kg K)

def r_specific(mw_g_mol):
    return RU / mw_g_mol

def tank_volume(shape, diameter_mm, cylinder_length_mm=0.0):
    d = diameter_mm / 1000.0
    L = cylinder_length_mm / 1000.0
    if shape == "Sphere":
        return math.pi * d**3 / 6.0
    if shape == "Cylinder with hemispherical ends":
        return math.pi * d**2 * L / 4.0 + math.pi * d**3 / 6.0
    return math.pi * d**2 * L / 4.0

def darcy_factor(re, roughness_m, diameter_m):
    if not np.isfinite(re) or re <= 0:
        return np.nan
    if re < 2300:
        return 64.0 / re
    term = roughness_m / (3.7 * diameter_m) + 5.74 / (re ** 0.9)
    return 0.25 / (math.log10(term) ** 2)

def pipe_flow(p_bar, temp_k, Z, Rs, mu, mdot, diameter_mm, length_m,
              roughness_um, pressure_region="high"):
    """Pipe pressure-loss model selected by PMS pressure region.

    High-pressure sections: Darcy-Weisbach using inlet-state properties.
    Low-pressure sections: isothermal compressible Hagen-Poiseuille relation
    for laminar flow. If Re >= 2300, the laminar equation is not valid and
    the function transparently falls back to Darcy-Weisbach.
    """
    d = diameter_mm / 1000.0
    area = math.pi * d**2 / 4.0
    rho = p_bar * 1e5 / (Z * Rs * temp_k) if p_bar > 0 else 0.0
    velocity = mdot / (rho * area) if rho > 0 else 0.0
    # For circular pipe, Re = 4*m_dot/(pi*D*mu); equivalent to rho*v*D/mu.
    re = rho * velocity * d / mu if mu > 0 else np.nan
    f = darcy_factor(re, roughness_um * 1e-6, d)

    if length_m <= 0 or mdot <= 0 or p_bar <= 0:
        return {"rho": rho, "velocity": velocity, "re": re, "f": f,
                "dp_bar": 0.0, "area": area, "model": "No pipe loss (zero length/flow)",
                "outlet_pressure_bar": p_bar, "laminar_valid": bool(re < 2300)}

    if pressure_region == "low" and np.isfinite(re) and re < 2300:
        # p_in^2 - p_out^2 = 256*mu*L*m_dot*Z*Rs*T/(pi*D^4)
        p_in_pa = p_bar * 1e5
        term = (256.0 * mu * length_m * mdot * Z * Rs * temp_k /
                (math.pi * d**4))
        p_out_sq = p_in_pa**2 - term
        if p_out_sq <= 0:
            p_out_pa = 0.0
            dp_pa = p_in_pa
        else:
            p_out_pa = math.sqrt(p_out_sq)
            dp_pa = p_in_pa - p_out_pa
        dp_bar = dp_pa / 1e5
        model = "Compressible Poiseuille (isothermal, laminar)"
        p_out_bar = p_out_pa / 1e5
    else:
        # Darcy-Weisbach high-pressure model, or validity fallback for
        # low-pressure flow that is not laminar.
        dp_pa = (f * (length_m / d) * (rho * velocity**2 / 2.0)
                 if np.isfinite(f) else 0.0)
        dp_bar = max(0.0, dp_pa / 1e5)
        p_out_bar = max(0.0, p_bar - dp_bar)
        if pressure_region == "low" and np.isfinite(re) and re >= 2300:
            model = "Darcy-Weisbach fallback (Re >= 2300; Poiseuille invalid)"
        else:
            model = "Darcy-Weisbach"

    return {"rho": rho, "velocity": velocity, "re": re, "f": f,
            "dp_bar": max(0.0, dp_bar), "area": area,
            "model": model, "outlet_pressure_bar": p_out_bar,
            "laminar_valid": bool(np.isfinite(re) and re < 2300)}

def pipe_temperature_out(Tin, Tamb, U, OD_mm, length_m, mdot, cp):
    # Steady 1-D heat exchange approximation: T_out-Tamb=(T_in-Tamb)*exp(-UA/(m_dot*cp))
    if mdot <= 0 or cp <= 0 or U <= 0 or length_m <= 0:
        return Tin
    surface_area = math.pi * (OD_mm / 1000.0) * length_m
    NTU = U * surface_area / (mdot * cp)
    return Tamb + (Tin - Tamb) * math.exp(-NTU)

def component_temperature_out(Tin, pressure_drop_bar, mu_jt_K_bar):
    # Positive Joule-Thomson coefficient is defined here as cooling on pressure reduction.
    return Tin - mu_jt_K_bar * max(0.0, pressure_drop_bar)

def simulate_system(p):
    Rs = r_specific(p["mw"])
    pressure = p["tank_pressure"]
    temp = p["tank_temp"]
    records = []
    pipe_rows = []
    element_geometry = []

    def station(element, side, P, T):
        idx = len(records) + 1
        records.append({
            "Sensor ID": f"PT/TT-{idx:03d}",
            "Element": element,
            "Sensor position": side,
            "Pressure (bar abs)": P,
            "Temperature (K)": T,
            "Temperature (°C)": T - 273.15,
            "Density (kg/m³)": P * 1e5 / (p["Z"] * Rs * T) if P > 0 and T > 0 else 0.0,
            "Mass flow (mg/s)": p["mdot"] * 1e6,
            "Mass flow (kg/s)": p["mdot"]
        })

    def add_pipe(name, length, index):
        nonlocal pressure, temp
        pin, tin = pressure, temp
        station(name, "Inlet", pin, tin)
        # Tubes 1-2 are upstream of the pressure regulator (high-pressure region).
        # Tubes 3-6 are downstream (low-pressure region).
        pressure_region = "high" if index <= 3 else "low"
        result = pipe_flow(pin, tin, p["Z"], Rs, p["mu"], p["mdot"],
                           p["tube_id"], length, p["roughness"], pressure_region)
        pressure = result["outlet_pressure_bar"]
        temp = pipe_temperature_out(tin, p["ambient"], p["U"], p["tube_od"],
                                    length, p["mdot"], p["cp"])
        station(name, "Outlet", pressure, temp)
        pipe_rows.append({
            "Tube": name, "Length (m)": length, "Inlet pressure (bar)": pin,
            "Outlet pressure (bar)": pressure, "Pressure drop (bar)": pin-pressure,
            "Inlet temperature (K)": tin, "Outlet temperature (K)": temp,
            "Temperature change (K)": temp-tin, "Inlet density (kg/m³)": result["rho"],
            "Velocity (m/s)": result["velocity"], "Reynolds number": result["re"],
            "Darcy friction factor": result["f"], "Pressure-loss model": result["model"]
        })
        element_geometry.append((name, "tube", index))
        return result

    def add_restriction(name, kind, drop, jt, index):
        nonlocal pressure, temp
        pin, tin = pressure, temp
        station(name, "Inlet", pin, tin)
        actual_drop = min(max(0.0, drop), max(0.0, pin))
        pressure = max(0.0, pin - actual_drop)
        temp = component_temperature_out(tin, actual_drop, jt)
        station(name, "Outlet", pressure, temp)
        element_geometry.append((name, kind, index))
        return actual_drop

    # Tank has an inlet/outlet sensor pair for completeness; outlet feeds Tube 1.
    station("Storage tank", "Inlet", pressure, temp)
    station("Storage tank", "Outlet", pressure, temp)
    element_geometry.append(("Storage tank", "tank", 0))

    # Six tube sections and components in the architecture supplied by the user.
    add_pipe("SS tube 1", p["lengths"][0], 1)
    add_restriction("Filter", "filter", p["filter_dp"], p["jt_filter"], 2)
    add_pipe("SS tube 2", p["lengths"][1], 3)

    # Regulator outlet is controlled by the setpoint, limited by available inlet pressure.
    pin, tin = pressure, temp
    station("Pressure regulator", "Inlet", pin, tin)
    pressure = min(pin, p["regulator_set"])
    regulator_drop = pin - pressure
    temp = component_temperature_out(tin, regulator_drop, p["jt_regulator"])
    station("Pressure regulator", "Outlet", pressure, temp)
    element_geometry.append(("Pressure regulator", "regulator", 4))

    add_pipe("SS tube 3", p["lengths"][2], 5)

    # K-based valve loss evaluated using local inlet density and tube velocity.
    def valve_pressure_drop(K):
        rho = pressure * 1e5 / (p["Z"] * Rs * temp) if pressure > 0 else 0.0
        area = math.pi * (p["tube_id"]/1000.0)**2 / 4.0
        velocity = p["mdot"] / (rho * area) if rho > 0 else 0.0
        return K * (0.5 * rho * velocity**2) / 1e5

    iso_drop = valve_pressure_drop(p["k_iso"])
    add_restriction("Isolation valve", "valve", iso_drop, p["jt_iso"], 6)
    add_pipe("SS tube 4", p["lengths"][3], 7)
    add_restriction("Mass flow controller", "mfc", p["mfc_dp"], p["jt_mfc"], 8)
    add_pipe("SS tube 5", p["lengths"][4], 9)
    sol_drop = valve_pressure_drop(p["k_sol"])
    add_restriction("Fast-acting solenoid valve", "valve", sol_drop, p["jt_solenoid"], 10)
    add_pipe("SS tube 6", p["lengths"][5], 11)

    # Pressure/temperature measurement device is a measurement station; no artificial loss assigned.
    station("Pressure measurement device", "Inlet", pressure, temp)
    station("Pressure measurement device", "Outlet", pressure, temp)
    element_geometry.append(("Pressure measurement device", "instrument", 12))
    station("Thruster inlet", "Inlet", pressure, temp)

    return pd.DataFrame(records), pd.DataFrame(pipe_rows), element_geometry, {
        "Rs": Rs, "regulator_drop": regulator_drop, "filter_drop": p["filter_dp"],
        "isolation_drop": iso_drop, "mfc_drop": p["mfc_dp"], "solenoid_drop": sol_drop
    }


def solve_mass_flow_from_pressure_boundary(base_params, target_pressure_bar):
    """Solve steady mass flow so calculated thruster inlet pressure matches target."""
    if target_pressure_bar <= 0:
        raise ValueError("Thruster inlet target pressure must be greater than zero.")

    def residual(mdot):
        trial = dict(base_params)
        trial["mdot"] = mdot
        stations = simulate_system(trial)[0]
        return float(stations.iloc[-1]["Pressure (bar abs)"]) - target_pressure_bar

    low = 0.0
    f_low = residual(low)
    if f_low < 0:
        raise ValueError(
            "Target pressure exceeds the zero-flow pressure available after the "
            "entered fixed filter/MFC pressure drops. Check the regulator setpoint "
            "and component pressure-drop inputs."
        )

    high = 1e-9
    f_high = residual(high)
    max_search = 0.1  # kg/s; numerical search ceiling, not a hardware limit
    while f_high > 0 and high < max_search:
        high *= 2.0
        f_high = residual(high)

    if f_high > 0:
        raise ValueError(
            "Target pressure could not be reached within the numerical flow-search "
            "range. Check the target pressure and feed-system dimensions."
        )

    for _ in range(90):
        mid = 0.5 * (low + high)
        f_mid = residual(mid)
        if f_mid > 0:
            low = mid
        else:
            high = mid
        if high - low < max(1e-12, mid * 1e-8):
            break
    return 0.5 * (low + high)


def make_line(title, x, y, x_title, y_title):
    fig = px.line(pd.DataFrame({"x": x, "y": y}), x="x", y="y", markers=True, title=title)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_title=x_title, yaxis_title=y_title)
    return fig


def build_cad_assembly(sensor_df, tank_d_mm, tube_od_mm, lengths_m,
                      tank_shape="Sphere", cyl_length_mm=0.0):
    """
    Build a dimension-scaled CAD-style solid assembly using triangulated surfaces.
    Dimensions are in mm. Component internals and vendor-specific details are
    simplified; this is an assembly visualization, not a manufacturing CAD model.
    """
    fig = go.Figure()
    tube_r = max(tube_od_mm / 2.0, 1.0)
    tank_r = max(tank_d_mm / 2.0, 10.0)
    component_r = max(3.5 * tube_r, 10.0)
    meshes = []

    def add_mesh(name, x, y, z, ii, jj, kk, color, opacity=1.0):
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z, i=ii, j=jj, k=kk, color=color,
            opacity=opacity, name=name, flatshading=True,
            hovertemplate=f"{name}<extra></extra>"
        ))

    def cylinder_between(name, p0, p1, radius, color, n=24):
        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)
        axis = p1 - p0
        length = np.linalg.norm(axis)
        if length <= 1e-9:
            return
        axis = axis / length
        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(axis, ref)) > 0.92:
            ref = np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, ref); u /= np.linalg.norm(u)
        v = np.cross(axis, u); v /= np.linalg.norm(v)
        verts = []
        for center in (p0, p1):
            for q in range(n):
                ang = 2 * math.pi * q / n
                pt = center + radius * (math.cos(ang) * u + math.sin(ang) * v)
                verts.append(pt)
        verts.extend([p0, p1])
        x, y, z = np.array(verts).T
        ii, jj, kk = [], [], []
        for q in range(n):
            q2 = (q + 1) % n
            ii.extend([q, q2, q, n+q])
            jj.extend([q2, n+q2, n+q, n+q2])
            kk.extend([n+q2, n+q, q2, 2*n+1])
        for q in range(1, n-1):
            ii.extend([2*n, 2*n+1]); jj.extend([q, n+q]); kk.extend([q+1, n+q+1])
        add_mesh(name, x, y, z, ii, jj, kk, color)

    def sphere(name, center, radius, color, nlat=16, nlon=32):
        cx, cy, cz = center
        verts = []
        for a in range(nlat + 1):
            phi = math.pi * a / nlat
            for b in range(nlon):
                theta = 2 * math.pi * b / nlon
                verts.append((cx + radius*math.sin(phi)*math.cos(theta),
                              cy + radius*math.sin(phi)*math.sin(theta),
                              cz + radius*math.cos(phi)))
        arr = np.array(verts)
        ii, jj, kk = [], [], []
        for a in range(nlat):
            for b in range(nlon):
                q = a*nlon+b
                qn = a*nlon+(b+1)%nlon
                r = (a+1)*nlon+b
                rn = (a+1)*nlon+(b+1)%nlon
                ii.extend([q, qn]); jj.extend([r, r]); kk.extend([rn, rn])
        add_mesh(name, arr[:,0], arr[:,1], arr[:,2], ii, jj, kk, color)

    def box(name, center, dims, color):
        cx, cy, cz = center
        dx, dy, dz = [v/2 for v in dims]
        verts = [(cx+sx*dx, cy+sy*dy, cz+sz*dz)
                 for sx,sy,sz in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                                  (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
        faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
                 (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        arr=np.array(verts)
        add_mesh(name, arr[:,0],arr[:,1],arr[:,2],
                 [f[0] for f in faces],[f[1] for f in faces],[f[2] for f in faces],color)

    # Component lengths are visualization defaults in mm, not vendor dimensions.
    dims = {
        "filter": 55.0, "regulator": 75.0, "isolation": 48.0,
        "mfc": 72.0, "solenoid": 48.0, "sensor": 55.0, "thruster": 90.0
    }
    x = tank_r
    centers = {}
    tube_spans = {}

    # Tank body: spherical or cylindrical vessel, with neck and outlet boss.
    if tank_shape == "Sphere":
        sphere("Spherical pressure vessel", (0,0,0), tank_r, "#9aa7b2")
        tank_right = tank_r
    else:
        cyl_len = max(float(cyl_length_mm), tank_d_mm*0.5)
        half = cyl_len/2
        cylinder_between("Cylindrical pressure vessel", (-half,0,0), (half,0,0),
                         tank_r, "#9aa7b2", n=36)
        sphere("Tank left end cap", (-half,0,0), tank_r, "#9aa7b2")
        sphere("Tank right end cap", (half,0,0), tank_r, "#9aa7b2")
        tank_right = half + tank_r if tank_shape == "Cylinder with hemispherical ends" else half
    cylinder_between("Tank outlet boss", (tank_right-2,0,0), (tank_right+18,0,0),
                     max(tube_r*1.8, 5), "#6e7d89")
    x = tank_right + 18

    # Inline parts and tube runs, preserving the requested PMS order.
    sequence = [
        ("SS tube 1", "tube", lengths_m[0]*1000, None),
        ("Filter", "filter", dims["filter"], "filter"),
        ("SS tube 2", "tube", lengths_m[1]*1000, None),
        ("Pressure regulator", "regulator", dims["regulator"], "regulator"),
        ("SS tube 3", "tube", lengths_m[2]*1000, None),
        ("Isolation valve", "isolation", dims["isolation"], "isolation"),
        ("SS tube 4", "tube", lengths_m[3]*1000, None),
        ("Mass flow controller", "mfc", dims["mfc"], "mfc"),
        ("SS tube 5", "tube", lengths_m[4]*1000, None),
        ("Fast-acting solenoid valve", "solenoid", dims["solenoid"], "solenoid"),
        ("SS tube 6", "tube", lengths_m[5]*1000, None),
        ("Pressure measurement device", "sensor", dims["sensor"], "sensor"),
        ("Thruster", "thruster", dims["thruster"], "thruster")
    ]

    # Record component center positions and tube endpoints.
    for name, kind, length, key in sequence:
        if kind == "tube":
            x0, x1 = x, x + max(length, 1.0)
            tube_spans[name] = (x0, x1)
            cylinder_between(name, (x0,0,0), (x1,0,0), tube_r, "#c4cbd1", n=16)
            # tube end ferrules
            for xp in (x0, x1):
                cylinder_between(f"{name} ferrule", (xp-2,0,0), (xp+2,0,0),
                                 tube_r*1.45, "#778692", n=20)
            x = x1
        else:
            L = length
            center = x + L/2
            centers[name] = (center, 0.0, 0.0)
            body_r = component_r
            if kind == "filter":
                cylinder_between("Filter housing", (x,0,0), (x+L,0,0), body_r, "#d2a45e")
                for xp in (x+8, x+L-8):
                    cylinder_between("Filter end cap", (xp-3,0,0), (xp+3,0,0), body_r*1.18, "#9a7745")
                cylinder_between("Filter service cap", (center,0,body_r*0.7), (center,0,body_r*1.65), body_r*0.35, "#9a7745")
            elif kind == "regulator":
                cylinder_between("Regulator main body", (x,0,0), (x+L,0,0), body_r, "#5b91b8")
                cylinder_between("Regulator bonnet", (center,0,body_r*0.65), (center,0,body_r*2.0), body_r*0.48, "#47799d")
                cylinder_between("Regulator adjustment cap", (center,0,body_r*1.9), (center,0,body_r*2.3), body_r*0.58, "#354f63")
            elif kind == "isolation":
                cylinder_between("Isolation valve body", (x,0,0), (x+L,0,0), body_r, "#65a17a")
                cylinder_between("Isolation valve stem", (center,0,body_r*0.6), (center,0,body_r*2.0), body_r*0.22, "#4c755b")
                box("Isolation valve handle", (center,0,body_r*2.15), (L*0.8, body_r*0.35, body_r*0.35), "#3d634b")
            elif kind == "mfc":
                box("MFC electronics enclosure", (center,0,0), (L, body_r*2.0, body_r*1.65), "#6b8fb4")
                cylinder_between("MFC inlet port", (x-8,0,0), (x+5,0,0), tube_r*1.7, "#506c89")
                cylinder_between("MFC outlet port", (x+L-5,0,0), (x+L+8,0,0), tube_r*1.7, "#506c89")
                box("MFC display", (center, -body_r*1.02, body_r*0.25), (L*0.38, 2, body_r*0.55), "#253746")
            elif kind == "solenoid":
                cylinder_between("Solenoid valve body", (x,0,0), (x+L,0,0), body_r, "#b87575")
                cylinder_between("Solenoid coil", (center,0,body_r*0.55), (center,0,body_r*2.0), body_r*0.62, "#8e5555")
                cylinder_between("Solenoid top cap", (center,0,body_r*1.9), (center,0,body_r*2.25), body_r*0.7, "#654343")
            elif kind == "sensor":
                cylinder_between("Pressure sensor manifold", (x,0,0), (x+L,0,0), body_r*0.65, "#9a9a9a")
                cylinder_between("Pressure transducer", (center,0,body_r*0.35), (center,0,body_r*1.75), body_r*0.38, "#747f87")
                cylinder_between("Instrument connector", (center,0,body_r*1.65), (center,0,body_r*2.0), body_r*0.22, "#59636b")
            elif kind == "thruster":
                cylinder_between("Thruster mounting section", (x,0,0), (x+L*0.35,0,0), body_r*0.75, "#8a9aa6")
                # converging/diverging nozzle-like CAD surface approximated by stepped cylinders
                cylinder_between("Thruster chamber", (x+L*0.25,0,0), (x+L*0.65,0,0), body_r*0.55, "#b17c55")
                cylinder_between("Thruster nozzle", (x+L*0.6,0,0), (x+L,0,0), body_r*0.22, "#c18b5e")
                cylinder_between("Thruster flange", (x-4,0,0), (x+5,0,0), body_r*0.95, "#657581")
            x += L

    # Sensor station coordinates at both ends of every tube/component.
    sensor_xyz = []
    component_x = {
        "Storage tank": (0.0, 0.0, 0.0),
        "Filter": centers.get("Filter"),
        "Pressure regulator": centers.get("Pressure regulator"),
        "Isolation valve": centers.get("Isolation valve"),
        "Mass flow controller": centers.get("Mass flow controller"),
        "Fast-acting solenoid valve": centers.get("Fast-acting solenoid valve"),
        "Pressure measurement device": centers.get("Pressure measurement device"),
        "Thruster inlet": centers.get("Thruster")
    }
    for _, row in sensor_df.iterrows():
        element = row["Element"]
        pos = row["Sensor position"]
        if element.startswith("SS tube"):
            x0, x1 = tube_spans.get(element, (0.0, 0.0))
            xp = x0 + 3 if pos == "Inlet" else x1 - 3
            yp, zp = tube_r*1.9, tube_r*1.7
        elif element == "Storage tank":
            xp = -tank_r*0.25 if pos == "Inlet" else tank_right+18
            yp, zp = -tank_r*0.35, tank_r*0.35
        else:
            c = component_x.get(element) or (0,0,0)
            xp = c[0] - 8 if pos == "Inlet" else c[0] + 8
            yp, zp = -component_r*1.55, component_r*1.35
        sensor_xyz.append((xp, yp, zp, row))
    if sensor_xyz:
        fig.add_trace(go.Scatter3d(
            x=[v[0] for v in sensor_xyz], y=[v[1] for v in sensor_xyz],
            z=[v[2] for v in sensor_xyz], mode="markers",
            marker=dict(size=5, color="#e53935", symbol="circle",
                        line=dict(color="white", width=1)),
            text=[f'{v[3]["Sensor ID"]}<br>{v[3]["Element"]} — {v[3]["Sensor position"]}'
                  f'<br>P = {v[3]["Pressure (bar abs)"]:.5f} bar abs'
                  f'<br>T = {v[3]["Temperature (K)"]:.3f} K'
                  f'<br>T = {v[3]["Temperature (°C)"]:.2f} °C'
                  f'<br>Mass flow = {v[3]["Mass flow (mg/s)"]:.4f} mg/s'
                  for v in sensor_xyz],
            hovertemplate="%{text}<extra></extra>", name="Calculated P/T sensors"
        ))
        # Green diamonds: virtual mass-flow-meter stations colocated with P/T stations.
        fig.add_trace(go.Scatter3d(
            x=[v[0] for v in sensor_xyz],
            y=[v[1] - tube_r*0.75 for v in sensor_xyz],
            z=[v[2] for v in sensor_xyz],
            mode="markers",
            marker=dict(size=5, color="#16a34a", symbol="diamond",
                        line=dict(color="white", width=1)),
            text=[
                f'MFM station — {v[3]["Sensor ID"]}<br>{v[3]["Element"]} — {v[3]["Sensor position"]}'
                f'<br>Mass flow = {v[3]["Mass flow (mg/s)"]:.4f} mg/s'
                f'<br>Mass flow = {v[3]["Mass flow (kg/s)"]:.8e} kg/s'
                for v in sensor_xyz
            ],
            hovertemplate="%{text}<extra></extra>",
            name="Calculated mass-flow-meter stations"
        ))

    # Labels for solid components.
    label_names = ["Storage tank", "Filter", "Pressure regulator", "Isolation valve",
                   "Mass flow controller", "Fast-acting solenoid valve",
                   "Pressure measurement device", "Thruster inlet"]
    label_coords = [component_x.get(n) or centers.get("Thruster") or (x, 0.0, 0.0) for n in label_names]
    fig.add_trace(go.Scatter3d(
        x=[c[0] for c in label_coords],
        y=[c[1] for c in label_coords],
        z=[c[2] + (tank_r*1.15 if i == 0 else component_r*2.6) for i,c in enumerate(label_coords)],
        mode="text", text=label_names, textposition="top center",
        name="Component labels", hoverinfo="skip"
    ))
    fig.update_layout(
        title="PMS CAD-style solid assembly with calculated P/T sensor stations",
        height=780, margin=dict(l=0,r=0,t=55,b=0),
        scene=dict(
            xaxis_title="Assembly length (mm)",
            yaxis_title="Offset (mm)",
            zaxis_title="Height (mm)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.7,y=1.8,z=1.25))
        ),
        legend=dict(orientation="h", y=1.02)
    )
    return fig


# -------------------- UI --------------------
st.title("🛰️ PMS Design Studio")
st.caption("Interactive propellant management system calculator and sensor visualizer")
st.success("Live calculations enabled: input changes refresh the model, sensor readings, 3D schematic and graphs.")

with st.sidebar:
    st.header("A. Design inputs")
    gas = st.selectbox("Propellant", ["Argon", "Xenon", "Custom"])
    presets = {"Argon": (39.948, 2.23e-5, 520.3), "Xenon": (131.293, 2.28e-5, 158.3),
               "Custom": (39.948, 2.23e-5, 520.3)}
    mw0, mu0, cp0 = presets[gas]

    st.subheader("1. Gas properties")
    mw = st.number_input("Molecular mass (g/mol)", min_value=0.001, value=float(mw0), format="%.5f")
    Z = st.number_input("Compressibility factor Z", min_value=0.001, value=0.93, format="%.5f")
    T_tank = st.number_input("Tank gas temperature (K)", min_value=1.0, value=300.0)
    mu = st.number_input("Dynamic viscosity (Pa·s)", min_value=1e-9, value=float(mu0), format="%.8f")
    cp = st.number_input("Specific heat Cp (J/kg·K)", min_value=1.0, value=float(cp0))
    st.caption("For final design, use gas properties at the relevant local pressure and temperature. Z, viscosity and Cp can vary along the system.")

    st.subheader("2. Storage tank")
    shape = st.selectbox("Tank geometry", ["Sphere", "Cylinder with hemispherical ends", "Cylinder with flat ends"])
    tank_d = st.number_input("Tank internal diameter (mm)", min_value=1.0, value=340.0)
    cyl_L = 0.0
    if shape != "Sphere":
        cyl_L = st.number_input("Straight cylindrical length (mm)", min_value=1.0, value=500.0)
    gas_mass = st.number_input("Stored gas mass (kg)", min_value=0.001, value=5.0)

    st.subheader("3. Stainless-steel tube")
    tube_id = st.number_input("Tube ID (mm)", min_value=0.1, value=4.0)
    tube_od = st.number_input("Tube OD (mm)", min_value=0.2, value=6.0)
    roughness = st.number_input("Internal roughness (µm)", min_value=0.0, value=1.5)
    st.caption("Tube OD is also used to estimate external heat-transfer area.")

    st.subheader("4. Individual tube lengths")
    lengths = []
    defaults = [0.30, 0.25, 0.30, 0.35, 0.35, 0.45]
    for i in range(6):
        lengths.append(st.number_input(f"Tube section {i+1} length (m)", min_value=0.0,
                                       value=defaults[i], key=f"tube_length_sensor_{i+1}"))

    st.subheader("5. Operating conditions")
    flow_mg_s = st.number_input(
        "Inlet mass flow rate (mg/s)", min_value=0.001, value=10.0,
        help="Enter the required propellant mass-flow rate entering the PMS."
    )
    mdot = flow_mg_s * 1e-6

    st.subheader("6. Thermal model inputs")
    ambient_T = st.number_input("Ambient / surrounding temperature (K)", min_value=1.0, value=293.15)
    U = st.number_input("Overall tube heat-transfer coefficient U (W/m²·K)", min_value=0.0, value=5.0)
    st.caption("U is an estimated or measured overall coefficient. Set U = 0 for an adiabatic tube approximation.")
    jt_regulator = st.number_input("Regulator Joule–Thomson coefficient (K/bar)", value=0.0, format="%.5f")
    jt_filter = st.number_input("Filter Joule–Thomson coefficient (K/bar)", value=0.0, format="%.5f")
    jt_iso = st.number_input("Isolation valve Joule–Thomson coefficient (K/bar)", value=0.0, format="%.5f")
    jt_mfc = st.number_input("MFC Joule–Thomson coefficient (K/bar)", value=0.0, format="%.5f")
    jt_solenoid = st.number_input("Solenoid valve Joule–Thomson coefficient (K/bar)", value=0.0, format="%.5f")
    st.caption("Positive coefficient is treated as cooling per bar of pressure reduction. Enter manufacturer/property data; zero means no JT temperature change is modelled.")

    st.subheader("7. Component specifications")
    filter_dp = st.number_input("Filter pressure drop at selected flow (bar)", min_value=0.0, value=0.05)
    regulator_set = st.number_input("Regulator outlet setpoint (bar abs)", min_value=0.001, value=5.0)
    k_iso = st.number_input("Isolation valve loss coefficient K", min_value=0.0, value=0.5)
    mfc_dp = st.number_input("MFC pressure drop at selected flow (bar)", min_value=0.0, value=0.10)
    k_sol = st.number_input("Solenoid valve loss coefficient K", min_value=0.0, value=1.0)
    sensor_range = st.number_input("Pressure sensor full-scale range (bar)", min_value=0.001, value=200.0)

# -------------------- Validation and calculations --------------------
if tube_od <= tube_id:
    st.error("Tube OD must be greater than tube ID.")
    st.stop()
if sum(lengths) <= 0:
    st.error("At least one tube section must have positive length.")
    st.stop()
if mdot <= 0 or cp <= 0 or mu <= 0 or Z <= 0:
    st.error("Inlet mass flow, Cp, viscosity and Z must be positive.")
    st.stop()

volume = tank_volume(shape, tank_d, cyl_L)
if volume <= 0:
    st.error("Tank volume is invalid.")
    st.stop()
Rs = r_specific(mw)
rho_tank = gas_mass / volume
p_tank = Z * rho_tank * Rs * T_tank / 1e5

params = {
    "mw": mw, "Z": Z, "T": T_tank, "mu": mu, "cp": cp, "mdot": mdot,
    "tube_id": tube_id, "tube_od": tube_od, "roughness": roughness,
    "lengths": lengths, "filter_dp": filter_dp, "regulator_set": regulator_set,
    "k_iso": k_iso, "mfc_dp": mfc_dp, "k_sol": k_sol,
    "tank_pressure": p_tank, "tank_temp": T_tank, "ambient": ambient_T, "U": U,
    "jt_regulator": jt_regulator, "jt_filter": jt_filter, "jt_iso": jt_iso,
    "jt_mfc": jt_mfc, "jt_solenoid": jt_solenoid
}
# Mass flow is a user-specified inlet boundary condition.
# Thruster-inlet pressure is calculated from the complete PMS pressure-loss model.
sensor_df, tube_df, geometry, component_losses = simulate_system(params)
p_thruster = float(sensor_df.iloc[-1]["Pressure (bar abs)"])
t_thruster = float(sensor_df.iloc[-1]["Temperature (K)"])
rho_thruster = float(sensor_df.iloc[-1]["Density (kg/m³)"])

# -------------------- Main tabs --------------------
tab_3d, tab_sensors, tab_graphs, tab_results, tab_inputs, tab_eq = st.tabs([
    "🧊 3D PMS STRUCTURE", "🌡️ SENSOR READINGS", "📈 LIVE GRAPHS",
    "📊 CALCULATED RESULTS", "📋 INPUT CHECKLIST", "🧮 EQUATIONS & ASSUMPTIONS"
])

with tab_3d:
    st.subheader("Assembled 3D CAD-style PMS model with inlet/outlet P/T sensors")
    st.caption("Solid 3D component bodies are assembled in the requested flow order. Where a detailed product model is unavailable, a simplified solid housing or rectangular enclosure is used. Red markers show calculated pressure/temperature sensor stations. Rotate, zoom and hover to inspect the assembly and sensor values.")
    st.plotly_chart(build_cad_assembly(sensor_df, tank_d, tube_od, lengths, shape, cyl_L), use_container_width=True)
    st.warning("This is a CAD-style solid assembly made from triangulated geometric primitives, with rectangular solid housings used for components that do not have detailed product geometry. Tank diameter, tube OD and individual tube lengths drive the displayed geometry. Component body dimensions and port locations are illustrative placeholders because manufacturer CAD drawings were not supplied. It is not a native parametric STEP assembly and must not be used for manufacturing or fit checks.")

with tab_sensors:
    st.subheader("Calculated P/T and mass-flow-meter readings")
    st.caption("Each inlet/outlet station displays calculated pressure, temperature and mass flow. The mass-flow value is the same at every station because this model assumes steady, single-path flow with no leaks, branches or accumulation; these are virtual readings, not connected hardware sensors.")
    st.dataframe(sensor_df.style.format({
        "Pressure (bar abs)": "{:.6f}",
        "Temperature (K)": "{:.3f}",
        "Temperature (°C)": "{:.2f}",
        "Density (kg/m³)": "{:.5f}",
        "Mass flow (mg/s)": "{:.4f}",
        "Mass flow (kg/s)": "{:.8e}"
    }), use_container_width=True, hide_index=True)
    st.subheader("Pressure and temperature drop by tube section")
    st.caption("High-pressure tubes 1–2: Darcy–Weisbach. Low-pressure tubes 3–6: compressible Poiseuille for Re < 2300; otherwise Darcy–Weisbach fallback.")
    st.dataframe(tube_df.style.format(precision=6), use_container_width=True, hide_index=True)
    st.subheader("Pressure and temperature drop across components")
    comp_rows = []
    for element in ["Filter", "Pressure regulator", "Isolation valve", "Mass flow controller", "Fast-acting solenoid valve"]:
        group = sensor_df[sensor_df["Element"] == element]
        if len(group) == 2:
            pin = float(group.iloc[0]["Pressure (bar abs)"])
            pout = float(group.iloc[1]["Pressure (bar abs)"])
            tin = float(group.iloc[0]["Temperature (K)"])
            tout = float(group.iloc[1]["Temperature (K)"])
            comp_rows.append({"Component": element, "Pressure drop (bar)": pin-pout,
                              "Temperature change (K)": tout-tin,
                              "Inlet P (bar abs)": pin, "Outlet P (bar abs)": pout,
                              "Inlet T (K)": tin, "Outlet T (K)": tout})
    st.dataframe(pd.DataFrame(comp_rows).style.format(precision=6), use_container_width=True, hide_index=True)
    st.download_button("Download P/T and mass-flow-meter readings (CSV)",
                       sensor_df.to_csv(index=False).encode("utf-8"),
                       "pms_sensor_readings.csv", "text/csv")

with tab_graphs:
    st.subheader("Live parametric graphs")
    st.caption(
        "All 12 graphs update automatically when sidebar inputs change. Mass-flow sweeps are centred on the specified inlet operating flow. "
        "Graphs 6 and 8 use the complete six-tube network, not Tube 1 alone."
    )
    Rs = r_specific(mw)

    # 1. Tank pressure vs gas density at fixed tank temperature and Z.
    x1 = np.linspace(max(0.01, p_tank*0.4), p_tank*1.6, 30)
    y1 = [x*1e5/(Z*Rs*T_tank) for x in x1]

    # 2. Temperature vs pressure at fixed tank density.
    x2 = np.linspace(T_tank*0.7, T_tank*1.3, 30)
    y2 = [Z*rho_tank*Rs*x/1e5 for x in x2]

    # 3. Total tube length sweep, preserving relative segment proportions.
    total_L = sum(lengths)
    x3 = np.linspace(max(0.01, total_L*0.2), total_L*2, 25)
    y3 = []
    for val in x3:
        scale = val/total_L if total_L > 0 else 1.0
        pp = dict(params)
        pp["lengths"] = [q*scale for q in lengths]
        y3.append(float(simulate_system(pp)[1]["Pressure drop (bar)"].sum()))

    # 4. Tube internal diameter sweep.
    x4 = np.linspace(max(0.2, tube_id*0.6), tube_id*1.8, 25)
    y4 = []
    for val in x4:
        pp = dict(params)
        pp["tube_id"] = val
        y4.append(float(simulate_system(pp)[1]["Pressure drop (bar)"].sum()))

    # 5. Mass flow vs total pressure drop across all six tubes.
    x5 = np.linspace(max(0.01, max(flow_mg_s, 0.001)*0.2), max(flow_mg_s, 0.001)*2, 25)
    y5 = []
    for val in x5:
        pp = dict(params)
        pp["mdot"] = val*1e-6
        y5.append(float(simulate_system(pp)[1]["Pressure drop (bar)"].sum()))

    # 6. Average velocity through all six tubes vs total tube pressure drop.
    # The same mass flow passes through the series network; local velocity
    # changes with local density. Average velocity is the arithmetic mean
    # of the six calculated tube inlet velocities.
    x6_velocity = []
    y6_total_dp = []
    for val in x5:
        pp = dict(params)
        pp["mdot"] = val*1e-6
        _, swept_tubes, _, _ = simulate_system(pp)
        avg_velocity = float(swept_tubes["Velocity (m/s)"].replace(
            [np.inf, -np.inf], np.nan
        ).dropna().mean()) if not swept_tubes.empty else 0.0
        total_dp = float(swept_tubes["Pressure drop (bar)"].sum())
        x6_velocity.append(avg_velocity)
        y6_total_dp.append(total_dp)

    # 7. Tank pressure sweep vs resulting thruster inlet pressure.
    x7 = np.linspace(max(0.01, p_tank*0.3), p_tank*1.8, 25)
    y7 = []
    for val in x7:
        pp = dict(params)
        pp["tank_pressure"] = val
        y7.append(float(simulate_system(pp)[0].iloc[-1]["Pressure (bar abs)"]))

    # 8. Mass flow vs average velocity across the complete six-tube network.
    x8 = x5
    y8 = x6_velocity

    # 9 and 10. Detailed sensor-station pressure and temperature profiles.
    sensor_labels = sensor_df["Sensor ID"].tolist()

    # 11 and 12. Component/tube position distributions along the PMS flow path.
    # Use the mean of each element's inlet and outlet station values to give
    # one representative plotted value per element.
    flow_order = [
        "Storage tank", "SS tube 1", "Filter", "SS tube 2",
        "Pressure regulator", "SS tube 3", "Isolation valve", "SS tube 4",
        "Mass flow controller", "SS tube 5", "Fast-acting solenoid valve",
        "SS tube 6", "Pressure measurement device", "Thruster inlet"
    ]
    component_summary = (
        sensor_df.groupby("Element", sort=False)
        .agg({
            "Pressure (bar abs)": "mean",
            "Density (kg/m³)": "mean"
        })
    )
    component_labels = [name for name in flow_order if name in component_summary.index]
    component_pressure = [
        float(component_summary.loc[name, "Pressure (bar abs)"])
        for name in component_labels
    ]
    component_density = [
        float(component_summary.loc[name, "Density (kg/m³)"])
        for name in component_labels
    ]

    figs = [
        make_line("1. Tank pressure vs gas density", x1, y1,
                  "Tank pressure (bar abs)", "Density (kg/m³)"),
        make_line("2. Temperature vs pressure at fixed density", x2, y2,
                  "Temperature (K)", "Pressure (bar abs)"),
        make_line("3. Total tube length vs total tube pressure drop", x3, y3,
                  "Total tube length (m)", "Pressure drop across all tubes (bar)"),
        make_line("4. Tube ID vs total tube pressure drop", x4, y4,
                  "Tube ID (mm)", "Pressure drop across all tubes (bar)"),
        make_line("5. Mass flow vs total tube pressure drop", x5, y5,
                  "Mass flow (mg/s)", "Pressure drop across all tubes (bar)"),
        make_line("6. Average tube velocity vs total tube pressure drop",
                  x6_velocity, y6_total_dp,
                  "Average velocity across six tubes (m/s)",
                  "Total tube pressure drop (bar)"),
        make_line("7. Tank pressure vs thruster inlet pressure", x7, y7,
                  "Tank pressure (bar abs)", "Thruster inlet pressure (bar abs)"),
        make_line("8. Mass flow vs average velocity across all tubes", x8, y8,
                  "Mass flow (mg/s)", "Average velocity across six tubes (m/s)"),
        make_line("9. Sensor position vs pressure", sensor_labels,
                  sensor_df["Pressure (bar abs)"],
                  "P/T sensor station", "Pressure (bar abs)"),
        make_line("10. Sensor position vs temperature", sensor_labels,
                  sensor_df["Temperature (K)"],
                  "P/T sensor station", "Temperature (K)"),
        make_line("11. Component position vs pressure distribution",
                  component_labels, component_pressure,
                  "PMS component / tube position", "Mean station pressure (bar abs)"),
        make_line("12. Component position vs density distribution",
                  component_labels, component_density,
                  "PMS component / tube position", "Mean station density (kg/m³)")
    ]

    for i in range(0, len(figs), 2):
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(figs[i], use_container_width=True, key=f"new_graph_{i}")
        with c2:
            if i+1 < len(figs):
                st.plotly_chart(figs[i+1], use_container_width=True, key=f"new_graph_{i+1}")

with tab_results:
    st.metric("Specified inlet mass flow rate", f"{flow_mg_s:.4f} mg/s",
              help="User-entered propellant mass flow at the PMS tank outlet/inlet boundary.")
    st.subheader("Overall system results")
    a,b,c,d = st.columns(4)
    a.metric("Tank volume", f"{volume*1000:.3f} L")
    b.metric("Tank density", f"{rho_tank:.4f} kg/m³")
    c.metric("Tank pressure", f"{p_tank:.4f} bar abs")
    d.metric("Thruster inlet pressure", f"{p_thruster:.4f} bar abs")
    e,f,g,h = st.columns(4)
    e.metric("Tank temperature", f"{T_tank:.2f} K")
    f.metric("Thruster inlet temperature", f"{t_thruster:.2f} K")
    g.metric("Thruster inlet density", f"{rho_thruster:.5f} kg/m³")
    h.metric("Total tube length", f"{sum(lengths):.3f} m")
    st.subheader("Individual tube calculations")
    st.dataframe(tube_df, use_container_width=True, hide_index=True)
    st.download_button("Download complete sensor and tube results",
                       sensor_df.to_csv(index=False).encode("utf-8"),
                       "pms_complete_sensor_results.csv", "text/csv")

with tab_inputs:
    st.subheader("Input requirements and sources")
    required = [
        ("Gas molecular mass", "Gas datasheet / composition"),
        ("Compressibility factor Z", "Real-gas property table or EOS at local pressure and temperature"),
        ("Gas temperature", "Tank measurement or thermal design condition"),
        ("Dynamic viscosity and Cp", "Gas property source at operating state"),
        ("Tank dimensions and gas mass", "Tank drawing and mission propellant allocation"),
        ("Tube ID, OD, roughness and six lengths", "Tubing datasheet and CAD routing"),
        ("Inlet mass flow rate", "Thruster operating requirement / mission design input"),
        ("Ambient temperature and overall U", "Thermal environment and heat-transfer estimate/test"),
        ("Filter and MFC pressure drop", "Manufacturer curves at selected gas and flow"),
        ("Regulator setpoint", "Regulator specification and flow curve"),
        ("Valve K or Cv", "Manufacturer flow data"),
        ("Joule-Thomson coefficients", "Gas property data or component test data"),
        ("Sensor full-scale range", "Pressure transducer datasheet"),
    ]
    st.dataframe(pd.DataFrame(required, columns=["Input", "Source needed"]), use_container_width=True, hide_index=True)

with tab_eq:
    st.subheader("Inlet mass-flow boundary condition")
    st.write(
        "The inlet mass-flow rate is entered directly by the user and is treated "
        "as the steady mass flow through the single-path PMS. The model calculates "
        "pressure, temperature and density changes through each tube and component. "
        "The thruster-inlet pressure is therefore an output, not an input."
    )
    st.latex(r"\\dot m_{in}=\\dot m_{tube}=\\dot m_{component}")
    st.write(
        "This equality assumes steady flow, no leakage, no branches and no gas "
        "accumulation. The filter and MFC pressure drops remain user-entered "
        "design-point values; manufacturer pressure-drop-versus-flow curves are "
        "recommended for hardware-specific predictions."
    )
    st.subheader("Equations and assumptions")
    st.latex(r"R_s=\frac{R_u}{M}")
    st.latex(r"\rho=\frac{m}{V}")
    st.latex(r"P=Z\rho R_sT")
    st.latex(r"A=\frac{\pi D^2}{4},\quad \dot m=\rho Av")
    st.latex(r"Re=\frac{\rho vD}{\mu}")
    st.markdown("**High-pressure tubing — Darcy–Weisbach (SS tube 1 and SS tube 2, before regulator):**")
    st.latex(r"\Delta P=f_D\frac{L}{D}\frac{\rho v^2}{2}")
    st.markdown("**Low-pressure tubing — isothermal compressible Poiseuille (SS tube 3 to SS tube 6, after regulator; laminar only):**")
    st.latex(r"P_1^2-P_2^2=\frac{256\mu L\dot m ZR_sT}{\pi D^4}")
    st.latex(r"P_2=\sqrt{P_1^2-\frac{256\mu L\dot m ZR_sT}{\pi D^4}}")
    st.markdown("**Validity check:** Compressible Poiseuille is applied only when Reynolds number is below 2300. If a downstream tube has Re ≥ 2300, the dashboard flags it and uses Darcy–Weisbach for that tube instead of applying a laminar equation outside its validity.")
    st.latex(r"T_{out}=T_{amb}+(T_{in}-T_{amb})e^{-UA_s/(\dot m C_p)}")
    st.latex(r"T_{out}=T_{in}-\mu_{JT}(P_{in}-P_{out})")
    st.markdown(
        "**Model limitations:** This is a preliminary steady-state engineering estimate. SS tube 1 and SS tube 2 "
        "(upstream of the regulator) use Darcy–Weisbach. SS tube 3 through SS tube 6 (downstream of the regulator) "
        "use the isothermal compressible Poiseuille equation when Re < 2300; otherwise the dashboard flags the condition "
        "and falls back to Darcy–Weisbach. The high-pressure Darcy–Weisbach calculation uses inlet-state density and "
        "is a simplified approximation for compressible gas flow. Pipe temperature uses a 1-D exponential heat-transfer "
        "approximation with user-entered overall U and ambient temperature. Component temperature change uses a "
        "user-entered Joule–Thomson coefficient. The regulator is idealized as holding its setpoint; filter/MFC drops "
        "are user inputs; valve losses use K. Z, viscosity, Cp and Joule–Thomson coefficient can vary with pressure "
        "and temperature. Choked flow, regulator droop, detailed Cv sizing, transient blowdown, and physical sensor "
        "uncertainty are not modelled. Sensor readings shown are calculated predictions, not actual instrument data."
    )

st.divider()
st.caption("Architecture: Tank → SS tube 1 (Darcy–Weisbach) → Filter → SS tube 2 (Darcy–Weisbach) → Regulator → SS tube 3, 4, 5 and 6 (compressible Poiseuille when laminar) → Isolation valve → MFC → Solenoid valve → Pressure measurement device → Thruster.")
