# Aerospike Nozzle Tools

Python tools for generating nozzle contours and sizing performance, covering five aerospike variants and a bell nozzle. Give it a propellant pair, chamber pressure, design exit pressure and thrust, and it returns the wall contour, mass flow and specific impulse.

Combustion properties come from NASA CEA through [RocketCEA](https://rocketcea.readthedocs.io/). The higher-fidelity models build their contours with the Method of Characteristics (MOC).

| | | |
|:---:|:---:|:---:|
| ![Conical spike contour](docs/images/spike.png)<br>**Conical spike** | ![Simplified flared contour](docs/images/simplified_fl.png)<br>**Simplified flared** | ![Bell nozzle contour](docs/images/moc_bell.png)<br>**Bell** |
| ![Bell-spike contour](docs/images/moc_bellspike.png)<br>**Bell-spike** | ![Internal-external contour](docs/images/moc_ie.png)<br>**Internal-external** | ![Truncated flared contour](docs/images/moc_fl.png)<br>**Truncated flared** |

## Nozzle models

| Class | Package | Nozzle | Method |
|---|---|---|---|
| [`SPIKE`](#spike) | `spike` | Conical aerospike | 1D sizing, straight walls |
| [`SIMPLIFIED_FL`](#simplified_fl) | `simplified_FL` | Flared aerospike | 1D sizing, straight walls |
| [`MOC_BELL_2D`](#moc_bell_2d) | `MOC_Bell` | Bell | 2D MOC |
| [`MOC_BELLSPIKE`](#moc_bellspike) | `MOC_BellSpike` | Flared bell-spike aerospike | MOC |
| [`MOC_IE`](#moc_ie) | `MOC_IE` | Internal-external aerospike | MOC |
| [`MOC_FL`](#moc_fl) | `MOC_FL` | Truncated flared aerospike | MOC |

## Installation

Requires Python 3.14 or newer.

```bash
git clone https://github.com/Kaishin930/Aerospike_Nozzle_Tools.git
cd Aerospike_Nozzle_Tools
pip install -e .
```

This also installs numpy, scipy, matplotlib and rocketcea. RocketCEA may need a Fortran compiler if no prebuilt wheel exists for your platform.

## Quick start

```python
from spike import SPIKE

# 1. Define the propellants
nozzle = SPIKE(phi=1.2, stoich=3.48, MR=1.0, mode="ER",
               oxName="LOX", fuelName="RP1")

# 2. Solve a design point
spike, cowl, L, Re, mdot, Isp = nozzle.solve(
    Pc=3e6,        # chamber pressure [Pa]
    Pd=101e3,      # design exit pressure [Pa]
    Pa=101e3,      # ambient pressure [Pa]
    thrust=24e3,   # [N]
    theta=45,      # spike half-angle [deg]
    plot=True,
)

print(f"L = {L:.4f} m, Re = {Re:.4f} m, mdot = {mdot:.2f} kg/s, Isp = {Isp:.1f} s")
# L = 0.0898 m, Re = 0.0962 m, mdot = 9.16 kg/s, Isp = 267.1 s
```

[`example.ipynb`](example.ipynb) has a worked example for every class.

## Usage

Every class works the same way: the constructor takes the propellants, and `solve()` takes the design point.

### Propellant inputs

Pass all six; the nozzle classes have no usable defaults.

| Argument | Meaning |
|---|---|
| `mode` | `"ER"` sets O/F from `phi` and `stoich`; `"MR"` uses `MR` directly |
| `phi` | Equivalence ratio, used in `"ER"` mode |
| `stoich` | Stoichiometric O/F mass ratio, used in `"ER"` mode |
| `MR` | O/F mass ratio, used in `"MR"` mode |
| `oxName`, `fuelName` | RocketCEA propellant names, e.g. `"LOX"`, `"RP1"` |

> [!NOTE]
> In `"ER"` mode, common pairs such as LOX/RP1 and LOX/CH4 have a built-in stoichiometric ratio that **overrides** your `stoich` value. The full list is in [`functions.py`](isentropic_relations/functions.py).

### Common `solve()` inputs

| Argument | Meaning | Unit |
|---|---|---|
| `Pc` | Chamber pressure | Pa |
| `Pd` | Design exit pressure | Pa |
| `Pa` | Ambient pressure (`SPIKE`, `SIMPLIFIED_FL` and `MOC_BELL_2D` only) | Pa |
| `thrust` | Target thrust | N |
| `plot` | Show the contour, default `False` | |

The three MOC aerospike classes fix ambient pressure internally: 101 kPa for `MOC_BELLSPIKE` and `MOC_FL`, 101.3 kPa for `MOC_IE`.

### Outputs

The aerospike classes return `spike, cowl, L, Re, mdot, Isp`. `MOC_BELL_2D` returns `nozzle, L, Re, mdot, Isp`.

| Output | Meaning | Unit |
|---|---|---|
| `spike`, `cowl`, `nozzle` | Contour points, one per row | see below |
| `L` | Axial length (see [Known issues](#known-issues)) | m |
| `Re` | Characteristic radius | m |
| `mdot` | Total propellant mass flow | kg/s |
| `Isp` | Specific impulse, `thrust / (9.81 * mdot)` | s |

`Re` is the exit radius for `SPIKE`, `SIMPLIFIED_FL` and `MOC_BELL_2D`, and the cowl radius at the throat for `MOC_IE`. For `MOC_BELLSPIKE` and `MOC_FL` it is the center radius of the cowl-side throat arc, not the exit lip.

Contour array format depends on the class:

| Class | Columns | Unit |
|---|---|---|
| `SPIKE` | `[0, x, y]` | m |
| `SIMPLIFIED_FL` | `[0, x, y]` | **mm** |
| All `MOC_*` classes | `[x, y, slope]` | m |

## Model reference

Inputs specific to each class, on top of the common ones.

### `SPIKE`

A straight cone sized from a 1D mass-flow and area-ratio balance.

| Argument | Meaning | Unit |
|---|---|---|
| `theta` | Spike half-angle | deg |

### `SIMPLIFIED_FL`

Spike and cowl are each one straight segment. A fast approximation of the flared MOC models.

| Argument | Meaning | Unit |
|---|---|---|
| `lambd` | Ratio of cowl to spike turning angle | – |
| `psi` | Cowl-to-spike length ratio | – |
| `angle_mode` | `"PM"` (default) uses the Prandtl-Meyer angle at the exit Mach number; `"TH"` uses `theta` | – |
| `theta` | Total turning angle, used only with `"TH"` | rad |

### `MOC_BELL_2D`

A planar (2D) bell contour, built from the throat to the design exit condition.

| Argument | Meaning | Unit |
|---|---|---|
| `Rt` | Throat radius of curvature | m |
| `n` | Number of characteristics | – |

### `MOC_BELLSPIKE`

Spike and cowl are both curved and share the total turning angle.

| Argument | Meaning | Unit |
|---|---|---|
| `Rtc`, `Rts` | Throat radius of curvature, cowl side and spike side | m |
| `n` | Number of characteristics per side | – |
| `lambd` | Fraction of the turning angle on the spike side | – |

### `MOC_IE`

The flow turns partly in an internal section, then expands externally over the spike.

| Argument | Meaning | Unit |
|---|---|---|
| `Rt` | Throat radius of curvature | m |
| `n1`, `n2` | Characteristics in the internal and external sections | – |
| `lambd` | Fraction of the turning angle in the internal section | – |

### `MOC_FL`

Truncates a bell-type internal expansion, then continues externally to the design pressure, including a centerline reflection region. The most detailed model here.

| Argument | Meaning | Unit |
|---|---|---|
| `Rt` | Throat radius of curvature | m |
| `n_int`, `n_ext` | Characteristics in the internal mesh and in each external region | – |
| `lambd` | Truncation ratio of the internal section | – |

## How it works

1. **Combustion:** CEA gives characteristic velocity, chamber temperature, molar mass and γ at `Pc`.
2. **Sizing:** isentropic relations give the exit Mach number and area ratio for `Pd/Pc`, then the mass flow and throat area for the target thrust.
3. **Contour:** the simple models solve for straight walls directly. The MOC models march a characteristic mesh from the throat.
4. **Closure:** the three MOC aerospike models search for the `Re` that brings the spike tip to the centerline, using Brent's method.

Because `Isp` comes from the ideal 1D sizing step, it doesn't include losses, and it is nearly the same across nozzle types at the same design point. Use these tools to compare geometry, not nozzle efficiency.

The shared relations live in `isentropic_relations.isentropic_eq` and can be used on their own.

## Known issues

- `L` is wrong for `MOC_BELL_2D` and `MOC_FL`. Until that is fixed, take the length from the contour: `nozzle[-1, 0]` or `spike[-1, 0]`.

## License

[MIT](LICENSE)
